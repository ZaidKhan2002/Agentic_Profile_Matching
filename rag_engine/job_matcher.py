import os
import re
import cohere
import chromadb
from file_assistant.fs_tool import read_file
from rag_engine.models import Requirements

_co = None
_collection = None
_cross_encoder = None

EMBED_MODEL = "embed-english-v3.0"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_POOL = 15  # hybrid candidates passed to the cross-encoder


def _get_cohere():
    """Create the Cohere client on first use, not at import time."""
    global _co
    if _co is None:
        _co = cohere.Client(os.environ.get("COHERE_API_KEY"))
    return _co


def _get_collection():
    """Open the ChromaDB collection on first use, not at import time."""
    global _collection
    if _collection is None:
        chroma_client = chromadb.PersistentClient(path="chroma_db")
        _collection = chroma_client.get_or_create_collection(name="resumes")
    return _collection


def _get_cross_encoder():
    """Load the cross-encoder on first use, not at import time (the import
    and model download are slow, and only hybrid_rerank needs them)."""
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        _cross_encoder = CrossEncoder(RERANK_MODEL)
    return _cross_encoder


def embed_query(text):
    response = _get_cohere().embed(
        texts=[text],
        model=EMBED_MODEL,
        input_type="search_query"
    )
    return response.embeddings[0]


def semantic_search(job_description_text, n_pool=40):
    """
    Embeds the JD and retrieves a larger pool of chunks to later group by resume.
    """
    query_embedding = embed_query(job_description_text)

    results = _get_collection().query(
        query_embeddings=[query_embedding],
        n_results=n_pool
    )

    return results


def group_by_resume(results):
    """
    Collapses chunk-level results into resume-level results.
    Keeps the best (lowest) distance per resume, and collects which sections matched.
    """
    grouped = {}

    for i in range(len(results["ids"][0])):
        metadata = results["metadatas"][0][i]
        filepath = metadata["filepath"]
        distance = results["distances"][0][i]
        section = metadata["section"]
        text = results["documents"][0][i]

        if filepath not in grouped:
            grouped[filepath] = {
                "filepath": filepath,
                "name": metadata["name"],
                "skills": metadata["skills"],
                "years_experience": metadata["years_experience"],
                "education": metadata["education"],
                "best_distance": distance,
                "matched_sections": [section],
                "excerpts": {section: text},
            }
        else:
            entry = grouped[filepath]
            entry["matched_sections"].append(section)
            entry["excerpts"][section] = text
            if distance < entry["best_distance"]:
                entry["best_distance"] = distance

    # sort resumes by their best distance (lower = more similar)
    sorted_resumes = sorted(grouped.values(), key=lambda r: r["best_distance"])
    return sorted_resumes


def extract_must_have_skills(jd_text):
    other_headers = ["TITLE", "COMPANY", "EXPERIENCE_REQUIRED", "RESPONSIBILITIES", "QUALIFICATIONS"]
    lines = jd_text.split("\n")
    skills_text = ""
    capturing = False

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("REQUIRED_SKILLS"):
            capturing = True
            # handle "REQUIRED_SKILLS: Python, SQL, AWS" on one line
            if ":" in stripped:
                skills_text += stripped.split(":", 1)[1] + " "
            continue

        if any(stripped.startswith(h) for h in other_headers):
            capturing = False

        if capturing and stripped:
            skills_text += stripped + " "

    skills = [s.strip() for s in skills_text.split(",") if s.strip()]
    return skills


def extract_min_years_required(jd_text):
    """
    Looks for a pattern like '5+ years' anywhere in the JD text.
    Returns an integer, or 0 if not found.
    """
    match = re.search(r"(\d+)\+?\s+years?", jd_text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 0


def keyword_score(resume_skills_text, must_have_skills):
    """
    Checks how many must-have skills appear (case-insensitive) in the resume's SKILLS text.
    Returns (score 0-100, list of matched skill names).
    """
    if not must_have_skills:
        return 100, []  # no requirements specified = auto-pass

    resume_skills_lower = resume_skills_text.lower()
    matched = [skill for skill in must_have_skills if skill.lower() in resume_skills_lower]

    score = (len(matched) / len(must_have_skills)) * 100
    return score, matched


def distance_to_semantic_score(distance):
    """
    Converts ChromaDB's cosine distance (0=identical, ~2=opposite) into a 0-100 score.
    """
    similarity = 1 - (distance / 2)
    score = max(0, min(100, similarity * 100))
    return score


# ---------------------------------------------------------------- changed below

def score_parts(resume, must_have_skills, mode="hybrid"):
    """
    Returns all score components for one resume.
    - semantic mode, or no must-have skills: final score is the semantic score only
    - hybrid mode: 60% semantic + 40% keyword (same as before)
    """
    semantic = distance_to_semantic_score(resume["best_distance"])
    keyword, matched_skills = keyword_score(resume["skills"], must_have_skills)

    if mode == "semantic" or not must_have_skills:
        final_score = round(semantic)
    else:
        final_score = round((semantic * 0.6) + (keyword * 0.4))

    return {
        "match_score": final_score,
        "semantic_score": semantic,
        "keyword_score": keyword if must_have_skills else None,
        "matched_skills": matched_skills,
    }


def score_resume(resume, must_have_skills):
    """Kept for compatibility: returns (final_score, matched_skills) in hybrid mode."""
    parts = score_parts(resume, must_have_skills, mode="hybrid")
    return parts["match_score"], parts["matched_skills"]


def build_reasoning(resume, matched_skills, final_score):
    """
    Builds a short human-readable explanation string.
    """
    sections = ", ".join(resume["matched_sections"])
    if matched_skills:
        skill_str = ", ".join(matched_skills)
        return f"Matched on {sections} sections with a score of {final_score}/100. Key matching skills: {skill_str}."
    else:
        return f"Matched on {sections} sections with a score of {final_score}/100. No must-have skills explicitly matched."


def match(query, requirements=None, mode="hybrid", top_k=10, n_pool=40):
    """
    Core matcher. The caller supplies the query text and the requirements,
    so refined requirements can change both filtering and scoring.

    mode: "semantic" | "hybrid" | "hybrid_rerank"
      hybrid_rerank: the top RERANK_POOL hybrid results are re-scored by a
      cross-encoder on (query, the resume's matched excerpts in full) and
      sorted by rerank_score; match_score stays the hybrid score. At most
      RERANK_POOL results are returned, whatever top_k is.
    Returns a list of match dicts, best first.
    """
    if mode not in ("semantic", "hybrid", "hybrid_rerank"):
        raise ValueError(f"Unknown mode: {mode}")
    rerank = mode == "hybrid_rerank"
    score_mode = "hybrid" if rerank else mode

    requirements = requirements or Requirements()

    raw_results = semantic_search(query, n_pool=n_pool)
    ranked_resumes = group_by_resume(raw_results)
    ranked_resumes = [
        r for r in ranked_resumes if r["years_experience"] >= requirements.min_years
    ]

    scored = []  # (match dict, full matched text for the reranker)
    for resume in ranked_resumes:
        parts = score_parts(resume, requirements.must_have_skills, score_mode)
        reasoning = build_reasoning(resume, parts["matched_skills"], parts["match_score"])

        full_excerpts = [resume["excerpts"][section] for section in resume["matched_sections"]]

        scored.append(({
            "candidate_name": resume["name"],
            "resume_path": resume["filepath"],
            "match_score": parts["match_score"],
            "matched_skills": parts["matched_skills"],
            # relevant_excerpts: short display versions of the matched sections
            "relevant_excerpts": [text[:200] for text in full_excerpts],
            "reasoning": reasoning,
            "semantic_score": parts["semantic_score"],
            "keyword_score": parts["keyword_score"],
        }, "\n\n".join(full_excerpts)))

    # sort by final score, descending (stable: ties keep semantic order)
    scored.sort(key=lambda pair: pair[0]["match_score"], reverse=True)

    if rerank:
        pool = scored[:RERANK_POOL]
        if pool:
            pairs = [(query, document) for _, document in pool]
            scores = _get_cross_encoder().predict(pairs)
            for (m, _), score in zip(pool, scores):
                m["rerank_score"] = float(score)
        scored = sorted(pool, key=lambda pair: pair[0]["rerank_score"], reverse=True)

    return [m for m, _ in scored[:top_k]]


def match_resumes_to_job(jd_filepath, top_k=10):
    """
    Thin wrapper kept for the CLI and the agent: reads the JD file,
    derives requirements by regex, and calls match().
    """
    jd_result = read_file(jd_filepath)
    jd_text = jd_result["content"]

    requirements = Requirements(
        must_have_skills=extract_must_have_skills(jd_text),
        min_years=extract_min_years_required(jd_text),
    )

    matches = match(jd_text, requirements, mode="hybrid", top_k=top_k)

    # Keep the output identical to the old format for now; remove when
    # the agent starts using the extra score fields.
    for m in matches:
        m.pop("semantic_score", None)
        m.pop("keyword_score", None)

    return {
        "job_description": jd_text,
        "top_matches": matches
    }


if __name__ == "__main__":
    import json

    output = match_resumes_to_job("job_descriptions/jd_01.txt", top_k=10)
    print(json.dumps(output, indent=2))