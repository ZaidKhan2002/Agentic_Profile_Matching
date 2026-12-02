import pytest
from rag_engine import job_matcher
from rag_engine.models import Requirements

# Four fake resumes: (name, skills, years, cosine distance to the query)
FAKE = [
    ("Alice", "Python, SQL, AWS", 6, 0.2),
    ("Bob",   "Python, Docker",   2, 0.4),
    ("Carol", "Java, Spring",     8, 0.6),
    ("Dave",  "Go, Kubernetes",   1, 0.8),
]


class FakeCollection:
    """Mimics ChromaDB's query() result: one SKILLS chunk per resume."""
    def query(self, query_embeddings, n_results):
        return {
            "ids": [[f"r/{n}::SKILLS" for n, *_ in FAKE]],
            "documents": [[f"{n}: {s}" for n, s, *_ in FAKE]],
            "distances": [[d for *_, d in FAKE]],
            "metadatas": [[
                {"filepath": f"r/{n}", "section": "SKILLS", "name": n,
                 "skills": s, "years_experience": y, "education": "BTech"}
                for n, s, y, _ in FAKE
            ]],
        }


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(job_matcher, "embed_query", lambda text: [0.0])
    monkeypatch.setattr(job_matcher, "_get_collection", lambda: FakeCollection())


def names(results):
    return {m["candidate_name"] for m in results}


def test_min_years_removes_junior_candidates():
    req = Requirements(must_have_skills=[], min_years=5)
    out = job_matcher.match("any query", req, mode="hybrid", top_k=10)
    assert names(out) == {"Alice", "Carol"}


def test_refining_min_years_changes_the_shortlist():
    loose = job_matcher.match("q", Requirements(must_have_skills=[], min_years=0))
    strict = job_matcher.match("q", Requirements(must_have_skills=[], min_years=5))
    assert names(loose) != names(strict)


def test_must_have_skills_change_keyword_score():
    python_sql = Requirements(must_have_skills=["Python", "SQL"])
    java = Requirements(must_have_skills=["Java"])
    a1 = next(m for m in job_matcher.match("q", python_sql) if m["candidate_name"] == "Alice")
    a2 = next(m for m in job_matcher.match("q", java) if m["candidate_name"] == "Alice")
    assert a1["keyword_score"] == 100
    assert a2["keyword_score"] == 0


def test_empty_must_have_is_semantic_only_and_does_not_crash():
    out = job_matcher.match("q", Requirements(must_have_skills=[]))
    alice = next(m for m in out if m["candidate_name"] == "Alice")
    assert alice["match_score"] == 90   # distance 0.2 -> semantic score 90


def test_result_keys_are_kept():
    out = job_matcher.match("q", Requirements(must_have_skills=["Python"]))
    keys = {"candidate_name", "resume_path", "match_score", "matched_skills",
            "relevant_excerpts", "reasoning", "semantic_score", "keyword_score"}
    assert keys <= set(out[0].keys())