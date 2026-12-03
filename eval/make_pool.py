"""
Builds the blind judging pool: for every query in eval/queries.json, the union of
the top 10 resumes from each retrieval mode, written to eval/pool.json.

Entries are shuffled within each query and carry no scores, ranks or mode names,
so a judge cannot tell which mode found which resume.

Run from the repo root:  python3 -m eval.make_pool
"""
import json
import random
from pathlib import Path

from eval.common import EVAL_DIR, embedding_cache, load_queries, run_modes
from rag_engine import job_matcher
from rag_engine.resume_rag import chunk_resume

POOL_PATH = EVAL_DIR / "pool.json"
EXPERIENCE_CHARS = 400


def pool_entry(query_id, resume_path):
    sections = chunk_resume(Path(resume_path).read_text())
    return {
        "query_id": query_id,
        "resume_path": resume_path,
        "SKILLS": sections.get("SKILLS", ""),
        "SUMMARY": sections.get("SUMMARY", ""),
        "EXPERIENCE": sections.get("EXPERIENCE", "")[:EXPERIENCE_CHARS],
    }


def build_pool(queries, n_pool, rng=random):
    pool = []
    for query in queries:
        rankings = run_modes(query, n_pool)
        # sort first so the shuffle does not depend on set or rank order
        paths = sorted({path for ranking in rankings.values() for path in ranking})
        rng.shuffle(paths)
        pool.extend(pool_entry(query["id"], path) for path in paths)
        print(f"{query['id']}: {len(paths)} resumes")
    return pool


def main():
    queries = load_queries()
    n_pool = job_matcher._get_collection().count()
    with embedding_cache():
        pool = build_pool(queries, n_pool)
    POOL_PATH.write_text(json.dumps(pool, indent=2) + "\n")
    print(f"Wrote {len(pool)} entries for {len(queries)} queries to {POOL_PATH}")


if __name__ == "__main__":
    main()
