"""Shared helpers for the retrieval eval: queries, cached embeddings, running the modes."""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

from rag_engine import job_matcher
from rag_engine.models import Requirements

EVAL_DIR = Path(__file__).resolve().parent
CACHE_DIR = EVAL_DIR / ".cache"
QUERIES_PATH = EVAL_DIR / "queries.json"

MODES = ("semantic", "hybrid", "hybrid_rerank")
TOP_K = 10


def load_queries(path=QUERIES_PATH):
    with open(path) as f:
        return json.load(f)


def query_text(query):
    """A jd_file query uses the whole JD file as its text (path relative to the repo root)."""
    if "jd_file" in query:
        return Path(query["jd_file"]).read_text()
    return query["text"]


def query_requirements(query):
    """Eval settings: the query's must-haves, and no years filter."""
    return Requirements(must_have_skills=query.get("must_have", []), min_years=0)


def corpus_stats():
    """(number of resumes, number of chunks) in the ChromaDB collection."""
    collection = job_matcher._get_collection()
    metadatas = collection.get(include=["metadatas"])["metadatas"]
    return len({m["filepath"] for m in metadatas}), collection.count()


def _cache_path(text):
    key = hashlib.sha256(f"{job_matcher.EMBED_MODEL}\n{text}".encode()).hexdigest()
    return CACHE_DIR / f"{key}.json"


@contextmanager
def embedding_cache():
    """While active, query embeddings are read from / written to eval/.cache,
    so Cohere is called once per distinct query text and model."""
    original = job_matcher.embed_query

    def cached(text):
        path = _cache_path(text)
        if path.exists():
            return json.loads(path.read_text())
        embedding = original(text)
        CACHE_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(list(embedding)))
        return embedding

    job_matcher.embed_query = cached
    try:
        yield
    finally:
        job_matcher.embed_query = original


def run_modes(query, n_pool):
    """Runs every mode on one query. Returns {mode: [resume_path, ...]} best first, top TOP_K.
    Call inside embedding_cache()."""
    text = query_text(query)
    requirements = query_requirements(query)
    return {
        mode: [
            m["resume_path"]
            for m in job_matcher.match(text, requirements, mode=mode, top_k=TOP_K, n_pool=n_pool)
        ]
        for mode in MODES
    }
