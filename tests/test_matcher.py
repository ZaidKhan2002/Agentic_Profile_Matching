import sys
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

# ---------------------------------------------------------------- hybrid_rerank

class FakeCrossEncoder:
    """Scores each (query, document) pair from a name -> score table and
    records the pairs it was given."""
    def __init__(self, scores):
        self.scores = scores
        self.pairs = []

    def predict(self, pairs):
        self.pairs.extend(pairs)
        return [next(v for n, v in self.scores.items() if doc.startswith(n))
                for _, doc in pairs]


def install_fake_encoder(monkeypatch, scores):
    encoder = FakeCrossEncoder(scores)
    monkeypatch.setattr(job_matcher, "_get_cross_encoder", lambda: encoder)
    return encoder


def test_rerank_reorders_by_cross_encoder_scores(monkeypatch):
    # Hybrid order is Alice, Bob, Carol, Dave; the fake scores reverse it.
    install_fake_encoder(monkeypatch, {"Alice": 0.1, "Bob": 0.2, "Carol": 0.3, "Dave": 0.9})
    req = Requirements(must_have_skills=["Python"])
    hybrid = job_matcher.match("q", req, mode="hybrid")
    reranked = job_matcher.match("q", req, mode="hybrid_rerank")

    assert [m["candidate_name"] for m in reranked] == ["Dave", "Carol", "Bob", "Alice"]
    assert [m["rerank_score"] for m in reranked] == [0.9, 0.3, 0.2, 0.1]
    # match_score is still the hybrid score
    hybrid_scores = {m["candidate_name"]: m["match_score"] for m in hybrid}
    assert {m["candidate_name"]: m["match_score"] for m in reranked} == hybrid_scores


def test_rerank_uses_query_and_full_excerpt_text(monkeypatch):
    long_text = "Alice: " + "Python " * 100  # well over the 200-char display cut

    class LongCollection(FakeCollection):
        def query(self, query_embeddings, n_results):
            res = super().query(query_embeddings, n_results)
            res["documents"][0][0] = long_text
            return res

    monkeypatch.setattr(job_matcher, "_get_collection", lambda: LongCollection())
    encoder = install_fake_encoder(monkeypatch, {"Alice": 1, "Bob": 0, "Carol": 0, "Dave": 0})
    out = job_matcher.match("the query", Requirements(), mode="hybrid_rerank")

    assert ("the query", long_text) in encoder.pairs
    assert all(q == "the query" for q, _ in encoder.pairs)
    alice = next(m for m in out if m["candidate_name"] == "Alice")
    assert alice["relevant_excerpts"] == [long_text[:200]]


def test_rerank_only_scores_the_top_15(monkeypatch):
    many = [(f"P{i:02d}", "Python", 5, 0.01 * i) for i in range(20)]
    monkeypatch.setattr(sys.modules[__name__], "FAKE", many)
    encoder = install_fake_encoder(monkeypatch, {n: 0 for n, *_ in many})
    out = job_matcher.match("q", Requirements(), mode="hybrid_rerank", top_k=20)

    assert len(encoder.pairs) == 15
    assert names(out) == {f"P{i:02d}" for i in range(15)}


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_other_modes_do_not_rerank(monkeypatch, mode):
    def boom():
        raise AssertionError("cross-encoder loaded outside hybrid_rerank")
    monkeypatch.setattr(job_matcher, "_get_cross_encoder", boom)
    out = job_matcher.match("q", Requirements(must_have_skills=["Python"]), mode=mode)

    assert [m["candidate_name"] for m in out] == ["Alice", "Bob", "Carol", "Dave"]
    assert all("rerank_score" not in m for m in out)
