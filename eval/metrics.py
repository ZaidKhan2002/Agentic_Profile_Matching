"""
Ranking metrics. `ranking` is a list of resume paths, best first.
`grades` maps resume path -> graded relevance (0 = not relevant, >= 1 = relevant);
paths missing from `grades` count as 0.
"""
import math


def _relevant(grades):
    return {path for path, grade in grades.items() if grade > 0}


def recall_at_k(ranking, grades, k=5):
    """Share of all relevant resumes that appear in the top k."""
    relevant = _relevant(grades)
    if not relevant:
        raise ValueError("recall is undefined with no relevant resumes")
    return len(relevant & set(ranking[:k])) / len(relevant)


def reciprocal_rank(ranking, grades):
    """1 / rank of the first relevant resume; 0 if none is ranked."""
    for rank, path in enumerate(ranking, start=1):
        if grades.get(path, 0) > 0:
            return 1 / rank
    return 0.0


def _dcg(gains):
    return sum(gain / math.log2(i + 2) for i, gain in enumerate(gains))


def ndcg_at_k(ranking, grades, k=10):
    """nDCG with linear gain (gain = grade), ideal = all judged grades sorted."""
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    if not ideal:
        raise ValueError("nDCG is undefined with no relevant resumes")
    return _dcg([grades.get(path, 0) for path in ranking[:k]]) / _dcg(ideal)
