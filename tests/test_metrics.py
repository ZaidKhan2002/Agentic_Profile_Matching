import math

import pytest

from eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank

RANKING = ["a", "b", "c", "d", "e", "f", "g"]


# ---------------------------------------------------------------- recall@k

def test_recall_counts_relevant_in_top_k():
    grades = {"b": 1, "e": 1, "g": 1, "x": 0}   # g is ranked 7th, outside top 5
    assert recall_at_k(RANKING, grades, k=5) == pytest.approx(2 / 3)


def test_recall_perfect_and_zero():
    assert recall_at_k(RANKING, {"a": 2, "c": 1}, k=5) == 1.0
    assert recall_at_k(RANKING, {"z": 1}, k=5) == 0.0


def test_recall_ignores_grade_zero_and_needs_a_relevant_resume():
    assert recall_at_k(RANKING, {"a": 0, "b": 1}, k=5) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(RANKING, {"a": 0}, k=5)


# ---------------------------------------------------------------- MRR

def test_reciprocal_rank_of_first_relevant():
    assert reciprocal_rank(RANKING, {"c": 1, "f": 2}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKING, {"a": 1}) == 1.0


def test_reciprocal_rank_skips_grade_zero_and_unranked():
    assert reciprocal_rank(RANKING, {"a": 0, "b": 0, "d": 1}) == pytest.approx(1 / 4)
    assert reciprocal_rank(RANKING, {"z": 1}) == 0.0


# ---------------------------------------------------------------- nDCG@k

def test_ndcg_is_one_for_ideal_order():
    assert ndcg_at_k(RANKING, {"a": 2, "b": 1}, k=10) == pytest.approx(1.0)


def test_ndcg_hand_computed_value():
    # ranking puts grade 1 first, grade 2 second
    grades = {"a": 1, "b": 2}
    dcg = 1 / math.log2(2) + 2 / math.log2(3)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RANKING, grades, k=10) == pytest.approx(dcg / idcg)


def test_ndcg_counts_unretrieved_relevant_in_ideal():
    # "z" is relevant but never ranked: only "c" (rank 3) contributes
    grades = {"c": 1, "z": 1}
    dcg = 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RANKING, grades, k=10) == pytest.approx(dcg / idcg)


def test_ndcg_cuts_at_k():
    assert ndcg_at_k(RANKING, {"g": 1}, k=5) == 0.0
    with pytest.raises(ValueError):
        ndcg_at_k(RANKING, {}, k=10)
