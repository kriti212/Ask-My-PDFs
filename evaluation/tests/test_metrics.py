"""Unit tests for evaluation/metrics.py and evaluation/relevance.py.

Run from the project folder:  .venv\\Scripts\\python -m pytest evaluation/tests -v
Expected values are worked out by hand in the comments.
"""
import math

import pytest

from evaluation.metrics import all_metrics, mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from evaluation.relevance import RelevanceJudge, chunk_hash, coverage

L2 = math.log2
T, F = True, False


# ---------- all relevant chunks retrieved ----------
# 2 relevant chunks exist (one per evidence group); they are at ranks 1 and 2.
ALL_REL, ALL_COV = [T, T, F, F, F], [{0}, {1}, set(), set(), set()]


def test_all_retrieved_precision():
    assert precision_at_k(ALL_REL, 1) == 1.0
    assert precision_at_k(ALL_REL, 3) == pytest.approx(2 / 3)
    assert precision_at_k(ALL_REL, 5) == pytest.approx(2 / 5)
    assert precision_at_k(ALL_REL, 10) == pytest.approx(2 / 10)   # divides by K, not by 5 retrieved


def test_all_retrieved_recall():
    assert recall_at_k(ALL_COV, 2, 1) == 0.5
    assert recall_at_k(ALL_COV, 2, 3) == 1.0
    assert recall_at_k(ALL_COV, 2, 10) == 1.0


def test_all_retrieved_mrr():
    assert mrr_at_k(ALL_REL, 1) == 1.0
    assert mrr_at_k(ALL_REL, 10) == 1.0


def test_all_retrieved_ndcg_is_perfect():
    for k in (1, 3, 5, 10):
        assert ndcg_at_k(ALL_REL, k, n_relevant=2) == pytest.approx(1.0)


# ---------- no relevant chunks retrieved ----------
NONE_REL, NONE_COV = [F] * 10, [set()] * 10


def test_none_retrieved_all_zero():
    for k in (1, 3, 5, 10):
        assert precision_at_k(NONE_REL, k) == 0.0
        assert recall_at_k(NONE_COV, 2, k) == 0.0
        assert mrr_at_k(NONE_REL, k) == 0.0
        assert ndcg_at_k(NONE_REL, k, n_relevant=2) == 0.0


def test_relevant_chunk_beyond_k_is_ignored():
    rel = [F, F, F, F, T]            # first relevant at rank 5
    assert precision_at_k(rel, 3) == 0.0
    assert mrr_at_k(rel, 3) == 0.0
    assert mrr_at_k(rel, 5) == pytest.approx(1 / 5)
    assert ndcg_at_k(rel, 3, 1) == 0.0


# ---------- only one relevant chunk ----------
# The single relevant chunk is at rank 3.
ONE_REL, ONE_COV = [F, F, T, F, F], [set(), set(), {0}, set(), set()]


def test_one_relevant_precision():
    assert precision_at_k(ONE_REL, 1) == 0.0
    assert precision_at_k(ONE_REL, 3) == pytest.approx(1 / 3)
    assert precision_at_k(ONE_REL, 5) == pytest.approx(1 / 5)


def test_one_relevant_recall():
    assert recall_at_k(ONE_COV, 1, 1) == 0.0
    assert recall_at_k(ONE_COV, 1, 3) == 1.0


def test_one_relevant_mrr():
    assert mrr_at_k(ONE_REL, 1) == 0.0
    assert mrr_at_k(ONE_REL, 3) == pytest.approx(1 / 3)


def test_one_relevant_ndcg():
    # DCG@3 = 1/log2(4) = 0.5; ideal = 1/log2(2) = 1
    assert ndcg_at_k(ONE_REL, 3, 1) == pytest.approx(0.5)
    assert ndcg_at_k(ONE_REL, 1, 1) == 0.0


# ---------- multiple relevant chunks ----------
# 3 relevant chunks exist in the index; ranks 2 and 4 are relevant (group 0 and group 1).
MULTI_REL = [F, T, F, T, F]
MULTI_COV = [set(), {0}, set(), {1}, set()]


def test_multiple_relevant_precision():
    assert precision_at_k(MULTI_REL, 3) == pytest.approx(1 / 3)
    assert precision_at_k(MULTI_REL, 5) == pytest.approx(2 / 5)


def test_multiple_relevant_recall():
    assert recall_at_k(MULTI_COV, 2, 3) == 0.5
    assert recall_at_k(MULTI_COV, 2, 5) == 1.0


def test_multiple_relevant_mrr_uses_first_hit():
    assert mrr_at_k(MULTI_REL, 5) == pytest.approx(1 / 2)


def test_multiple_relevant_ndcg():
    # DCG@5 = 1/log2(3) + 1/log2(5); ideal (3 relevant) = 1 + 1/log2(3) + 1/log2(4)
    expected = (1 / L2(3) + 1 / L2(5)) / (1 + 1 / L2(3) + 1 / L2(4))
    assert ndcg_at_k(MULTI_REL, 5, 3) == pytest.approx(expected)          # 0.4982
    # @1: no relevant at rank 1
    assert ndcg_at_k(MULTI_REL, 1, 3) == 0.0


def test_ideal_dcg_is_capped_at_k():
    # 5 relevant exist but K = 2: ideal uses only 2 positions, so two hits at the top give 1.0
    assert ndcg_at_k([T, T], 2, 5) == pytest.approx(1.0)


def test_redundant_chunks_count_once_in_recall():
    # Two chunks support the same fact (group 0); the second fact (group 1) is still missing.
    assert recall_at_k([{0}, {0}, set()], 2, 3) == 0.5
    # but both count as relevant for precision
    assert precision_at_k([T, T, F], 3) == pytest.approx(2 / 3)


def test_chunk_supporting_two_groups():
    assert recall_at_k([{0, 1}], 2, 1) == 1.0


# ---------- unanswerable question ----------

def test_unanswerable_all_metrics_none():
    out = all_metrics([F, F, F], [set()] * 3, n_groups=0, n_relevant=0)
    assert set(out) == {f"{m}@{k}" for m in ("precision", "recall", "mrr", "ndcg") for k in (1, 3, 5, 10)}
    assert all(v is None for v in out.values())


def test_recall_rejects_zero_groups():
    with pytest.raises(ValueError):
        recall_at_k([set()], 0, 1)


def test_answerable_but_unreachable_scores_zero():
    # The passages are in no chunk of the index: a real failure, scored 0 (not left out).
    out = all_metrics([F, F], [set(), set()], n_groups=1, n_relevant=0)
    assert all(v == 0.0 for v in out.values())


# ---------- edge cases ----------

def test_fewer_retrieved_than_k():
    assert precision_at_k([T], 10) == pytest.approx(0.1)
    assert ndcg_at_k([T], 10, 1) == 1.0
    assert precision_at_k([], 3) == 0.0
    assert recall_at_k([], 1, 3) == 0.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        precision_at_k([T], 0)
    with pytest.raises(ValueError):
        ndcg_at_k([T, T], 2, n_relevant=1)   # more relevant retrieved than exist


def test_all_metrics_matches_single_functions():
    out = all_metrics(MULTI_REL, MULTI_COV, n_groups=2, n_relevant=3)
    assert out["precision@5"] == precision_at_k(MULTI_REL, 5)
    assert out["recall@3"] == recall_at_k(MULTI_COV, 2, 3)
    assert out["mrr@10"] == mrr_at_k(MULTI_REL, 10)
    assert out["ndcg@5"] == ndcg_at_k(MULTI_REL, 5, 3)


# ---------- passage-to-chunk relevance ----------
SPAN = "The application fee must be paid electronically through UPI or debit card"


def test_coverage_whole_span_and_normalization():
    chunk = "[6. Pre-Exam]\nTHE application  fee must be paid electronically (through UPI, or debit card)."
    assert coverage(SPAN, chunk) == 1.0


def test_coverage_split_by_chunk_boundary():
    words = SPAN.split()                    # 12 tokens
    first, second = " ".join(words[:6]), " ".join(words[6:])
    assert coverage(SPAN, first) == pytest.approx(6 / 12)
    assert coverage(SPAN, second) == pytest.approx(6 / 12)


def test_scattered_common_words_do_not_count():
    assert coverage(SPAN, "the fee of the card and the application must be") == 0.0


def test_short_span_must_appear_whole():
    assert coverage("GATE 2027", "about GATE 2027 exam") == 1.0
    assert coverage("GATE 2027", "GATE 2026 and 2027") == 0.0


RECORD = {"question_id": "Q900", "relevant_spans": [SPAN, "Admit Cards will NOT be sent by post"],
          "evidence_groups": [[0], [1]]}


def test_threshold_decides_partial_chunks():
    half = " ".join(SPAN.split()[:6])
    assert RelevanceJudge(threshold=0.5, labels={}).judge(RECORD, half).relevant
    assert not RelevanceJudge(threshold=0.8, labels={}).judge(RECORD, half).relevant


def test_judge_maps_spans_to_groups():
    j = RelevanceJudge(labels={}).judge(RECORD, "x. Admit Cards will NOT be sent by post or email.")
    assert j.relevant and j.covers == {1} and j.coverage == [0.0, 1.0]


def test_judge_groups_alternative_spans():
    record = {**RECORD, "evidence_groups": [[0, 1]]}     # both spans state the same fact
    assert RelevanceJudge(labels={}).judge(record, SPAN).covers == {0}


def test_manual_label_overrides_match():
    text = "an unrelated chunk"
    labels = {("Q900", chunk_hash(text)): {"relevant": True, "groups": [1]}}
    j = RelevanceJudge(labels=labels).judge(RECORD, text)
    assert j.relevant and j.covers == {1} and j.source == "label"
    labels = {("Q900", chunk_hash(SPAN)): {"relevant": False}}
    assert not RelevanceJudge(labels=labels).judge(RECORD, SPAN).relevant


def test_invalid_threshold():
    with pytest.raises(ValueError):
        RelevanceJudge(threshold=0, labels={})
