"""Tests for evaluation/retrieval_methods.py."""
import pytest

import config
from evaluation import retrieval_methods as RM


def fake(method, dense, lexical, k=60):
    """A MethodRetriever with fixed first-stage lists, no index or models needed."""
    r = object.__new__(RM.MethodRetriever)
    r.method, r.rrf_k, r.query_prefix = method, k, ""
    r.dense = lambda q: (dense, {"query_embedding_ms": 1.0, "faiss_ms": 0.1})
    r.lexical = lambda q: (lexical, {"bm25_ms": 0.2})
    return r


def test_rrf_scores_by_rank_only():
    # dense [1, 2, 3], bm25 [3, 1, 4], k = 60:
    # 1: 1/61 + 1/62 = 0.03252   3: 1/63 + 1/61 = 0.03227   2: 1/62 = 0.01613   4: 1/63 = 0.01587
    ids, _ = fake("hybrid", [1, 2, 3], [3, 1, 4]).ranking("q")
    assert ids == [1, 3, 2, 4]


def test_rrf_k_changes_the_balance():
    # Chunk 1 is first in the dense list only; chunk 5 is third in both lists.
    # k = 0.5: 1 -> 1/1.5 = 0.667,  5 -> 2/3.5 = 0.571  => one top rank beats agreement
    # k = 60:  1 -> 1/61  = 0.0164, 5 -> 2/63  = 0.0317 => agreement between lists wins
    dense, lexical = [1, 2, 5], [3, 4, 5]
    low = fake("hybrid", dense, lexical, k=0.5).ranking("q")[0]
    high = fake("hybrid", dense, lexical, k=60).ranking("q")[0]
    assert low.index(1) < low.index(5)
    assert high.index(5) < high.index(1)


def test_single_methods_pass_their_list_through():
    assert fake("bm25", [1, 2], [7, 8]).ranking("q")[0] == [7, 8]
    assert fake("dense", [1, 2], [7, 8]).ranking("q")[0] == [1, 2]


def test_candidates_are_cut_to_rerank_k():
    long = list(range(40))
    assert len(fake("dense", long, []).candidates("q")) == config.RERANK_K


def test_timings_are_reported():
    _, t = fake("hybrid", [1], [2]).ranking("q")
    assert {"query_embedding_ms", "faiss_ms", "bm25_ms", "first_stage_ms"} <= set(t)


def test_dedup_keeps_first_of_each_context():
    chunks = [{"context": "A"}, {"context": "B"}, {"context": "A"}, {"context": "C"}]
    assert RM.dedup_contexts(chunks, [2, 0, 1, 3]) == [2, 1, 3]


def test_unknown_method_rejected(tmp_path):
    with pytest.raises(Exception):
        RM.MethodRetriever(tmp_path, "keyword")


def test_hybrid_matches_production_on_real_index():
    """Integration: with k = RRF_CONSTANT, hybrid candidates equal Retriever.candidates()."""
    folders = sorted(RM.chunking.EXPERIMENT_INDEX_DIR.glob("retrieval-*/meta.json"))
    if not folders:
        pytest.skip("no cached retrieval index; run evaluation.run_retrieval_methods first")
    from retriever import Retriever
    folder = folders[0].parent
    prod, hyb = Retriever(folder), RM.MethodRetriever(folder, "hybrid")
    for q in ["What is the application fee for female candidates?", "Which papers can DA be paired with?",
              "What is a NAT question?"]:
        assert hyb.candidates(q) == prod.candidates(q)
