"""Ranking metrics for one question, independent of RAGAS.

Inputs describe the ranked list the retriever returned (rank 1 first):
  relevant   list[bool], one per retrieved chunk: does the chunk match a ground-truth passage?
  covers     list[set[int]], one per retrieved chunk: the evidence groups the chunk supports
  n_groups   number of evidence groups (required facts) of the question; 0 = unanswerable
  n_relevant number of distinct relevant chunks in the whole index (for the ideal ranking)

Conventions:
- Unanswerable questions (n_groups == 0) have nothing to retrieve, so every metric is undefined:
  all_metrics returns None for them and callers report them separately, not in the averages.
- An answerable question whose passages are in no chunk (n_relevant == 0, e.g. a chunk boundary
  split them) scores 0 on every metric: the information is unreachable, which is a real failure.
- If fewer than K chunks were retrieved, the missing positions count as not relevant, so
  Precision@K always divides by K (the standard definition, comparable across retrievers).
"""
import math

KS = (1, 3, 5, 10)


def _check(k: int) -> None:
    if k < 1:
        raise ValueError("K must be at least 1")


def precision_at_k(relevant: list[bool], k: int) -> float:
    """Relevant chunks among the first K positions, divided by K."""
    _check(k)
    return sum(relevant[:k]) / k


def recall_at_k(covers: list[set[int]], n_groups: int, k: int) -> float:
    """Share of the question's evidence groups supported by at least one of the first K chunks.

    A group is one fact the answer needs; any of its passages supports it. So a fact repeated on
    three pages counts once, and a multi-hop answer needs a chunk for each of its facts.
    """
    _check(k)
    if n_groups < 1:
        raise ValueError("recall needs at least one evidence group")
    found = set().union(*covers[:k])
    return len(found & set(range(n_groups))) / n_groups


def mrr_at_k(relevant: list[bool], k: int) -> float:
    """Reciprocal rank: 1 / rank of the first relevant chunk within the first K, else 0."""
    _check(k)
    for rank, rel in enumerate(relevant[:k], start=1):
        if rel:
            return 1 / rank
    return 0.0


def ndcg_at_k(relevant: list[bool], k: int, n_relevant: int) -> float:
    """Binary-gain nDCG: DCG = sum over relevant ranks r <= K of 1 / log2(r + 1).

    The ideal DCG puts min(K, n_relevant) relevant chunks at the top, where n_relevant counts the
    distinct relevant chunks in the whole index. 0 when the index has no relevant chunk.
    """
    _check(k)
    if n_relevant < sum(relevant):
        raise ValueError("n_relevant can't be smaller than the relevant chunks retrieved")
    if n_relevant == 0:
        return 0.0
    dcg = sum(1 / math.log2(rank + 1) for rank, rel in enumerate(relevant[:k], start=1) if rel)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, n_relevant) + 1))
    return dcg / ideal


def all_metrics(relevant: list[bool], covers: list[set[int]], n_groups: int, n_relevant: int,
                ks=KS) -> dict:
    """{"precision@1": ..., "recall@1": ..., "mrr@1": ..., "ndcg@1": ..., ...} for each K.

    MRR@K is the reciprocal rank of this one question; its mean over questions is the MRR.
    """
    answerable = n_groups > 0
    out = {}
    for k in ks:
        out[f"precision@{k}"] = precision_at_k(relevant, k) if answerable else None
        out[f"recall@{k}"] = recall_at_k(covers, n_groups, k) if answerable else None
        out[f"mrr@{k}"] = mrr_at_k(relevant, k) if answerable else None
        out[f"ndcg@{k}"] = ndcg_at_k(relevant, k, n_relevant) if answerable else None
    return out
