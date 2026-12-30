# Re-ranker evaluation (2026-12-29T18:49:24)

Fixed: chunking C1 strict 350/50, retrieval hybrid (RRF k=60), pool 20, top 5, re-ranker cross-encoder/ms-marco-MiniLM-L-6-v2. Harness check (top-15 re-rank = production): 20/20.

| Config | recall@5 | precision@5 | mrr@5 | ndcg@5 | recall@3 | precision@1 | cand. R@20 | rerank ms | end-to-end ms |
|---|---|---|---|---|---|---|---|---|---|
| R1 | 0.984 | 0.359 | 0.918 | 0.856 | 0.969 | 0.859 | 1.000 | 0 | 40 |
| R2 | 1.000 | 0.400 | 0.982 | 0.928 | 1.000 | 0.969 | 1.000 | 1,754 | 1,795 |
| R2_top10 | 0.992 | 0.381 | 0.982 | 0.914 | 0.992 | 0.969 | 1.000 | 768 | 808 |
| R2_top15 | 1.000 | 0.388 | 0.982 | 0.919 | 1.000 | 0.969 | 1.000 | 1,221 | 1,261 |

## Paired sign tests, R2 vs R1

| Metric | diff | wins | losses | p |
|---|---|---|---|---|
| recall@5 | +0.0156 | 2 | 0 | 0.500 |
| precision@5 | +0.0406 | 9 | 0 | 0.004 |
| mrr@5 | +0.0638 | 9 | 2 | 0.065 |
| ndcg@5 | +0.0725 | 20 | 6 | 0.009 |
| recall@3 | +0.0312 | 3 | 0 | 0.250 |
| precision@1 | +0.1094 | 9 | 2 | 0.065 |

## By question type (MRR@5)

| Group | R1 | R2 | gain | improved | worsened |
|---|---|---|---|---|---|
| Word overlap low (<0.40) (n=21) | 0.929 | 1.000 | +0.071 | 3 | 0 |
| Word overlap medium (n=21) | 0.917 | 0.944 | +0.028 | 3 | 2 |
| Word overlap high (>=0.60) (n=22) | 0.909 | 1.000 | +0.091 | 3 | 0 |
| Has code or number (n=20) | 0.929 | 1.000 | +0.071 | 2 | 0 |
| No code or number (n=44) | 0.913 | 0.974 | +0.061 | 7 | 2 |
| Multi-fact (n=29) | 0.899 | 1.000 | +0.101 | 5 | 0 |
| Single-fact (n=35) | 0.933 | 0.967 | +0.033 | 4 | 2 |

## Questions that moved

- improved_mrr@5: Q004, Q020, Q023, Q026, Q029, Q034, Q045, Q055, Q057
- worsened_mrr@5: Q031, Q053
- lost_recall@5: none
- gained_recall@5: Q063, Q065

## Latency

- Re-rank top 20: median 1,754 ms, p95 1,981 ms
- Answer time in the earlier RAGAS run (median): 8.65 s; re-ranking is 20% of it

## Recommendation

**Keep re-ranker: True** (significant gains: ndcg@5, precision@5; significant Recall@5 loss: False)

Rule fixed before running:
- Keep the re-ranker if, against R1 on the same pools, it improves at least one of MRR@5,
  nDCG@5, Precision@5 or Recall@3 (the top 3 go to the LLM) with a paired sign test
  p < SIGNIFICANCE, and does not reduce Recall@5 with p < SIGNIFICANCE.
- Otherwise disable it: without a confirmed gain its latency is pure cost.
Latency is reported against the measured time to answer a question, not used as a threshold.
