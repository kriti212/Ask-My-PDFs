# Chunking experiments

Retrieval only, 64 answerable questions (6 unanswerable excluded). Only chunk size and overlap change; tokenizer, embedder, BM25, re-ranker, candidate depth and Top-K are fixed.

## Retrieval quality, production retriever (BGE + BM25, re-ranked)

| Exp | Size/overlap | P@1 | R@1 | R@3 | R@10 | MRR@10 | nDCG@3 | nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| P1 | 350/50 | 0.969 | 0.909 | 1.000 | 1.000 | 0.982 | 0.923 | 0.912 |
| C1 | 350/50 | 0.969 | 0.909 | 1.000 | 1.000 | 0.982 | 0.926 | 0.918 |
| C2 | 250/50 | 0.969 | 0.901 | 0.992 | 1.000 | 0.984 | 0.926 | 0.919 |
| C3 | 500/50 | 0.891 | 0.831 | 1.000 | 1.000 | 0.943 | 0.924 | 0.908 |
| C4 | 500/100 | 0.922 | 0.862 | 1.000 | 1.000 | 0.958 | 0.927 | 0.915 |

## Retrieval quality, BM25 + re-ranker

| Exp | Size/overlap | P@1 | R@1 | R@3 | MRR@10 | nDCG@3 |
|---|---|---|---|---|---|---|
| P1 | 350/50 | 0.969 | 0.909 | 0.992 | 0.982 | 0.919 |
| C1 | 350/50 | 0.969 | 0.909 | 0.992 | 0.982 | 0.923 |
| C2 | 250/50 | 0.969 | 0.901 | 0.984 | 0.984 | 0.923 |
| C3 | 500/50 | 0.891 | 0.831 | 0.992 | 0.943 | 0.916 |
| C4 | 500/100 | 0.922 | 0.862 | 0.992 | 0.958 | 0.919 |

## Chunks and cost (production retriever)

| Exp | Chunks | Context tokens mean (min-max) | Over limit | Prose boundaries with overlap | LLM tokens (top 3) | Indexing s | Re-rank ms | Total ms (p95) |
|---|---|---|---|---|---|---|---|---|
| P1 | 539 | 259.4 (11-400) | 65 | 45% (~29.4 tok) | 748.2 | 59.96 | 1322.3 | 1362.3 (1548.3) |
| C1 | 554 | 248.1 (11-350) | 0 | 43% (~30.4 tok) | 721.5 | 54.72 | 1268.9 | 1306.5 (1416.0) |
| C2 | 678 | 188.0 (11-250) | 0 | 40% (~28.1 tok) | 555.8 | 52.42 | 912.6 | 951.0 (1169.5) |
| C3 | 472 | 319.6 (11-500) | 0 | 39% (~28.2 tok) | 939.1 | 58.76 | 1803.7 | 1841.1 (2398.8) |
| C4 | 477 | 330.5 (11-500) | 0 | 72% (~66.7 tok) | 947.7 | 55.95 | 1567.3 | 1601.2 (1912.9) |

## Paired comparison with the best configuration

Best by mean of recall@3, mrr@10, ndcg@3: **C1**. Per question, wins/losses against it (ties omitted) and an exact sign test.

| Exp | recall@3: diff, W/L, p | mrr@10: diff, W/L, p | ndcg@3: diff, W/L, p |
|---|---|---|---|
| C1 | +0.000, 0/0, 1.0 | +0.000, 0/0, 1.0 | +0.000, 0/0, 1.0 |
| C2 | -0.008, 0/1, 1.0 | +0.003, 2/2, 1.0 | -0.000, 7/6, 1.0 |
| C3 | +0.000, 0/0, 1.0 | -0.039, 0/5, 0.0625 | -0.003, 7/5, 0.7744 |
| C4 | +0.000, 0/0, 1.0 | -0.023, 0/3, 0.25 | +0.000, 7/5, 0.7744 |

## Recommendation

**C1: 350 tokens, overlap 50** (strict (limit includes the section header)). C1 is statistically equivalent to the best configuration, so the current size is kept.

Equivalent to the best: C1, C2, C3, C4.

Rule: Rule fixed before running:
1. Candidates: strict configurations (limit enforced), primary retriever.
2. Best = highest mean of DECISION_METRICS.
3. Equivalent to the best: on every decision metric, mean difference < MIN_DIFF or a paired
   sign test p >= SIGNIFICANCE (a difference this dataset can't confirm).
4. If the current size (C1, 350/50) is equivalent, keep it: changing needs evidence.
   Otherwise pick the equivalent configuration that sends the fewest tokens to the LLM.

Caveat: Based on retrieval metrics only. Confirm with an end-to-end (RAGAS) evaluation before changing production; this also needs INDEX_VERSION to be increased.

## Trade-offs

- Larger chunks (500) did not help: Recall@3 stayed at 1.000, while rank-1 accuracy fell (P@1 0.969 -> 0.891 at 500/50); a broader neighbouring chunk out-ranked the exact one for 5 questions (Q018, Q029, Q036, Q043, Q044). They also send 30% more tokens to the LLM and re-rank 42% slower.
- More overlap (500/100 vs 500/50) recovered part of that loss (P@1 0.922 vs 0.891), but did not reach 350/50.
- Smaller chunks (250) keep quality and cost less, but split some multi-part passages.
- Enforcing the token limit (C1 vs the deployed P1) changed no ranking metric beyond noise and removed 65 over-limit chunks.
- All differences are 1-5 questions out of 64; none is statistically significant (sign test p >= 0.06).

**Alternative worth an end-to-end test:** C2: 250 tokens, overlap 50. Same retrieval quality as C1 (no difference the dataset can confirm), 23% fewer tokens sent to the LLM (556 vs 722) and 28% faster re-ranking (913 vs 1269 ms). Worth an end-to-end test: smaller chunks may cut off context an answer needs (Q035's two facts were split, so Recall@3 fell to 0.5 for it).
