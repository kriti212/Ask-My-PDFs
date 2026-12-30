# BM25 vs dense vs hybrid retrieval

Chunking C1 (350/50, strict), 554 chunks; 64 answerable questions. Fixed: SEARCH_K 20, re-rank top 15 with cross-encoder/ms-marco-MiniLM-L-6-v2.

## Candidate retrieval (before re-ranking)

| Method | R@1 | R@5 | R@10 | R@20 | P@5 | MRR@5 | nDCG@5 | Latency ms | Query embedding ms |
|---|---|---|---|---|---|---|---|---|---|
| R1 BM25 | 0.698 | 0.969 | 0.992 | 1.000 | 0.366 | 0.845 | 0.819 | 1.4 | 0 |
| R2 dense (BGE) | 0.776 | 0.932 | 0.969 | 0.969 | 0.334 | 0.881 | 0.808 | 37.1 | 36.9574 |
| R3 hybrid (RRF k=60) | 0.807 | 0.984 | 1.000 | 1.000 | 0.359 | 0.918 | 0.856 | 38.9 | 37.4471 |
| dense, no query prefix | 0.760 | 0.938 | 0.969 | 0.969 | 0.334 | 0.875 | 0.804 | 34.8 | 34.6516 |
| hybrid k=10 | 0.807 | 0.984 | 1.000 | 1.000 | 0.359 | 0.922 | 0.860 | 43.8 | 42.3023 |
| hybrid k=30 | 0.807 | 0.984 | 1.000 | 1.000 | 0.356 | 0.918 | 0.854 | 51.2 | 49.5806 |
| hybrid k=100 | 0.807 | 0.984 | 1.000 | 1.000 | 0.359 | 0.918 | 0.856 | 42.0 | 40.5647 |

## Final retrieval (after re-ranking the top 15)

| Method | R@1 | R@5 | R@10 | P@5 | MRR@5 | nDCG@5 | Total ms |
|---|---|---|---|---|---|---|---|
| R1 BM25 | 0.909 | 0.992 | 0.992 | 0.381 | 0.982 | 0.914 | 1369.5 |
| R2 dense (BGE) | 0.893 | 0.969 | 0.969 | 0.375 | 0.958 | 0.889 | 1125.1 |
| R3 hybrid (RRF k=60) | 0.909 | 1.000 | 1.000 | 0.388 | 0.982 | 0.919 | 1282.1 |
| dense, no query prefix | 0.893 | 0.969 | 0.969 | 0.362 | 0.958 | 0.877 | 1198.5 |
| hybrid k=10 | 0.909 | 1.000 | 1.000 | 0.388 | 0.982 | 0.919 | 1367.4 |
| hybrid k=30 | 0.909 | 1.000 | 1.000 | 0.388 | 0.982 | 0.919 | 1431.0 |
| hybrid k=100 | 0.909 | 1.000 | 1.000 | 0.388 | 0.982 | 0.919 | 1332.3 |

Recall@20 after re-ranking does not exist: only 15 candidates are re-ranked.

## Indexing and memory

Document embedding 51.51 s (cached), FAISS build <0.01 s, BM25 build 0.036 s. FAISS index 0.81 MB, BM25 0.52 MB, BGE weights 127.3 MB, re-ranker weights 86.6 MB, process 512.7 MB.

## Which questions benefit from each method

- Paraphrased questions (low word overlap with the answer passage): dense ranks the answer first far more often than BM25 before re-ranking (MRR@5 0.98 vs 0.80).
- Questions with paper codes, numbers or the passage's own wording (high overlap): BM25 is better than dense (MRR@5 0.94 vs 0.85 with codes/numbers; 0.89 vs 0.80 at high overlap).
- Hybrid is never the worst and close to the best in every group (0.90-0.93), because RRF keeps whichever list ranked the answer high.
- Multi-fact questions: dense misses facts (final R@5 0.93); BM25 and hybrid find all (1.00 hybrid).
- After re-ranking most gaps close; what remains are chunks a first stage never retrieved: dense never finds Q020 (no international centres) or Q055 (Enrolment ID), BM25 drops the second fact of Q063 (fee for two papers).

## Recommendation

**R3 hybrid (RRF, k = 60)**: Hybrid is the only method that reaches every fact (candidate R@20 = 1.000 and final R@5 = 1.000) and has the best candidate ranking (MRR@5 0.918; better than BM25 on 14 questions, worse on 4, sign test p = 0.03, the only significant difference). After re-ranking, BM25 and hybrid are tied on 63-64 of 64 questions. Hybrid costs ~37 ms more per query (BGE query embedding) on a ~1.3 s re-ranking step. It is already what production runs, so no change is needed.

Side runs: The BGE query prefix helps slightly (final nDCG@5 0.889 vs 0.877 without it). RRF k between 10 and 100 makes no difference after re-ranking (all identical) and almost none before it.

Latency: Total latency differences between methods are within run-to-run noise: the four hybrid runs re-rank identical candidates yet took 1282-1431 ms. First-stage latency is the reliable comparison: BM25 1.4 ms, dense 37 ms, hybrid 39 ms.

Rule (fixed before running):

Rule fixed before running:
1. Judge the final stage (after re-ranking), because the app always re-ranks.
2. Best = highest mean of final recall@5, mrr@5, ndcg@5.
3. Equivalent to the best: on each of those metrics, |difference| < MIN_DIFF or paired sign test
   p >= SIGNIFICANCE.
4. Among equivalent methods, prefer the one whose candidate stage has the highest recall@20
   (what the re-ranker gets to see; protects against misses the dataset under-samples), unless
   it is within MIN_DIFF of a faster method, then prefer the fastest.

Caveat: the questions were written from the brochure text, so they share its wording more than real user questions would; this favours BM25. Real users' paraphrases are where dense (and so hybrid) matters most.
