# Final RAG configuration: Document Intelligence Assistant (GATE 2027 brochure)

Status: **approved by the project owner on 2026-12-29.** It is identical to the live `config.py`, so no production file was changed.
Built from saved results by `python -m evaluation.final_selection`; no number in this report was
measured for it or typed in by hand. Files in this folder:

| File | Content |
|---|---|
| `final_config.yaml` | the selected configuration |
| `final_comparison.csv` | every evaluated configuration, its metrics, decision and reason |
| `selection.json` | paired tests, questions that lose a fact, end-to-end summary, source runs |
| `quality.png`, `tradeoff.png`, `latency_breakdown.png`, `end_to_end.png` | charts |

## 1. Selected configuration

| Setting | Value | Same as production? |
|---|---|---|
| Chunking | structure-aware production chunker, 350 tokens, overlap 50 (BGE tokenizer) | yes |
| Embedding | BAAI/bge-small-en-v1.5 with query prefix, FAISS inner product (cosine) | yes |
| Retrieval | hybrid: top 20 dense + top 20 BM25, reciprocal rank fusion k = 60 | yes |
| Re-ranker | enabled, cross-encoder/ms-marco-MiniLM-L-6-v2 | yes |
| Candidate depth | re-rank the top 15 fused candidates | yes |
| Final Top-K | 3 chunks to the LLM | yes |
| Generator | gemma4:e2b, temperature 0.1 | yes |

**The evaluation does not support changing anything.** Each alternative was either worse, cost a
fact in the top 3, or was equivalent without being simpler or properly evidenced.

Measured for this configuration (64 answerable questions, same verified dataset in every experiment):

- Retrieval: Recall@3 1.000, Recall@5 1.000, P@1 0.969, P@5 0.384-0.388, MRR@5 0.982, nDCG@5 0.914-0.919
  (ranges = the same configuration in different runs).
- Answers (16 questions, RAGAS with Gemma as judge, plus manual review): 10/12 answerable questions
  correct and complete, 2 correct but incomplete, no unsupported statement found; 2/4 unanswerable
  questions refused. RAGAS means: faithfulness 0.757, answer relevancy 0.910, answer correctness 0.713,
  context precision 0.986, context recall 1.000 (judge estimates; see section 6).
- Time per question: first-stage retrieval 0.04 s, re-ranking 1.2-1.3 s, answer 14.5 s median in the
  RAGAS run (8.65 s median in an earlier 50-question run). The LLM is ~90% of the time.
- Indexing: 60 s for the 143-page brochure (51.5 s of it is document embedding), cached afterwards.
  Memory: ~513 MB process; BGE 127 MB, re-ranker 87 MB, indexes 1.3 MB.

## 2. Selection rule

Fixed before the combined table was built (it is in `final_selection.py`), after the individual
experiments had been reported:

1. **Guardrail, Recall@3 = 1.000.** The LLM sees only the top 3 chunks; a fact missing there
   cannot be in the answer. A configuration that loses a fact on any question fails.
2. **Significance.** Differences in P@5, MRR@5 and nDCG@5 count only if a paired exact sign test
   gives p < 0.05. Otherwise configurations are treated as equivalent.
3. **Tie-break among equivalent configurations:** end-to-end (answer) evidence first, then no change
   to production (no re-index, no code change), then lower latency.

No single metric decides. The guardrail is strict: each failing configuration loses one to three
questions out of 64, none of them significant on its own (section 7 discusses this).

## 3. Comparison of all evaluated configurations

Final retrieval stage, 64 answerable questions. Latency = retrieval + re-ranking, mean ms, without the LLM.

| Experiment | Configuration | R@3 | P@5 | MRR@5 | nDCG@5 | Latency ms | Decision |
|---|---|---|---|---|---|---|---|
| Chunking | **350/50 production chunker (P1)** | 1.000 | 0.384 | 0.982 | 0.914 | 1,362 | **selected** |
| Chunking | 350/50 strict chunker (C1) | 1.000 | 0.388 | 0.982 | 0.919 | 1,306 | equivalent |
| Chunking | 250/50 (C2) | 0.992 | 0.403 | 0.984 | 0.922 | 951 | fails guardrail (Q035) |
| Chunking | 500/50 (C3) | 1.000 | 0.375 | 0.943 | 0.904 | 1,841 | equivalent, not selected |
| Chunking | 500/100 (C4) | 1.000 | 0.378 | 0.958 | 0.913 | 1,601 | equivalent, not selected |
| Retrieval | BM25 + re-rank | 0.992 | 0.381 | 0.982 | 0.914 | 1,370 | fails guardrail (Q063) |
| Retrieval | dense BGE + re-rank | 0.969 | 0.375 | 0.958 | 0.889 | 1,125 | fails guardrail (Q020, Q055) |
| Retrieval | **hybrid RRF k=60 + re-rank** | 1.000 | 0.388 | 0.982 | 0.919 | 1,282 | **selected** |
| Re-ranker | no re-ranker | 0.969 | 0.359 | 0.918 | 0.856 | 40 | fails guardrail (Q055, Q063, Q065) |
| Re-ranker | re-rank top 10 | 0.992 | 0.381 | 0.982 | 0.914 | 808 | fails guardrail (Q063) |
| Re-ranker | **re-rank top 15** | 1.000 | 0.388 | 0.982 | 0.919 | 1,261 | **selected** |
| Re-ranker | re-rank top 20 | 1.000 | 0.400 | 0.982 | 0.928 | 1,795 | equivalent |

The three selected rows are the same pipeline measured in three runs. P1 uses the production chunker,
the other two the strict 350/50 chunker, which gives the same rankings (C1 vs P1: 0 wins / 0 losses
on R@3 and MRR@5, 1/0 on nDCG@5).

Charts: `quality.png` (all metrics), `tradeoff.png` (nDCG@5 against latency), `latency_breakdown.png`, `end_to_end.png`.

## 4. Answers to the required questions

**1. Best chunk size and overlap: 350/50, with the production chunker.**
- 250/50 is the fastest (951 ms, 23% fewer LLM tokens) and has the best P@5/nDCG@5, with no significant
  difference from P1 (P@5 11 wins / 6 losses, p = 0.33). But it splits Q035's two facts across chunks
  and loses one of them from the top 3, and it has no end-to-end evaluation.
- 500/50 and 500/100 lose rank 1 on 5 and 3 questions and gain it on none (MRR@5 p = 0.06 and 0.25).
  They also send ~30% more tokens to the LLM and re-rank more slowly.
- Strict 350/50 (C1) gives the same quality as the production chunker. It removes the 65 chunks
  that go over 350 tokens, but needs a code change and a re-index. The largest production chunk is
  400 tokens, under the 512-token limit of BGE and the re-ranker, so nothing is truncated today.

**2. Best retrieval method: hybrid (RRF, k = 60).**
- Hybrid is the only method whose candidates contain every fact (candidate Recall@20 = 1.000).
- It ranks candidates best (MRR@5 0.918, against 0.845 for BM25 (p = 0.03) and 0.881 for dense).
- After re-ranking, BM25 ties hybrid on 63 of 64 questions, but it drops Q063's second fact. Dense
  never retrieves Q020 or Q055.
- Hybrid costs ~37 ms per query for the BGE query embedding.

**3. Keep the cross-encoder: yes.**
- Against the same candidate pools, re-ranking the top 15 significantly improves P@5 (7 wins /
  0 losses, p = 0.016) and nDCG@5 (19/6, p = 0.015). At depth 20: 9/0, p = 0.004 and 20/6, p = 0.009. It also raises P@1 from 0.859 to 0.969 and Recall@3 from
  0.969 to 1.000.
- It costs ~1.2 s per question, 8-12% of the time to answer a question (answer medians of 14.5 s and 8.65 s).

**4. Best candidate depth: 15** (current RERANK_K).
- Depth 10 saves ~450 ms but loses Q063's second fact in the top 3.
- Depth 20 is better on P@5 and nDCG@5 for 4 questions and worse on none, which is not significant
  (p = 0.125). Its MRR@5 and Recall@3 are identical to depth 15, and it costs ~530 ms more.
- SEARCH_K (20 per retriever) was not varied. Candidate Recall@20 of 1.000 shows it is sufficient,
  but it is not known whether a smaller value would be too.

**5. Final Top-K: 3** (current TOP_K).
- Recall@3 = Recall@5 = 1.000, so more chunks add no evidence. They do add noise (P@3 0.563 vs
  P@5 0.384) and ~250 tokens per extra chunk.
- Top-1 would miss facts (Recall@1 0.909): multi-fact questions need two chunks.
- Only Top-K = 3 was evaluated end to end. Other values are compared on retrieval metrics only.

**6. Quality / latency trade-offs**
- The only large latency lever on the retrieval side is the re-ranker (0.04 s without it, 1.2 s with it).
  Removing it loses facts on 3 questions and significantly lowers ranking quality.
- Cheaper options (250/50 chunks, depth 10) each save 0.3-0.45 s and each lose one fact in the top 3.
  Next to a 9-15 s answer, those savings are 3-5% of the time to answer a question.
- Generation dominates latency, so the largest speed gains would come from the LLM side (shorter
  answers, a smaller context, or a faster model), not from retrieval settings.

## 5. Why this configuration is preferable

- **Completeness:** it is the only setup that puts every verified fact in the top 3 for all 64
  answerable questions. Each cheaper alternative misses at least one.
- **Ranking:** none of the alternatives that pass the guardrail is significantly better on any
  ranking metric.
- **Evidence:** it is the only configuration with measured answer quality (RAGAS plus manual review).
- **Cost of change:** it needs no re-index and no code change.
- **Latency:** retrieval takes ~1.3 s next to a 9-15 s answer, and the faster alternatives lose facts.

## 6. Reliability: incomplete or unreliable comparisons

- **Answer quality was measured for one configuration only** (16 questions on the production index).
  Chunking, retrieval method, depth and Top-K were compared on retrieval metrics only. No
  end-to-end comparison between configurations exists.
- **RAGAS scores are estimates from the same small model that generates the answers.** The manual
  review found judge errors:
  - faithfulness false negatives on 5 correct answers;
  - correct but detailed answers penalised on answer correctness;
  - identical refusals scored 0.00 and 1.00.
  Do not compare these numbers with other systems.
- **Small differences:** most differences are 1-5 questions out of 64. The only significant ones
  are hybrid vs BM25 on candidate MRR@5, and re-ranking vs none on P@5 and nDCG@5. P@1 and MRR@5
  gains from re-ranking are not significant (p = 0.065).
- **Latency noise:** identical candidate sets took 1,282-1,431 ms in different runs (~10%). Differences
  under ~150 ms are not meaningful.
- **Questions written from the brochure's own wording** favour BM25 and may overstate recall for
  real users' paraphrased questions.
- **Indexing time** excludes PDF extraction, which was cached (about 41 s for a new PDF).
- **Not evaluated:** SEARCH_K, Top-K other than 3 end to end, other embedding or re-ranker models,
  documents other than the GATE 2027 brochure.

## 7. Recommendations for future improvements

In order of expected value:

1. **Refusal behaviour (largest observed problem).** 2 of 4 unanswerable questions got a related but
   off-topic fact instead of the refusal message. Tighten the prompt rule in `generator.py` (refuse when
   the specific item asked for is missing, even if the topic appears) and test on all 6 unanswerable
   and the 64 answerable questions, checking that no answerable question becomes a refusal.
2. **Answer completeness.** Q016 and Q066 omitted a retrieved fact. Add a prompt rule to list every
   value when a fact has several (e.g. two paper codes) and re-test.
3. **End-to-end test of 250/50 chunks.** It is the fastest and has the best ranking. If answers stay
   correct (especially Q035), it would cut LLM input by 23% and re-ranking by ~0.3 s.
4. **Expand the evaluation set** with real or paraphrased user questions and more unanswerable ones
   (6 now). That would make small differences testable and reduce the bias towards BM25.
5. **A stronger or second local judge** for RAGAS, so judge errors can be measured instead of found by hand.
6. **Strict chunker (C1)** as a tidy-up: the configured 350-token target is exceeded by 65 chunks
   today. It has no measurable quality effect, so do this only with another re-index.
7. **A re-ranker switch in config** (e.g. `USE_RERANKER`) would make future ablations and a
   low-latency mode possible without code edits.

## 8. Integration: what would change in the application

**For the selected configuration: nothing.** Every value already equals the live settings:

| Setting | Where it lives | Current value | Change needed |
|---|---|---|---|
| Chunk size / overlap | `config.py`: `CHUNK_TOKENS`, `OVERLAP_TOKENS` (used in `ingest.py`) | 350 / 50 | none |
| Chunker | `ingest.py` (chunk building) | structure-aware production chunker | none |
| Embedding model, query prefix | `config.py`: `EMBED_MODEL`, `QUERY_PREFIX` (`ingest.py`, `retriever.py`) | bge-small-en-v1.5 | none |
| Candidates per retriever | `config.py`: `SEARCH_K` (`retriever.py`) | 20 | none |
| Fusion | `config.py`: `RRF_CONSTANT` (`retriever.py`) | 60 | none |
| Re-ranker model, depth | `config.py`: `RERANK_MODEL`, `RERANK_K` (`retriever.py`) | MiniLM-L-6-v2, 15 | none |
| Top-K | `config.py`: `TOP_K` (`retriever.py`) | 3 | none |
| Index version | `config.py`: `INDEX_VERSION` (`ingest.py` cache key) | 2 | none (no re-index) |
| UI | `app.py` | reads no retrieval settings | none |

`final_config.yaml` documents the decision. The application does not read it, and `config.py` stays
the single source of settings.

**Only if follow-up recommendations are approved later:**

| Change | Files |
|---|---|
| Refusal / completeness prompt rules (items 1-2) | `generator.py` (`SYSTEM`) |
| Strict chunker (item 6) or 250/50 chunks (item 3) | `ingest.py` (chunker) and `config.py` (`CHUNK_TOKENS`, `INDEX_VERSION` + 1 to rebuild the index) |
| Re-ranker switch (item 7) | `config.py` (new flag) and `retriever.py` (`Retriever.search`) |
| RAGAS script on the verified dataset | `ragas_eval.py` still reads the old `evaluation_dataset.json`; `evaluation/run_ragas.py` already uses the verified one |
