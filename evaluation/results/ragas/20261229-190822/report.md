# End-to-end answer evaluation (RAGAS, local Gemma judge)

Run `20261229-190822`, 16 questions, RAGAS 0.4.4. Raw data: `samples.jsonl` (answers and contexts),
`scores.jsonl` (every metric call), `per_question.csv`, `summary.json`, `inspection.md`
(all answers with contexts), `manual_review.csv` (manual verdicts). Configuration: `run.json`.

## Setup

| | |
|---|---|
| Pipeline | production `Retriever.search`: hybrid BGE-small + BM25 (RRF), cross-encoder re-rank of 15, top 3 chunks; production prompt from `generator.py`. `config.py` unchanged. |
| Generator | `gemma4:e2b` in local Ollama, temperature 0.1, seed 42, thinking off, 240 s timeout, 2 attempts |
| Judge | `gemma4:e2b` in local Ollama (`http://localhost:11434/v1`), temperature 0, seed 42, reasoning off, one call at a time, 300 s per request, 900 s per metric |
| Evaluator embeddings | `BAAI/bge-small-en-v1.5`, local sentence-transformers on CPU, Hugging Face offline mode (answer relevancy, answer correctness) |
| Metrics | `ragas.metrics.collections`: Faithfulness, AnswerRelevancy (3 generated questions), AnswerCorrectness, ContextPrecision (with reference), ContextRecall |
| Non-LLM check | span recall of the 3 retrieved chunks against the verified evidence spans (`evaluation/relevance.py`, threshold 0.5) |
| Questions | 4 factual (Q001, Q007, Q016, Q032), 4 conceptual (Q052, Q053, Q057, Q058), 4 multi-hop (Q063-Q066), 4 unanswerable (Q047, Q049, Q069, Q070) |

No OpenAI, Anthropic or other external API is called. The script refuses a judge URL that is not localhost.
Context precision and recall are not scored for unanswerable questions: against the reference
"I couldn't find that in the brochure." they measure nothing.

## Metric summary (judge estimates, not verified ground truth)

Mean (median); n = questions scored. All 72 metric calls succeeded; no generation failed.

| Group | n | Faithfulness | Answer relevancy | Answer correctness | Context precision | Context recall | Span recall@3 |
|---|---|---|---|---|---|---|---|
| Answerable | 12 | 0.757 (0.708) | 0.910 (0.933) | 0.713 (0.688) | 0.986 (1.000) | 1.000 (1.000) | 1.000 |
| Factual | 4 | 0.750 | 0.922 | 0.797 | 1.000 | 1.000 | 1.000 |
| Conceptual | 4 | 0.938 | 0.948 | 0.637 | 1.000 | 1.000 | 1.000 |
| Multi-hop | 4 | 0.583 | 0.858 | 0.704 | 0.958 | 1.000 | 1.000 |
| Unanswerable | 4 | 0.667 | 0.588 | 0.564 | - | - | - |

Refusals: 2 of 4 unanswerable questions refused; 0 of 12 answerable questions wrongly refused.
Answer time: median 14.5 s (answerable), 8.2 s (unanswerable). Scoring took 36 minutes.

## Manual inspection (all 16 answers read against their contexts)

| Verdict | Questions |
|---|---|
| Correct and complete | Q001, Q007, Q032, Q052, Q053, Q057, Q058, Q063, Q064, Q065 (10/12) |
| Correct but incomplete | Q016 (gives XL5, omits XE6), Q066 (omits "not issued from 1 Jan 2028") |
| Unsupported or invented statement | none found |
| Correct refusal | Q049, Q069 |
| No refusal, nothing invented | Q047 (true but off-topic fact about JAM), Q070 (IIT Madras zonal office phone given for an exam-centre address question) |

Every key fact in every answer was found in the retrieved contexts. In both incomplete answers the
missing fact *was* retrieved, so the gap is in generation, not retrieval.

## Error analysis

**Pipeline errors**
1. *Unanswerable questions answered with a related fact (Q047, Q070).* When the retrieved chunks
   mention the topic (JAM, IIT Madras / Chennai) the model reports what it found instead of the
   refusal sentence the prompt requires. Nothing was invented, but Q070 can mislead: a user asking
   for an exam-centre address receives a zonal office phone number.
2. *Incomplete answers when a fact has two values (Q016, Q066).* Food Technology appears in both
   the XE and XL papers; the answer picked one code. Q066 gave the deadline but not what happens
   after it. Both facts were in the top 3 chunks.
3. *Retrieval:* no errors on this subset. Span recall@3 = 1.0 and RAGAS context recall = 1.0 for
   every answerable question; the two measures agree.

**Judge errors (found by manual inspection)**
1. *Faithfulness false negatives.* Q007, Q016, Q064 and Q065 scored 0.50 and Q063 0.67 although
   every statement is in the contexts. Multi-hop faithfulness (0.583) is the lowest group mean
   mainly because of this: answers that combine facts or compute a total (2/3 + 0 marks, ₹1500 × 2)
   are judged unsupported. The judge's reasons are not returned by RAGAS 0.4.4 here, so the cause
   inside the judge could not be inspected.
2. *Answer correctness penalises extra true detail.* Q052 (0.36) and Q053 (0.48) are complete and
   correct; they add accurate rules from the same page that the short reference does not contain,
   and the metric counts them as false positives. Conceptual answer correctness (0.637) is
   understated for this reason.
3. *Inconsistent scoring of identical answers.* Q049 and Q069 have the same response, "I couldn't
   find that in the brochure."; faithfulness is 0.00 for one and 1.00 for the other.
4. *Refusals score low on answer relevancy* (0.48 and 0.47) because RAGAS treats a non-committal
   answer as irrelevant, although refusing is the correct behaviour.
5. *Unanswerable answer correctness* separates correct refusals (1.00) from non-refusals (0.12-0.14)
   correctly, and is the most useful RAGAS signal for those questions.

**Reproducibility.** Q001 and Q047 were also scored in an earlier test run. With temperature 0 and seed 42
all eight scores were identical in both runs, and the generated answers were the same.

## Evaluator bias

The same model (`gemma4:e2b`) writes and grades the answers. It may favour phrasing like its own,
miss its own characteristic errors, and share its blind spots (here: calculations and table rows).
It is also a small 2B-class model: the judge errors above show it is not a reliable grader on its own.
The scores are model estimates and are **not** independently verified ground truth. Where the scores
and the manual review disagree, the manual review was done against the retrieved text and is the
better guide for these 16 questions.

## Limitations

- 16 questions, 4 per type: too few for significance tests or for small differences between groups.
- One judge, one seed; no second judge, so judge errors cannot be measured systematically.
- The manual review was done by one reviewer (the assistant) without a second check. The person who
  owns the dataset should confirm it.
- Reference answers are short; metrics that compare with them (answer correctness, context precision)
  penalise answers that are longer but correct.
- Faithfulness on a refusal and context metrics on unanswerable questions are not well defined.
- Generation uses a fixed seed that production does not set; production answers may vary slightly.
- Only the GATE 2027 brochure, which is mostly tables and lists.

## Conclusions

- Retrieval feeds the generator the right evidence on all 12 answerable questions.
- Generation is faithful: no unsupported statement found manually. Two answers leave out a retrieved fact.
- The main problem is refusals: 2 of 4 unanswerable questions got a tangential answer instead of the
  refusal. Possible next steps are a stricter prompt rule ("if the specific item asked for is not in
  the excerpts, refuse even if the topic is mentioned"), evaluated on all 6 unanswerable questions
  before any production change.
- With this judge, RAGAS faithfulness and answer correctness underestimate quality; use them together
  with manual review, or try a stronger local judge model before relying on them.
