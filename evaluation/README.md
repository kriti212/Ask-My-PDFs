# Ground-truth evaluation dataset

`data/ground_truth.json` holds the questions used to compare chunking, embedding and retrieval
settings. Relevance is defined by **verbatim passages from the PDF**, not by chunk IDs, so the same
dataset stays valid when chunk boundaries change.

| File | Purpose |
|---|---|
| `data/ground_truth.json` | the dataset (70 records, manually verified) |
| `data/sample_ground_truth.json` | 8 records, one or more per type, for quick tests (a copy; edit the main file) |
| `data/documents.json` | document IDs, file names, page counts and SHA-256 of each PDF |
| `dataset.py` | schema, validation, loading, review commands |
| `documents.py` | page text of each PDF, used to check spans |
| `generate_questions.py` | drafts candidate questions with the local LLM (always unverified) |
| `migrate_legacy.py` | converted `evaluation_dataset.json` to this format (already run; kept for reference) |

All commands are run from the project folder with `.venv\Scripts\python -m evaluation.<module>`.

## Record format

```json
{
 "question_id": "Q063",
 "question": "How much does a female candidate pay in total to apply for two papers during the extended period?",
 "question_type": "multi_hop",
 "answerable": true,
 "reference_answer": "₹3000: the extended-period fee for a female candidate is ₹1500 per paper, ...",
 "document_ids": ["doc_001"],
 "relevant_pages": [2, 18],
 "relevant_spans": [
  "Gender / Category: Female/SC/ST/PwD@ | Regular period: ₹ 1000/- | Extended period: ₹ 1500/-",
  "Extended Period** (Oct 6 – Oct 12, 2026): ₹ 1500",
  "#For two papers, the fee payable is twice that of a single paper.",
  "For two papers, the fee payable will be twice that of a single paper."
 ],
 "evidence_groups": [[0, 1], [2, 3]],
 "answerable": true
}
```

All 70 records were checked manually and use these eight fields:

| Field | Meaning |
|---|---|
| `question_id` | `Q` + 3 digits, unique, never reused |
| `question` | the question as a user would ask it |
| `reference_answer` | the correct answer, using only what the spans say |
| `document_ids` | keys of `data/documents.json` |
| `relevant_pages` | 1-based PDF pages as a PDF viewer numbers them (the printed page number is 4 lower) |
| `relevant_spans` | passages copied exactly from the PDF; every passage that supports the answer |
| `evidence_groups` | lists of span indices. Each group is one fact the answer needs; any span in the group supports it. `[]` for unanswerable questions |
| `answerable` | `false` for questions the PDF can't answer; these have no pages, spans or groups |

Why groups: the application deadline (Q002) appears on pages 2, 6 and 7, and finding any one is
enough, so the three spans form one group. Q063 needs the fee *and* the two-paper rule, so it has
two groups. `evidence_groups` is optional for the validator; without it, every span is required.

The validator also accepts these optional fields, and checks them when present: `question_type`
(`factual`, `conceptual`, `definition`, `multi_hop`, `unanswerable`), `verification` (`status`,
`origin`, `verified_by`, `verified_at`, `content_hash`; written by the `verify` command),
`absent_terms` (words that must not occur in the PDF), `legacy_id` and `notes`.

### What a span may contain

A span must appear in one of two views of its page (case, spacing, quotes and dashes are ignored):

- **raw**: the PDF text as PyMuPDF reads it. Use this for prose.
- **structured**: what `extract.py` makes of the page, where each table row is written as
  `Column: value | Column: value`. Use this for table rows, because raw table text is jumbled.

Struck-out text (superseded dates in the brochure) is rejected. Keep spans to one sentence or table
row (the validator warns above 400 characters). Very short spans (under 15 characters) match too
many places.

## Validation

```
python -m evaluation.dataset validate          # errors and warnings, then counts
python -m evaluation.dataset validate --strict # also fail on warnings
```

Errors (must fix): missing or wrong-typed fields, bad IDs, duplicate IDs or questions, a span not in
the PDF or only in struck-out text, a span on no listed page, a page past the end of the document,
an unanswerable record with evidence, and a changed PDF (SHA-256). When the optional fields are
present: broken evidence groups, a `multi_hop` with fewer than 2 groups, an `absent_terms` word that
occurs in the PDF, a `verified` record without a reviewer, and a verified record edited after review.

Warnings (check): numbers in the answer that are in no span (fine if computed, such as ₹3000 =
2 × ₹1500), a listed page with no span on it, very long or short spans, too few questions of a type.

Code that uses the dataset calls `dataset.load()`, which refuses a file with errors, skips rejected
records, and with `verified_only=True` returns only reviewed records.

## Verifying a record

The current 70 records have been verified manually. The steps below are for records you add or change
later. Nothing written by an LLM, including anything from `generate_questions.py`, counts as ground
truth until a person checks it.

1. `python -m evaluation.dataset show Q063` prints the record and each span inside its page text.
2. Open the PDF at each listed page and check:
   - The **question** is clear and has one correct answer in the brochure.
   - The **reference answer** is complete and correct, and says nothing the spans don't support.
   - The **spans** are the passages that answer it, and include other places stating the same fact
     (search with `find`, below). Struck-out dates are never used.
   - The **type** is right. An unanswerable question really has no answer in the brochure; near
     misses (the topic is mentioned but not the asked detail) are the most useful kind.
3. Fix anything wrong by editing `data/ground_truth.json` directly, then run `validate`.
4. `python -m evaluation.dataset verify Q063 --by "Your Name"` marks it verified. It refuses a record
   with errors, and stores a hash of its content: editing a verified record later makes `validate`
   report it until it is verified again.
5. A record that can't be fixed: `python -m evaluation.dataset reject Q050 --by "Your Name" --notes "why"`.
   Rejected records stay in the file (so IDs are never reused) but are not loaded.

`python -m evaluation.dataset stats` shows progress by type and status.

## Adding questions

**By hand** (preferred for multi-hop and unanswerable questions):

1. Find the passage: `python -m evaluation.dataset find "no international centres"` lists the pages
   and shows the text around it.
2. Copy the eight-field record format above into `data/ground_truth.json` with the next unused ID
   (currently Q071).
3. Run `validate`, then check the record against the PDF yourself, preferably with a second person.

**With the LLM:**

```
python -m evaluation.generate_questions --pages 26 27 --type definition --per-page 2
python -m evaluation.dataset import evaluation/data/candidates/<time>.json
```

Candidates are checked for verbatim spans (`span_check`); only those that pass are imported, with
origin `llm_generated` and status `unverified`. Then review them as above. In testing, a correctly
quoted candidate still had an incomplete answer, so review each one.

## Adding a document

Add an entry to `data/documents.json` with its file name, page count and SHA-256
(`python -c "from evaluation.documents import sha256; from pathlib import Path; print(sha256(Path('file.pdf')))"`),
then use its ID in `document_ids`. Page text is extracted once and cached in `index/page_text/`.
If a PDF changes, validation fails until its hash is updated and its spans are checked again.

# Retrieval evaluation

```
python -m evaluation.run_retrieval                          # baseline: the production pipeline
python -m evaluation.run_retrieval --experiment bm25_rerank # BM25 candidates + the same re-ranker
python -m evaluation.run_retrieval --threshold 0.8          # stricter passage-to-chunk matching
python -m pytest evaluation/tests -v                        # unit tests for metrics and matching
```

| File | Purpose |
|---|---|
| `metrics.py` | Precision@K, Recall@K, MRR@K, nDCG@K (K = 1, 3, 5, 10), no RAGAS |
| `relevance.py` | decides which chunks are relevant, from the spans |
| `retrievers.py` | `production` (unchanged `Retriever.search`) and `bm25_rerank` (subclass that only replaces candidate selection) |
| `run_retrieval.py` | runs an experiment and saves results |
| `data/relevance_labels.json` | manual relevance labels (empty by default) |
| `results/<experiment>/<time>/` | `run.json`, `per_question.csv`, `per_question.json` |
| `results/experiments.csv` | one summary row per run, for comparing experiments |

Each question is retrieved with `top_k=10` through the same code the app uses. The production
config is only read, never changed.

## Which chunks are relevant

Relevance is computed from text, never from chunk IDs, so it works for any chunking.

- **Judged text:** the chunk's `context`, the text Gemma receives. For a table row that is the row
  with its neighbouring rows, so any row of the same table group counts the same.
- **Coverage of a span by a chunk:** both are normalized and split into words, ignoring
  punctuation. A span word counts as covered if it is part of a run of 3 consecutive span words
  that also occurs, in order, in the chunk. Coverage = covered words / span words.
  - A span wholly inside the chunk has coverage 1.0.
  - A span cut by a chunk boundary has the share that falls in each chunk.
  - Scattered common words ("of the") don't count.
- **Partially matching chunks:** a chunk *supports* a span if coverage ≥ the threshold (default
  0.5, i.e. at least half the passage). Relevance is binary: a chunk is relevant if it supports at
  least one span, and it covers the evidence groups of the spans it supports. A span split evenly
  between two chunks makes both relevant at 0.5, and neither at a higher threshold. Coverage values
  are saved per chunk in `per_question.json`, so the threshold's effect can be inspected.
- **Manual labels:** these override the computed decision for one exact chunk text, in any
  configuration. Take the `chunk_hash` from `per_question.json`:
  `[{"question_id": "Q002", "chunk_hash": "...", "relevant": true, "groups": [0], "note": "why"}]`

## Metric definitions

For one question, with retrieved chunks in rank order:

| Metric | Definition |
|---|---|
| Precision@K | relevant chunks in the top K / K. Fewer than K retrieved counts the gaps as not relevant |
| Recall@K | evidence groups supported by the top K / all groups. A fact repeated on several pages counts once; a multi-hop answer needs a chunk for each fact |
| MRR@K | 1 / rank of the first relevant chunk in the top K, else 0. Averaged over questions |
| nDCG@K | binary gains, DCG = Σ 1/log2(rank+1) over relevant ranks ≤ K; ideal = the same for min(K, relevant chunks in the index) chunks at the top |

- **Unanswerable questions:** every metric is undefined, so they are left out of the averages and
  reported separately (top re-ranker score).
- **Answerable questions whose passages are in no chunk:** these score 0, because the information
  can't be reached. They are listed in `run.json` under `answerable_with_no_relevant_chunk`.
- **Precision ceiling:** many questions have only one relevant chunk in the whole index, so
  Precision@3 can't reach 1. `run.json` and `per_question.csv` give `relevant_in_index` for each
  question.
