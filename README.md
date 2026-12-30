# Ask My PDFs

Ask questions about the GATE 2027 information brochure (or another PDF). Answers come from the
document, with page numbers. Everything runs on your computer.

## Run

Start Ollama, then in PowerShell from this folder:

    .venv\Scripts\python -m streamlit run app.py

The app has two pages, chosen at the top:

- **Chat**: ask questions. The PDF page an answer cites opens beside it; "See page ..." under an older
  answer brings its page back. An answer keeps being written while you visit the other page.
- **Documents**: add PDFs, follow their processing, choose which ones are searched, remove them. The GATE
  brochure is built in. Uploads are kept in `library/` on this computer, also after closing the app.

Light or dark follows the system; change it in the menu at the top right, under Settings. The colours are in
`.streamlit/config.toml`, which is only used when the app is started from this folder.

A new PDF is processed in the background, once per PDF; after that it loads from `index/`. You can ask
questions as soon as it has been read (about 1 minute for a PDF of this size): the app uses keyword search
until the embeddings are finished, then switches to full search. "Clear chat" does not restart the work;
closing the app before it finishes does. To prepare a large PDF beforehand:

    .venv\Scripts\python ingest.py "C:\path\to\file.pdf"

A repeated question is answered from the search cache without searching again.

Setting up on another computer:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    ollama pull gemma4:e2b

## How it works

| File | Job |
|---|---|
| `extract.py` | Reads the PDF: removes struck-out text, turns table rows into statements, runs OCR on text drawn as shapes |
| `ingest.py` | Splits into chunks, creates embeddings, saves the FAISS index |
| `jobs.py` | Runs the reading and embedding of PDFs in background threads |
| `retriever.py` | FAISS + BM25 keyword search, merged, then re-ranked to the best 3 |
| `generator.py` | Sends the question and chunks to Ollama and streams the answer |
| `answers.py` | Writes answers in the background, so changing the page doesn't stop them |
| `library.py` | The saved PDFs and which of them are searched |
| `page_images.py` | Finds the pages an answer cites and draws them as pictures |
| `app.py` | Starts the app: page menu and layout styles |
| `views/chat.py`, `views/documents.py` | The two pages |
| `config.py` | Models, chunk size, number of results; `validate()` checks them at start-up and `approved_differences()` compares them with the configuration approved by the evaluation (`evaluation/results/final/final_config.yaml`) |
| `evaluate.py` | Checks accuracy and speed on `eval_questions.json` (`--search` skips the LLM) |
| `retrieval_metrics.py` | Precision@K and Recall@K of retrieval on `evaluation_dataset.json` |
| `ragas_eval.py` | RAGAS scores (context relevance, faithfulness, answer correctness) on `evaluation_dataset.json` |

Page numbers are PDF page numbers, as shown by a PDF viewer. The number printed on the page is 4 lower.

After changing `extract.py` or the chunking code, increase `INDEX_VERSION` in `config.py`.
An index is rebuilt only when the PDF, the embedding model, the chunk size, the overlap or
`INDEX_VERSION` changes; search settings (`SEARCH_K`, `RERANK_K`, `TOP_K`) take effect without one.

Tests of the application: `.venv\Scripts\python -m pytest tests` (tests that need Ollama are
skipped when it is not running; `-m "not llm"` leaves them out).

## RAGAS evaluation

`ragas_eval.py` answers every question in `evaluation_dataset.json` with the pipeline, then has a
judge LLM score three things, each from 0 to 1:

| Score | Question it answers |
|---|---|
| context relevance | Are the retrieved chunks about the question? |
| faithfulness | Is every claim in the answer supported by the chunks? |
| answer correctness | Does the answer agree with the reference answer? |

The judge is `gemma4:e2b` in Ollama, the same model that writes the answers, with thinking turned
off. Everything stays on this computer and no API key is needed. Start Ollama, then:

    .venv\Scripts\python ragas_eval.py --limit 3          quick check (about 4 minutes)
    .venv\Scripts\python ragas_eval.py                    all questions (about 1 hour)
    .venv\Scripts\python ragas_eval.py --samples eval_runs\<folder>\samples.jsonl
    .venv\Scripts\python ragas_eval.py --resume eval_runs\<folder>

`--samples` re-scores answers from an earlier run without generating them again; reference
answers always come from the current `evaluation_dataset.json`. `--resume` continues a run that
was stopped (Ctrl+C) or retries scores that failed.

Each run folder in `eval_runs/` holds `samples.jsonl` (questions, chunks, answers), `scores.csv`
(one row per question), `summary.json` (averages and settings) and `scores.jsonl` (raw log).
Questions the brochure can't answer (Q47–Q50) are reported separately, because their context
relevance is low by design.

### Before trusting the scores

- Start with `--limit 3` and read `scores.csv`: every score should be a number. An entry in the
  `errors` column means the judge didn't return valid structured output for that metric.
- Grade a few answers yourself and check that the judge's scores agree with yours.
- The judge runs at temperature 0, one request at a time, so it doesn't overload the computer.
- The judge model is recorded in `run.json` and `summary.json` of every run. Runs with different
  judge models can't be compared, and `--resume` refuses to mix them.

### Limitation: self-evaluation bias

The same model, `gemma4:e2b`, writes the answers and grades them. A model tends to rate its own
output too kindly, and a model this small also makes grading mistakes; in testing it gave a
correct, fully supported answer only 0.5 for faithfulness. Use these scores to compare versions of
the pipeline with each other, not as an absolute measure of quality. For research-quality
results, use an independent (ideally larger) judge model, or human evaluation of a sample of answers.

## Limits

- Each question is answered on its own; follow-ups like "and for SC/ST?" don't work.
- RAGAS scores come from the same model that writes the answers, so they are biased and approximate
  (see "Limitation: self-evaluation bias" above).
- Answers can be wrong. Check important dates and fees against the source shown or the official site.
- Broad questions ("list every paper") may get partial answers, because only 3 chunks reach the model.
