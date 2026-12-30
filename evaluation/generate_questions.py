"""Draft candidate questions from PDF pages with the local LLM, for a person to review.

python -m evaluation.generate_questions --pages 26 27 [--type definition] [--per-page 2]

Candidates are written to evaluation/data/candidates/<time>.json, never to the dataset. Each
candidate's spans are checked against the PDF: "span_check" is "ok" only if every span is found
verbatim on its page. To add candidates to the dataset as UNVERIFIED records:

python -m evaluation.dataset import evaluation/data/candidates/<time>.json

LLM output is never ground truth: a person must check each question, answer and span and then run
`python -m evaluation.dataset verify`. Multi-hop and unanswerable questions are better written by
hand, because a small model rarely gets them right.
"""
import argparse
import json
import sys
from datetime import datetime

import ollama

import config
from evaluation import dataset, documents

CANDIDATES_DIR = dataset.DATA_DIR / "candidates"
TYPES = ["factual", "conceptual", "definition"]

PROMPT = """You write test questions for a question-answering system about an exam brochure.
Below is the text of page {page}. Write {n} {qtype} question(s) that this page answers.

Question types:
- factual: asks for a specific fact (a date, amount, name, rule)
- conceptual: asks why or how something works
- definition: asks what a term means

Rules:
- Each question must be answerable from this page alone.
- The answer must use only information on this page.
- "spans": copy 1 to 3 passages from the page EXACTLY, character for character, that contain the
  answer. Each passage should be one sentence or table row, at most 300 characters.
- Write questions the way a candidate would ask them.

Reply with JSON: {{"questions": [{{"question": "...", "answer": "...", "spans": ["..."]}}]}}

Page {page} text:
{text}"""

SCHEMA = {"type": "object", "properties": {"questions": {"type": "array", "items": {
    "type": "object", "required": ["question", "answer", "spans"],
    "properties": {"question": {"type": "string"}, "answer": {"type": "string"},
                   "spans": {"type": "array", "items": {"type": "string"}}}}}},
    "required": ["questions"]}


def generate(doc_id: str, page: int, qtype: str, n: int) -> list[dict]:
    text = documents.page_text(doc_id, page, "structured") or documents.page_text(doc_id, page)
    reply = ollama.chat(model=config.LLM_MODEL, format=SCHEMA, think=False,
                        options={"temperature": 0.3, "num_ctx": config.NUM_CTX},
                        messages=[{"role": "user", "content": PROMPT.format(
                            page=page, n=n, qtype=qtype, text=text[:12000])}])
    items = json.loads(reply.message.content).get("questions", [])
    candidates = []
    for item in items[:n]:
        spans = [s.strip() for s in item.get("spans", []) if s.strip()]
        found = [documents.locate([doc_id], s) for s in spans]
        ok = [bool(f["raw"].get(doc_id, []) + f["structured"].get(doc_id, [])) for f in found]
        on_page = [page in f["raw"].get(doc_id, []) + f["structured"].get(doc_id, []) for f in found]
        candidates.append({
            "question": item.get("question", "").strip(),
            "question_type": qtype,
            "answerable": True,
            "reference_answer": item.get("answer", "").strip(),
            "document_ids": [doc_id],
            "relevant_pages": [page],
            "relevant_spans": spans,
            "span_check": "ok" if spans and all(on_page) else "failed",
            "span_problems": [s for s, good in zip(spans, ok) if not good],
            "generated_by": config.LLM_MODEL,
            "verification": {"status": "unverified", "origin": "llm_generated"},
        })
    return candidates


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=int, nargs="+", required=True, help="1-based PDF pages")
    parser.add_argument("--type", choices=TYPES, default="factual")
    parser.add_argument("--per-page", type=int, default=2)
    parser.add_argument("--doc", default="doc_001")
    args = parser.parse_args()
    problems = documents.check_document(args.doc)
    if problems:
        sys.exit("\n".join(problems))

    candidates = []
    for page in args.pages:
        try:
            found = generate(args.doc, page, args.type, args.per_page)
        except (ollama.ResponseError, ConnectionError, OSError) as error:
            sys.exit(f"Ollama failed: {error}. Start Ollama and check: ollama pull {config.LLM_MODEL}")
        except json.JSONDecodeError:
            print(f"page {page}: the model did not return valid JSON; skipped")
            continue
        candidates += found
        for c in found:
            print(f"page {page} [{c['span_check']}] {c['question']}")

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    out = CANDIDATES_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(candidates, indent=1, ensure_ascii=False), encoding="utf-8")
    good = sum(c["span_check"] == "ok" for c in candidates)
    print(f"\n{len(candidates)} candidates ({good} with all spans found on their page) -> {out}")
    print("All are UNVERIFIED. Review them before importing; see evaluation/README.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
