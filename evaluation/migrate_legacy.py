"""Convert evaluation_dataset.json (chunk-ID labels) into the chunk-independent ground-truth format.

python -m evaluation.migrate_legacy [--out FILE] [--force]

For each labelled chunk, the passage (sentence or table row) that best matches the reference answer
is drafted as a relevant span, and kept only if it is found verbatim in the PDF. Questions and
reference answers are copied unchanged. Every record is marked "unverified": the drafted spans,
pages and question types must be checked by a person (see evaluation/README.md).

The legacy file is only read. The output is not overwritten unless --force is given, because it
is meant to be corrected by hand after migration.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import config
from evaluation import dataset, documents
from ingest import index_path

LEGACY = config.ROOT / "evaluation_dataset.json"
DOC_ID = "doc_001"
STOP = set("the a an of for in on at to and or by with is are was be as it this that from which "
           "what who when how can will does do their there its into than then".split())


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+(?:[./][a-z0-9]+)*", documents.normalize(text))
            if w not in STOP and (len(w) > 2 or w.isdigit())}


def passages(chunk: dict) -> list[str]:
    """Candidate spans in a chunk: table rows whole, prose split into sentences and list items."""
    body = chunk["search_text"].split("\n", 1)[-1]          # drop the "[section]" line
    if chunk["kind"] == "table row":
        lines = body.split("\n")
        return [lines[-1]] if lines else []
    parts = []
    for line in body.split("\n"):
        line = re.sub(r"^- ", "", line)
        parts += [p for p in re.split(r"(?<=[.;])\s+", line) if p]
    return parts


def best_span(chunk: dict, question: str, answer: str) -> str | None:
    target, asked = words(answer), words(question)
    pieces = passages(chunk)
    scored = [(len(words(p) & target) + .3 * len(words(p) & asked), i) for i, p in enumerate(pieces)]
    if not scored:
        return None
    score, i = max(scored)
    if score == 0:
        return None
    span = pieces[i]
    # Add the next piece while it still adds answer words (lists often continue past a ';').
    while i + 1 < len(pieces) and len(span) + len(pieces[i + 1]) < dataset.SPAN_MAX:
        gain = words(pieces[i + 1]) & target - words(span)
        if not gain:
            break
        i += 1
        span += " " + pieces[i]
    return span.strip()


def migrate(legacy: list[dict], chunks: list[dict]) -> list[dict]:
    records = []
    for n, item in enumerate(legacy, 1):
        spans, pages, unplaced = [], set(), []
        for cid in item["relevant_chunk_ids"]:
            span = best_span(chunks[cid], item["question"], item["reference_answer"])
            where = documents.locate([DOC_ID], span) if span else None
            hits = where and (where["raw"].get(DOC_ID) or where["structured"].get(DOC_ID))
            if not hits:
                unplaced.append(cid)
                continue
            # The chunk's page is the right one when the same text occurs on several pages.
            page = chunks[cid]["page"] if chunks[cid]["page"] in hits else hits[0]
            if span not in spans:
                spans.append(span)
                pages.add(page)
        answerable = bool(item["relevant_chunk_ids"])
        notes = ["Question and answer copied from evaluation_dataset.json; spans drafted "
                 "automatically from its chunk labels. Check spans, pages, type and groups."]
        if unplaced:
            notes.append(f"No span found for legacy chunk(s) {unplaced}; add the passage by hand.")
        records.append({
            "question_id": f"Q{n:03d}",
            "question": item["question"],
            "question_type": "factual" if answerable else "unanswerable",
            "answerable": answerable,
            "reference_answer": item["reference_answer"],
            "document_ids": [DOC_ID],
            "relevant_pages": sorted(pages),
            "relevant_spans": spans,
            # Default: the spans are alternative places stating the same fact.
            **({"evidence_groups": [list(range(len(spans)))]} if spans else {}),
            "verification": {"status": "unverified", "origin": "legacy_dataset"},
            "legacy_id": item["question_id"],
            "notes": " ".join(notes),
        })
    return records


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=dataset.DATASET)
    parser.add_argument("--force", action="store_true", help="overwrite the output file")
    args = parser.parse_args()
    if args.out.exists() and not args.force:
        sys.exit(f"{args.out} exists and may contain manual corrections; use --force to overwrite.")

    folder = index_path(config.DEFAULT_PDF.read_bytes())
    if not (folder / "chunks.json").exists():
        sys.exit(f"The index the legacy labels refer to is missing: {folder}")
    chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
    legacy = json.loads(LEGACY.read_text(encoding="utf-8"))
    records = migrate(legacy, chunks)
    dataset.write(records, args.out)
    print(f"Wrote {len(records)} records to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
