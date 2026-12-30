"""Ground-truth evaluation dataset: schema, loading, validation and review commands.

python -m evaluation.dataset validate [--file F] [--strict]   check every record against the PDF
python -m evaluation.dataset stats                            counts by type and verification status
python -m evaluation.dataset show Q001                        a record, with each span shown in its page
python -m evaluation.dataset find "text" [--page N]           search the PDF for a passage to quote
python -m evaluation.dataset verify Q001 --by NAME            mark a record as checked by a person
python -m evaluation.dataset reject Q001 --by NAME --notes "why"
python -m evaluation.dataset import FILE                      add LLM candidates as unverified records

See evaluation/README.md for the record format and the review procedure.
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

import config
from evaluation import documents

DATA_DIR = config.ROOT / "evaluation" / "data"
DATASET = DATA_DIR / "ground_truth.json"
SAMPLE = DATA_DIR / "sample_ground_truth.json"

QUESTION_TYPES = ["factual", "conceptual", "definition", "multi_hop", "unanswerable"]
STATUSES = ["unverified", "verified", "rejected"]
ORIGINS = ["human", "legacy_dataset", "llm_drafted", "llm_generated"]
REQUIRED = {"question_id": str, "question": str, "reference_answer": str, "document_ids": list,
            "relevant_pages": list, "relevant_spans": list, "answerable": bool}
# Optional metadata; the checks that use a field run only when it is present.
OPTIONAL = {"question_type": str, "verification": dict, "evidence_groups": list, "legacy_id": str,
            "notes": str, "absent_terms": list}
# The fields a reviewer checks. Changing any of them after verification needs a new review.
REVIEWED = ["question", "question_type", "answerable", "reference_answer", "document_ids",
            "relevant_pages", "relevant_spans", "evidence_groups"]
MIN_PER_TYPE = {"factual": 10, "conceptual": 5, "definition": 5, "multi_hop": 5, "unanswerable": 4}
SPAN_MIN, SPAN_MAX = 15, 400   # characters; a span should identify one passage, not a page


# ---------- loading ----------

def read(path: Path = DATASET) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(records: list[dict], path: Path = DATASET) -> None:
    Path(path).write_text(json.dumps(records, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load(path: Path = DATASET, verified_only: bool = False, check_pdf: bool = True) -> list[dict]:
    """Records ready for evaluation. Raises ValueError if the file has errors."""
    records = read(path)
    report = validate(records, check_pdf=check_pdf)
    if report.errors:
        raise ValueError(f"{path.name} has {len(report.errors)} errors; run: "
                         f"python -m evaluation.dataset validate --file {path}")
    records = [r for r in records if r.get("verification", {}).get("status") != "rejected"]
    if verified_only:
        records = [r for r in records if r.get("verification", {}).get("status") == "verified"]
    for r in records:
        r.setdefault("evidence_groups", [[i] for i in range(len(r["relevant_spans"]))])
    return records


def content_hash(record: dict) -> str:
    content = {k: record.get(k) for k in REVIEWED}
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


# ---------- validation ----------

class Report:
    def __init__(self):
        self.errors, self.warnings = [], []

    def error(self, qid, message):
        self.errors.append(f"{qid}: {message}")

    def warn(self, qid, message):
        self.warnings.append(f"{qid}: {message}")


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def validate(records: list[dict], check_pdf: bool = True) -> Report:
    report = Report()
    if not isinstance(records, list):
        report.error("file", "must be a JSON list of records")
        return report

    seen_ids, seen_questions = set(), {}
    checked_docs = {}
    for n, r in enumerate(records, 1):
        qid = r.get("question_id", f"record #{n}") if isinstance(r, dict) else f"record #{n}"
        if not isinstance(r, dict):
            report.error(qid, "is not a JSON object")
            continue

        # structure
        broken = False
        for key, kind in REQUIRED.items():
            if key not in r:
                report.error(qid, f"missing field {key!r}")
                broken = True
            elif not isinstance(r[key], kind):
                report.error(qid, f"{key!r} must be {kind.__name__}")
                broken = True
        for key in r.keys() - REQUIRED.keys() - OPTIONAL.keys():
            report.warn(qid, f"unknown field {key!r}")
        for key, kind in OPTIONAL.items():
            if key in r and not isinstance(r[key], kind):
                report.error(qid, f"{key!r} must be {kind.__name__}")
                broken = True
        if broken:
            continue

        if not re.fullmatch(r"Q\d{3}", r["question_id"]):
            report.error(qid, "question_id must look like Q001")
        if qid in seen_ids:
            report.error(qid, "duplicate question_id")
        seen_ids.add(qid)
        key = documents.normalize(r["question"]).rstrip("?")
        if key in seen_questions:
            report.error(qid, f"same question as {seen_questions[key]}")
        seen_questions[key] = qid
        if not r["question"].strip() or not r["reference_answer"].strip():
            report.error(qid, "question and reference_answer must not be empty")
        qtype = r.get("question_type")
        if qtype is not None and qtype not in QUESTION_TYPES:
            report.error(qid, f"question_type must be one of {QUESTION_TYPES}")

        # verification (optional)
        v = r.get("verification")
        if v is not None:
            if v.get("status") not in STATUSES:
                report.error(qid, f"verification.status must be one of {STATUSES}")
            if v.get("origin") not in ORIGINS:
                report.error(qid, f"verification.origin must be one of {ORIGINS}")
            if v.get("status") in ("verified", "rejected"):
                if not v.get("verified_by") or not v.get("verified_at"):
                    report.error(qid, f"{v['status']} records need verified_by and verified_at")
            if v.get("status") == "verified" and v.get("content_hash") != content_hash(r):
                report.error(qid, "changed after it was verified; review it again "
                                  f"(python -m evaluation.dataset verify {qid} --by NAME)")

        spans, pages, groups = r["relevant_spans"], r["relevant_pages"], r.get("evidence_groups")
        if not all(isinstance(s, str) and s.strip() for s in spans):
            report.error(qid, "relevant_spans must be non-empty strings")
            continue
        if not all(isinstance(p, int) and p >= 1 for p in pages):
            report.error(qid, "relevant_pages must be positive integers (1-based PDF pages)")
            continue
        if pages != sorted(set(pages)):
            report.warn(qid, "relevant_pages should be sorted and without repeats")

        # answerable vs. evidence
        if r["answerable"]:
            if not spans or not pages:
                report.error(qid, "an answerable question needs relevant_spans and relevant_pages")
            if qtype == "unanswerable":
                report.error(qid, "question_type is 'unanswerable' but answerable is true")
        else:
            if spans or pages or groups:
                report.error(qid, "an unanswerable question must have no spans, pages or groups")
            if qtype is not None and qtype != "unanswerable":
                report.error(qid, "answerable is false, so question_type must be 'unanswerable'")

        # evidence groups: each group is one required fact; any span in the group supports it
        if groups is not None:
            flat = [i for g in groups for i in (g if isinstance(g, list) else [None])]
            if not all(isinstance(i, int) for i in flat) or sorted(flat) != list(range(len(spans))):
                report.error(qid, "evidence_groups must use each span index exactly once")
        n_groups = len(groups) if groups is not None else len(spans)
        if qtype == "multi_hop" and n_groups < 2:
            report.error(qid, "a multi_hop question needs at least two evidence groups")

        for i, s in enumerate(spans):
            if len(s) < SPAN_MIN:
                report.warn(qid, f"span {i} is very short ({len(s)} chars); it may match many places")
            if len(s) > SPAN_MAX:
                report.warn(qid, f"span {i} is long ({len(s)} chars); quote only the passage needed")

        missing = sorted(_numbers(r["reference_answer"]) - _numbers(" ".join(spans))
                         - _numbers(r["question"]))
        if r["answerable"] and missing:
            report.warn(qid, f"numbers in the answer not found in any span: {', '.join(missing)} "
                             "(fine if computed from the spans; otherwise check the answer)")

        if not check_pdf:
            continue

        # against the PDF
        for d in r["document_ids"]:
            if d not in checked_docs:
                checked_docs[d] = documents.check_document(d)
                for problem in checked_docs[d]:
                    report.error("documents", problem)
        if any(checked_docs[d] for d in r["document_ids"]):
            continue
        if not r["document_ids"] and r["answerable"]:
            report.error(qid, "document_ids is empty")
        limit = max([documents.registry()[d]["pages"] for d in r["document_ids"]] or [0])
        for p in pages:
            if p > limit:
                report.error(qid, f"page {p} does not exist (the document has {limit} pages)")

        used_pages = set()
        for i, s in enumerate(spans):
            found = documents.locate(r["document_ids"], s)
            on = {p for view in ("raw", "structured") for hits in found[view].values() for p in hits}
            if not on:
                if found["with_struck"]:
                    report.error(qid, f"span {i} contains struck-out (superseded) text")
                else:
                    report.error(qid, f"span {i} is not in the PDF: {s[:70]!r}")
                continue
            if not on & set(pages):
                report.error(qid, f"span {i} is on page(s) {sorted(on)}, none of which is in relevant_pages")
            used_pages |= on & set(pages)
        for p in sorted(set(pages) - used_pages):
            report.warn(qid, f"page {p} is listed but none of the spans is on it")

        for term in r.get("absent_terms", []):
            pattern = re.compile(rf"\b{re.escape(documents.normalize(term))}\b")
            for d in r["document_ids"] or list(documents.registry()):
                pages_with = [n for n, t in enumerate(documents.pages(d)["raw"], 1)
                              if pattern.search(documents.normalize(t))]
                if pages_with:
                    report.error(qid, f"absent_terms: {term!r} does occur, on pages {pages_with}")

    typed = [r for r in records if isinstance(r, dict) and "question_type" in r]
    counts = {t: sum(r["question_type"] == t for r in typed) for t in QUESTION_TYPES}
    for t, low in MIN_PER_TYPE.items():
        if counts[t] < low and len(typed) >= 30:
            report.warn("coverage", f"only {counts[t]} {t} questions (aim for at least {low})")
    return report


# ---------- commands ----------

def find_record(records: list[dict], qid: str) -> dict:
    for r in records:
        if r["question_id"] == qid:
            return r
    sys.exit(f"No record {qid}")


def cmd_validate(args) -> int:
    records = read(args.file)
    report = validate(records)
    for e in report.errors:
        print(f"ERROR    {e}")
    for w in report.warnings:
        print(f"warning  {w}")
    print(f"\n{len(records)} records, {len(report.errors)} errors, {len(report.warnings)} warnings")
    cmd_stats(args, records)
    return 1 if report.errors or (args.strict and report.warnings) else 0


def cmd_stats(args, records=None) -> int:
    records = records or read(args.file)
    answerable = sum(r.get("answerable") is True for r in records)
    print(f"\n{len(records)} questions: {answerable} answerable, {len(records) - answerable} unanswerable")
    if any("question_type" in r for r in records):
        print("by type: " + ", ".join(f"{t} {sum(r.get('question_type') == t for r in records)}"
                                      for t in QUESTION_TYPES))
    if any("verification" in r for r in records):
        print("by status: " + ", ".join(
            f"{s} {sum(r.get('verification', {}).get('status') == s for r in records)}" for s in STATUSES))
    return 0


def _context(text: str, span: str, width: int = 160) -> str:
    """The page text around a span (in normalized form), with the span in >>> <<< brackets."""
    flat, needle = documents.normalize(text), documents.normalize(span)
    start = flat.find(needle)
    if start < 0:
        flat = documents.normalize(re.sub(r"(\w)-\n(\w)", r"\1\2", text))
        start = flat.find(needle)
    if start < 0:
        return "(not found in this view)"
    end = start + len(needle)
    return (f"...{flat[max(0, start - width):start]}>>>{flat[start:end]}<<<"
            f"{flat[end:end + width]}...")


def cmd_show(args) -> int:
    r = find_record(read(args.file), args.qid)
    print(json.dumps({k: v for k, v in r.items() if k != "relevant_spans"}, indent=1, ensure_ascii=False))
    for i, s in enumerate(r["relevant_spans"]):
        found = documents.locate(r["document_ids"], s)
        print(f"\nspan {i}: {s}")
        for view in ("raw", "structured"):
            for d, hits in found[view].items():
                print(f"  {view} {d} pages {hits}")
                print("  " + _context(documents.page_text(d, hits[0], view), s))
        if not found["raw"] and not found["structured"]:
            print("  NOT FOUND in the PDF" + (" (only in struck-out text)" if found["with_struck"] else ""))
    return 0


def cmd_find(args) -> int:
    doc = args.doc
    for view in ("raw", "structured"):
        hits = documents.find(doc, args.text, view)
        if args.page:
            hits = [p for p in hits if p == args.page]
        print(f"{view}: pages {hits or 'none'}")
        for p in hits[:5]:
            print(f"  p{p}: " + _context(documents.page_text(doc, p, view), args.text, 120))
    return 0


def _set_status(args, status: str) -> int:
    records = read(args.file)
    r = find_record(records, args.qid)
    if status == "verified":
        report = validate([r])
        if report.errors:
            for e in report.errors:
                print(f"ERROR    {e}")
            sys.exit("Fix these before verifying.")
    r.setdefault("verification", {"origin": "human"}).update(status=status, verified_by=args.by, verified_at=date.today().isoformat(),
                             content_hash=content_hash(r))
    if args.notes:
        r["notes"] = (r.get("notes", "") + f" [{args.by}: {args.notes}]").strip()
    write(records, args.file)
    print(f"{args.qid}: {status} by {args.by}")
    return 0


def cmd_import(args) -> int:
    """Append LLM candidates (from generate_questions.py) as unverified records with new IDs."""
    records = read(args.file)
    candidates = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    next_id = max(int(r["question_id"][1:]) for r in records) + 1
    added = 0
    for c in candidates:
        if c.get("span_check") != "ok" and not args.include_failed:
            continue
        record = {k: c[k] for k in REQUIRED if k in c}
        record["question_id"] = f"Q{next_id:03d}"
        record["verification"] = {"status": "unverified", "origin": "llm_generated",
                                  "generated_by": c.get("generated_by")}
        record["notes"] = "LLM-generated: question, answer and spans need human verification."
        if validate([record], check_pdf=False).errors:
            print(f"skipped invalid candidate: {c.get('question', '')[:60]}")
            continue
        records.append(record)
        next_id += 1
        added += 1
    write(records, args.file)
    print(f"Added {added} unverified records to {Path(args.file).name}")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, default=DATASET, help="dataset file (default: ground_truth.json)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("validate")
    p.add_argument("--strict", action="store_true", help="fail on warnings too")
    sub.add_parser("stats")
    p = sub.add_parser("show")
    p.add_argument("qid")
    p = sub.add_parser("find")
    p.add_argument("text")
    p.add_argument("--page", type=int)
    p.add_argument("--doc", default="doc_001")
    for name in ("verify", "reject"):
        p = sub.add_parser(name)
        p.add_argument("qid")
        p.add_argument("--by", required=True, help="name of the person who checked the record")
        p.add_argument("--notes", required=name == "reject")
    p = sub.add_parser("import")
    p.add_argument("candidates")
    p.add_argument("--include-failed", action="store_true",
                   help="also import candidates whose spans were not found in the PDF")
    args = parser.parse_args()
    commands = {"validate": cmd_validate, "stats": cmd_stats, "show": cmd_show, "find": cmd_find,
                "verify": lambda a: _set_status(a, "verified"),
                "reject": lambda a: _set_status(a, "rejected"), "import": cmd_import}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
