"""The PDFs the app knows: uploaded files saved on this computer, plus the built-in brochure.

library/<id>.pdf      the uploaded files; the id is a hash of the content
library/library.json  names, page counts and which PDFs are searched"""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import config
import ingest
import jobs

DIR = config.ROOT / "library"
_lock = threading.RLock()

# Runs in its own process: PyMuPDF must not be used by two threads at once, and a PDF may be
# being read in the background at this moment.
_COUNT_PAGES = """
import sys, pymupdf
doc = pymupdf.open(sys.argv[1], filetype="pdf")
print("locked" if doc.needs_pass else len(doc))
"""


@dataclass
class Document:
    id: str
    name: str
    pages: int
    selected: bool
    path: Path

    @property
    def built_in(self) -> bool:
        return self.path == config.DEFAULT_PDF

    @property
    def job(self) -> jobs.Job:
        """The background work for this PDF; started if it is not indexed yet."""
        return jobs.submit(self.path.read_bytes())


def _read() -> dict:
    path = DIR / "library.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write(records: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / ".gitignore").write_text("*\n", encoding="utf-8")    # uploads never go into git
    partial = DIR / "library.json.partial"
    partial.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(partial, DIR / "library.json")


def _id(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()[:16]


def count_pages(path: Path) -> int:
    """Raises ValueError, with a message for the user, if the PDF can't be used."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run([sys.executable, "-I", "-c", _COUNT_PAGES, str(path)],
                                capture_output=True, text=True, timeout=60, creationflags=flags)
    except subprocess.TimeoutExpired:
        raise ValueError("The file took too long to open.") from None
    output = result.stdout.strip().split("\n")[-1]
    if output == "locked":
        raise ValueError("The PDF is password-protected.")
    if result.returncode or not output.isdigit() or output == "0":
        raise ValueError("The file is damaged or is not a PDF.")
    return int(output)


def documents() -> list[Document]:
    """The built-in brochure first, then uploads in the order they were added."""
    with _lock:
        records = _read()
        if config.DEFAULT_PDF.exists():
            built_in = _id(config.DEFAULT_PDF.read_bytes())
            if built_in not in records:
                records = {built_in: {"name": config.DEFAULT_PDF.name, "selected": True,
                                      "pages": count_pages(config.DEFAULT_PDF)}, **records}
                _write(records)
        else:
            built_in = None
        found = []
        for id, r in records.items():
            path = config.DEFAULT_PDF if id == built_in else DIR / f"{id}.pdf"
            if path.exists():
                found.append(Document(id, r["name"], r["pages"], r["selected"], path))
        return sorted(found, key=lambda d: not d.built_in)


def add(name: str, pdf_bytes: bytes) -> tuple[Document, bool]:
    """Save a PDF and select it for searching. The second value is False if it was already there."""
    id = _id(pdf_bytes)
    with _lock:
        existing = documents()
        for document in existing:
            if document.id == id:
                select(id, True)
                document.selected = True
                return document, False
        DIR.mkdir(parents=True, exist_ok=True)
        partial = DIR / f"{id}.partial"
        partial.write_bytes(pdf_bytes)
        try:
            pages = count_pages(partial)
        except ValueError:
            partial.unlink()
            raise
        os.replace(partial, DIR / f"{id}.pdf")
        # Two different PDFs with one name could not be told apart in the sources.
        names, stem, unique, n = {d.name for d in existing}, name, name, 1
        while unique in names:
            n += 1
            unique = re.sub(r"(\.pdf)?$", rf" ({n})\1", stem, count=1, flags=re.I)
        records = _read()
        records[id] = {"name": unique, "pages": pages, "selected": True}
        _write(records)
        return Document(id, unique, pages, True, DIR / f"{id}.pdf"), True


def select(id: str, selected: bool) -> None:
    with _lock:
        records = _read()
        if id in records:
            records[id]["selected"] = selected
            _write(records)


def remove(document: Document) -> None:
    """Delete an upload: the saved copy and its search index. Not while it is being processed."""
    if document.built_in:
        raise ValueError("The built-in brochure can't be removed.")
    with _lock:
        if not document.path.exists():
            return
        job = document.job
        if job.state in (jobs.READING, jobs.EMBEDDING):
            raise ValueError("Wait until the PDF has been processed.")
        jobs.forget(job)
        folder = ingest.index_path(document.path.read_bytes())
        records = _read()
        records.pop(document.id, None)
        _write(records)
        document.path.unlink()
        for name in ("chunks.json", "vectors.faiss"):
            (folder / name).unlink(missing_ok=True)
        if folder.exists() and not any(folder.iterdir()):
            folder.rmdir()


def progress(job: jobs.Job) -> float:
    """How far the current step is, from 0 to 1, taken from the job's 'x of y' message."""
    numbers = re.search(r"(\d+) of (\d+)", job.message)
    return min(1.0, int(numbers[1]) / max(1, int(numbers[2]))) if numbers else 0.0
