"""Source documents and their page text, used to check that ground truth comes from the PDF.

Each page is available in three views:
  raw          PyMuPDF text of the page with struck-out (superseded) text removed
  structured   what extract.py produces for the page: headings, paragraphs and table rows
               written as "Column: value | Column: value"
  with_struck  PyMuPDF text before struck-out text is removed (only to detect superseded text)

A relevant span must appear in the raw or structured view of one of its pages. Page numbers are
1-based PDF page numbers, as shown by a PDF viewer (the number printed on the page is 4 lower).

Extracting the structured view runs OCR and takes about 3 minutes, so page text is cached in
index/page_text/ (ignored by git, like the rest of index/).
"""
import hashlib
import json
import re
import unicodedata
from functools import lru_cache

import config

REGISTRY = config.ROOT / "evaluation" / "data" / "documents.json"
CACHE_DIR = config.INDEX_DIR / "page_text"
CACHE_VERSION = 1   # increase when the page views change


def registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_document(doc_id: str) -> list[str]:
    """Problems that would make the page numbers of this document unreliable."""
    docs = registry()
    if doc_id not in docs:
        return [f"unknown document id {doc_id!r} (not in {REGISTRY.name})"]
    path = config.ROOT / docs[doc_id]["file"]
    if not path.exists():
        return [f"{doc_id}: file {path.name} not found"]
    if sha256(path) != docs[doc_id]["sha256"]:
        return [f"{doc_id}: {path.name} has changed since the dataset was made; "
                "page numbers and spans must be checked again"]
    return []


def _extract_pages(path) -> dict:
    import pymupdf
    from extract import extract, remove_struck_text

    doc = pymupdf.open(path)
    with_struck = [page.get_text() for page in doc]
    raw = []
    for page in doc:
        remove_struck_text(page)
        raw.append(page.get_text())

    structured = [[] for _ in raw]
    for el in extract(path.read_bytes(), lambda i, n: print(f"\rReading page {i} of {n}", end="")):
        lines = [el.text] if el.text else []
        lines += el.rows
        structured[el.page - 1] += lines
    print()
    return {"raw": raw, "structured": ["\n".join(p) for p in structured], "with_struck": with_struck}


@lru_cache(maxsize=None)
def pages(doc_id: str) -> dict:
    """{"raw": [...], "structured": [...], "with_struck": [...]}, one string per page (index 0 = page 1)."""
    info = registry()[doc_id]
    cache = CACHE_DIR / f"{info['sha256'][:16]}-v{CACHE_VERSION}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    data = _extract_pages(config.ROOT / info["file"])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


# ---------- matching ----------

_SUBSTITUTE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                             "\u2010": "-", "\u2011": "-", "\u2013": "-", "\u2014": "-",
                             "\u2212": "-", "\u00ad": None,
                             "\u2022": " ", "\u25aa": " ", "\u25cf": " ", "\u00a0": " "})


def normalize(text: str) -> str:
    """Case, spacing, quotes and dashes don't matter when comparing a span with the PDF."""
    text = unicodedata.normalize("NFKC", text).translate(_SUBSTITUTE).lower()
    return " ".join(text.split())


@lru_cache(maxsize=None)
def _normalized_pages(doc_id: str, view: str) -> list[list[str]]:
    """Each page in normalized form, plus a version with words broken by a line-end hyphen joined."""
    out = []
    for text in pages(doc_id)[view]:
        joined = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        out.append([normalize(text), normalize(joined)])
    return out


def find(doc_id: str, text: str, view: str = "raw") -> list[int]:
    """1-based pages whose text (in this view) contains `text`."""
    needle = normalize(text)
    return [n for n, variants in enumerate(_normalized_pages(doc_id, view), start=1)
            if any(needle in v for v in variants)]


def locate(doc_ids: list[str], span: str) -> dict:
    """Where a span occurs: {"raw": {doc: [pages]}, "structured": {...}, "with_struck": {...}}."""
    return {view: {d: hits for d in doc_ids if (hits := find(d, span, view))}
            for view in ("raw", "structured", "with_struck")}


def page_text(doc_id: str, page: int, view: str = "raw") -> str:
    return pages(doc_id)[view][page - 1]
