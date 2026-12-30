"""PDF -> chunks -> embeddings -> FAISS index saved on disk.

Run directly to index a PDF from the terminal:  python ingest.py [file.pdf]
"""
import copy
import hashlib
import json
import os
import re
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np

import config
from extract import extract


BATCH_SIZE = 16
_load_lock = threading.Lock()     # two threads must not load the model twice
_model_lock = threading.Lock()    # the model's tokenizer must not be used by two threads at once


@lru_cache(maxsize=1)
def _load_model():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    return model, copy.deepcopy(model.tokenizer)


def embedder():
    with _load_lock:
        return _load_model()[0]


def counting_tokenizer():
    """A separate copy, so chunking one PDF never waits for the embedding of another."""
    with _load_lock:
        return _load_model()[1]


def encode(texts: list[str]) -> np.ndarray:
    """Embed a few texts. Safe to call from several threads."""
    model = embedder()
    with _model_lock:
        return model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                            show_progress_bar=False)


def count_tokens(text: str) -> int:
    return len(counting_tokenizer().encode(text, add_special_tokens=False, verbose=False))


def split_long(text: str, limit: int) -> list[str]:
    """Split at sentence ends (or words, if one sentence is too long)."""
    if count_tokens(text) <= limit:
        return [text]
    pieces, current = [], ""
    for part in re.split(r"(?<=[.;:?!])\s+", text):
        if count_tokens(part) > limit:
            words = part.split()
            step = max(1, len(words) * limit // (count_tokens(part) + 1) - 5)
            parts = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
        else:
            parts = [part]
        for p in parts:
            if current and count_tokens(f"{current} {p}") > limit:
                pieces.append(current)
                current = p
            else:
                current = f"{current} {p}".strip()
    return pieces + ([current] if current else [])


def make_chunks(elements) -> list[dict]:
    """Each chunk has `search_text` (what we match) and `context` (what the LLM reads).

    For prose they are the same. For tables we match single rows, but give the
    LLM the neighbouring rows too, so it can compare categories.
    """
    chunks, path, buffer = [], {}, []     # buffer: [(page, paragraph)]

    def section():
        return " > ".join(path[k] for k in sorted(path))

    def add(search, context, page, kind, page_starts=None):
        # page: first page (used for citations so far); pages: every page the chunk covers;
        # page_starts: [offset in context, page] where each page begins, for page-break markers.
        starts = page_starts or [[0, page]]
        chunks.append({"id": len(chunks), "page": page, "pages": sorted({p for _, p in starts}),
                       "page_starts": starts, "section": section(), "kind": kind,
                       "search_text": search, "context": context})

    def emit():
        text = f"[{section()}]"
        starts = []
        for page, t in buffer:
            text += "\n"
            if not starts or starts[-1][1] != page:
                starts.append([0 if not starts else len(text), page])
            text += t
        add(text, text, buffer[0][0], "text", starts)

    def flush():
        if sum(len(t) for _, t in buffer) > 25:
            emit()
        buffer.clear()

    for el in elements:
        if el.kind == "heading":
            flush()
            for k in [k for k in path if k >= el.level]:
                del path[k]
            path[el.level] = el.text
        elif el.kind == "text":
            for piece in split_long(el.text, config.CHUNK_TOKENS):
                used = sum(count_tokens(t) for _, t in buffer)
                if buffer and used + count_tokens(piece) > config.CHUNK_TOKENS:
                    tail, size = [], 0
                    for page, t in reversed(buffer):      # overlap: last paragraphs
                        size += count_tokens(t)
                        if size > config.OVERLAP_TOKENS:
                            break
                        tail.insert(0, (page, t))
                    emit()
                    buffer[:] = tail
                buffer.append((el.page, piece))
        else:
            flush()
            title = f"[{section()}]" + (f"\n{el.text}" if el.text else "")
            rows = []
            for row in el.rows:
                pieces = split_long(row, config.CHUNK_TOKENS)
                start = row[:60].rsplit(" ", 1)[0]
                rows += [pieces[0]] + [f"{start} ... (continued) {p}" for p in pieces[1:]]
            group, size = [], 0
            for row in rows + [None]:
                tokens = count_tokens(row) if row else 0
                if group and (row is None or size + tokens > config.CHUNK_TOKENS):
                    context = title + "\n" + "\n".join(f"- {r}" for r in group)
                    for r in group:
                        add(f"{title}\n{r}", context, el.page, "table row")
                    group, size = [], 0
                if row:
                    group.append(row)
                    size += tokens
    flush()
    return chunks


def index_path(pdf_bytes: bytes) -> Path:
    """Same PDF + same settings -> same folder, so nothing is indexed twice."""
    settings = f"{config.EMBED_MODEL}|{config.CHUNK_TOKENS}|{config.OVERLAP_TOKENS}|{config.INDEX_VERSION}"
    return config.INDEX_DIR / hashlib.sha256(pdf_bytes + settings.encode()).hexdigest()[:16]


def is_indexed(folder: Path) -> bool:
    return (folder / "chunks.json").exists()


def read_chunks(pdf_bytes: bytes, status=lambda message: None) -> list[dict]:
    """Step 1: read and split the PDF. Keyword search needs nothing more."""
    elements = extract(pdf_bytes, lambda i, n: status(f"Reading page {i} of {n}"))
    chunks = make_chunks(elements)
    if not chunks:
        raise ValueError("No readable text found. The PDF may be a scan, which needs full OCR.")
    return chunks


def embed_chunks(chunks: list[dict], status=lambda message: None) -> np.ndarray:
    """Step 2: embed in small batches, so a question can be searched between two batches."""
    texts = [c["search_text"] for c in chunks]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))   # similar lengths together: faster
    vectors = None
    for start in range(0, len(order), BATCH_SIZE):
        status(f"Creating embeddings: {start} of {len(order)} chunks")
        batch = order[start:start + BATCH_SIZE]
        encoded = encode([texts[i] for i in batch])
        if vectors is None:
            vectors = np.empty((len(texts), encoded.shape[1]), dtype="float32")
        vectors[batch] = encoded
        time.sleep(0.01)    # lets a waiting question use the model first
    return vectors


def save_index(folder: Path, chunks: list[dict], vectors: np.ndarray) -> None:
    index = faiss.IndexFlatIP(vectors.shape[1])   # inner product of unit vectors = cosine
    index.add(vectors)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "vectors.faiss").write_bytes(faiss.serialize_index(index).tobytes())
    # Written last, in one move: its presence marks the index as complete.
    partial = folder / "chunks.json.partial"
    partial.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(partial, folder / "chunks.json")


def build_index(pdf_bytes: bytes, status=lambda message: None) -> Path:
    """All steps, waiting for the result (terminal use; the app uses jobs.py)."""
    folder = index_path(pdf_bytes)
    if not is_indexed(folder):
        chunks = read_chunks(pdf_bytes, status)
        save_index(folder, chunks, embed_chunks(chunks, status))
    return folder


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pdf = Path(sys.argv[1]) if len(sys.argv) > 1 else config.DEFAULT_PDF
    folder = build_index(pdf.read_bytes(), lambda m: print(f"\r{m:<60}", end="", flush=True))
    print(f"\nIndex ready: {folder}")
