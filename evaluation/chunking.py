"""Chunk the brochure with different chunk sizes and overlaps, and build experiment indexes.

Two chunkers, both using the production tokenizer (ingest.count_tokens, the BGE tokenizer):

production  ingest.make_chunks unchanged, with CHUNK_TOKENS / OVERLAP_TOKENS set temporarily.
            It counts only the paragraphs (or table rows) against the limit: the "[section]"
            header line and line breaks are added afterwards, so chunks can exceed the limit.
strict      The same algorithm (sections, paragraphs, sentence splits, table rows with
            neighbouring rows as context, paragraph-level overlap), but the limit applies to the
            complete chunk text, header included. Every chunk is checked after chunking.

Overlap, in both: when a chunk is full, the next one starts with the previous chunk's last whole
paragraphs, as many as fit in `overlap` tokens. A trailing paragraph longer than `overlap` gives no
overlap. Table rows are grouped without overlap. The realized overlap is measured by chunk_stats.

Extracted elements are cached in index/page_text/ (extraction with OCR takes ~3 minutes), and
experiment indexes are written to index/experiments/, so the production index is never touched.
"""
import json
import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict

import faiss
import numpy as np

import config
import ingest
from evaluation import documents
from extract import Element, extract
from ingest import count_tokens, split_long

EXPERIMENT_INDEX_DIR = config.INDEX_DIR / "experiments"
ELEMENTS_VERSION = 1


def elements(doc_id: str = "doc_001") -> tuple[list[Element], dict]:
    """extract.extract() output for the document, cached. Returns (elements, timing info)."""
    info = documents.registry()[doc_id]
    cache = documents.CACHE_DIR / f"elements-{info['sha256'][:16]}-v{ELEMENTS_VERSION}.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        return [Element(**e) for e in data["elements"]], {"extraction": "cached",
                                                          "extraction_seconds": data["seconds"]}
    start = time.perf_counter()
    found = extract((config.ROOT / info["file"]).read_bytes())
    seconds = round(time.perf_counter() - start, 1)
    documents.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"seconds": seconds, "elements": [asdict(e) for e in found]},
                                ensure_ascii=False), encoding="utf-8")
    return found, {"extraction": "fresh", "extraction_seconds": seconds}


@contextmanager
def chunk_settings(chunk_tokens: int, overlap_tokens: int):
    """Set config.CHUNK_TOKENS / OVERLAP_TOKENS for the duration of a block, then restore them."""
    saved = config.CHUNK_TOKENS, config.OVERLAP_TOKENS
    config.CHUNK_TOKENS, config.OVERLAP_TOKENS = chunk_tokens, overlap_tokens
    try:
        yield
    finally:
        config.CHUNK_TOKENS, config.OVERLAP_TOKENS = saved


def production_chunks(els: list[Element], chunk_tokens: int, overlap_tokens: int) -> list[dict]:
    with chunk_settings(chunk_tokens, overlap_tokens):
        return ingest.make_chunks(els)


def strict_chunks(els: list[Element], limit: int, overlap: int) -> list[dict]:
    """ingest.make_chunks with the token limit applied to the whole chunk text (header included)."""
    chunks, path, buffer = [], {}, []     # buffer: [(page, paragraph)]

    def section():
        return " > ".join(path[k] for k in sorted(path))

    def text_of(parts):
        return f"[{section()}]\n" + "\n".join(t for _, t in parts)

    def add(search, context, page, kind):
        chunks.append({"id": len(chunks), "page": page, "section": section(), "kind": kind,
                       "search_text": search, "context": context})

    def emit():
        text = text_of(buffer)
        add(text, text, buffer[0][0], "text")

    def flush():
        if sum(len(t) for _, t in buffer) > 25:
            emit()
        buffer.clear()

    for el in els:
        if el.kind == "heading":
            flush()
            for k in [k for k in path if k >= el.level]:
                del path[k]
            path[el.level] = el.text
        elif el.kind == "text":
            budget = max(16, limit - count_tokens(text_of([])) - 1)
            for piece in split_long(el.text, budget):
                if buffer and count_tokens(text_of(buffer + [(el.page, piece)])) > limit:
                    tail = []
                    for page, t in reversed(buffer):      # overlap: last whole paragraphs
                        candidate = [(page, t)] + tail
                        if count_tokens("\n".join(x for _, x in candidate)) > overlap:
                            break
                        tail = candidate
                    emit()
                    while tail and count_tokens(text_of(tail + [(el.page, piece)])) > limit:
                        tail.pop(0)                         # leave room for the new paragraph
                    buffer[:] = tail
                buffer.append((el.page, piece))
        else:
            flush()
            title = f"[{section()}]" + (f"\n{el.text}" if el.text else "")
            budget = max(16, limit - count_tokens(title + "\n- ") - 1)
            rows = []
            for row in el.rows:
                pieces = split_long(row, budget)
                start = row[:60].rsplit(" ", 1)[0]
                rows += [pieces[0]] + [f"{start} ... (continued) {p}" for p in pieces[1:]]

            def context_of(group):
                return title + "\n" + "\n".join(f"- {r}" for r in group)

            group = []
            for row in rows + [None]:
                if group and (row is None or count_tokens(context_of(group + [row])) > limit):
                    context = context_of(group)
                    for r in group:
                        add(f"{title}\n{r}", context, el.page, "table row")
                    group = []
                if row:
                    group.append(row)
    flush()
    return chunks


CHUNKERS = {"production": production_chunks, "strict": strict_chunks}


def build_index(name: str, chunks: list[dict]) -> tuple[object, dict]:
    """Embed chunks with the production embedder into a fresh FAISS index (same as ingest.build_index)."""
    folder = EXPERIMENT_INDEX_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    vectors = ingest.embedder().encode([c["search_text"] for c in chunks], batch_size=16,
                                       normalize_embeddings=True, show_progress_bar=False)
    embedded = time.perf_counter()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.asarray(vectors, dtype="float32"))
    built = time.perf_counter()
    (folder / "vectors.faiss").write_bytes(faiss.serialize_index(index).tobytes())
    (folder / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder, {"embedding_seconds": round(embedded - start, 2), "faiss_seconds": round(built - embedded, 3)}


def _realized_overlap(chunks: list[dict]) -> dict:
    """Shared trailing/leading paragraphs between consecutive prose chunks of the same section."""
    text = [c for c in chunks if c["kind"] == "text"]
    boundaries, overlapping, tokens = 0, 0, []
    for a, b in zip(text, text[1:]):
        if a["section"] != b["section"]:
            continue
        boundaries += 1
        pa, pb = a["search_text"].split("\n")[1:], b["search_text"].split("\n")[1:]
        shared = 0
        for n in range(min(len(pa), len(pb)), 0, -1):
            if pa[-n:] == pb[:n]:
                shared = n
                break
        if shared:
            overlapping += 1
            tokens.append(count_tokens("\n".join(pb[:shared])))
    return {"prose_boundaries": boundaries, "boundaries_with_overlap": overlapping,
            "share_with_overlap": round(overlapping / boundaries, 3) if boundaries else None,
            "mean_overlap_tokens_when_present": round(statistics.mean(tokens), 1) if tokens else 0}


def chunk_stats(chunks: list[dict], limit: int, model_limit: int = 512) -> dict:
    """Sizes in production tokens (and characters) of what is searched and what the LLM reads."""
    search = [count_tokens(c["search_text"]) for c in chunks]
    contexts = list(dict.fromkeys(c["context"] for c in chunks))
    context = [count_tokens(t) for t in contexts]

    def describe(values):
        return {"mean": round(statistics.mean(values), 1), "median": statistics.median(values),
                "min": min(values), "max": max(values)}

    return {"chunks": len(chunks), "prose_chunks": sum(c["kind"] == "text" for c in chunks),
            "table_row_chunks": sum(c["kind"] == "table row" for c in chunks),
            "distinct_contexts": len(contexts),
            "search_text_tokens": describe(search), "context_tokens": describe(context),
            "context_chars": describe([len(t) for t in contexts]),
            "over_limit": {"search_text": sum(v > limit for v in search), "context": sum(v > limit for v in context),
                           "worst_excess_tokens": max(0, max(search + context) - limit)},
            "over_embedding_limit": sum(v > model_limit - 2 for v in search),   # 2 special tokens
            "overlap": _realized_overlap(chunks)}
