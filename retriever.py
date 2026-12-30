"""Question -> FAISS + BM25 -> rank fusion -> cross-encoder re-ranking -> top chunks."""
import json
import re
import time
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

import config
from ingest import encode

STOPWORDS = set("a an the is are was were be of for in on at to and or by with what which who when "
                "where how do does did can i my me it this that from as will there".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=512)


def load_index(folder: Path) -> tuple[list[dict], faiss.Index]:
    chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
    index = faiss.deserialize_index(np.frombuffer((folder / "vectors.faiss").read_bytes(), dtype="uint8"))
    if index.ntotal != len(chunks):
        raise ValueError(f"Damaged index. Delete {folder} and index the PDF again.")
    return chunks, index


class Retriever:
    """Searches one PDF, or several as one collection.

    folders: an index folder from ingest.build_index, or a list of them.
    names: document names, one per folder; each chunk then carries "document" for citations.
    pending: (chunks, name) of PDFs that are read but not embedded yet; these are found by
    keyword only, then re-ranked like the rest."""
    CACHE_SIZE = 128   # recent questions whose results are kept

    def __init__(self, folders: Path | list[Path], names: list[str] | None = None,
                 pending: list[tuple[list[dict], str]] = ()):
        folders = [Path(folders)] if isinstance(folders, (str, Path)) else [Path(f) for f in folders]
        if not folders and not pending:
            raise ValueError("No document to search.")
        if names is not None and len(names) != len(folders):
            raise ValueError("Give one name per index folder.")
        self.chunks, indexes = [], []
        for n, folder in enumerate(folders):
            chunks, index = load_index(folder)
            if names is not None:
                chunks = [{**c, "document": names[n]} for c in chunks]
            self.chunks += chunks
            indexes.append(index)
        # Pending chunks come last, so positions in the vector index still match self.chunks.
        self.always = []     # BM25 can't score a PDF of a few chunks, so these always reach the re-ranker
        for chunks, name in pending:
            if len(chunks) <= config.RERANK_K:
                self.always += range(len(self.chunks), len(self.chunks) + len(chunks))
            self.chunks += [{**c, "document": name} for c in chunks]
        if not indexes:
            self.index = None
        elif len(indexes) == 1:
            self.index = indexes[0]
        else:   # one flat index over all documents: the same exact search as for one PDF
            self.index = faiss.IndexFlatIP(indexes[0].d)
            for index in indexes:
                self.index.add(index.reconstruct_n(0, index.ntotal))
        self.bm25 = BM25Okapi([tokenize(c["search_text"]) for c in self.chunks])
        self.cache = {}

    def candidates(self, question: str) -> list[int]:
        """Merge meaning-based and keyword-based results by rank."""
        if self.index is None:
            dense = [[]]
        else:
            vector = encode([config.QUERY_PREFIX + question])
            _, dense = self.index.search(np.asarray(vector, dtype="float32"), config.SEARCH_K)
        scores = self.bm25.get_scores(tokenize(question))
        keyword = [i for i in np.argsort(-scores)[:config.SEARCH_K] if scores[i] > 0]

        fused = {}
        for ranking in (dense[0], keyword):
            for rank, i in enumerate(ranking):
                if i >= 0:
                    fused[int(i)] = fused.get(int(i), 0) + 1 / (config.RRF_CONSTANT + rank + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:config.RERANK_K]
        return best + [i for i in self.always if i not in best]

    def search(self, question: str, top_k: int = config.TOP_K) -> tuple[list[dict], dict]:
        """Top chunks for a question. A repeated question is answered from the cache."""
        key = (" ".join(question.split()), top_k)
        if key in self.cache:
            results, timing = self.cache[key]
            return [dict(r) for r in results], {**timing, "cached": True}
        results, timing = self._search(question, top_k)
        if len(self.cache) >= self.CACHE_SIZE:
            self.cache.pop(next(iter(self.cache)))   # drop the oldest
        self.cache[key] = (results, timing)
        return [dict(r) for r in results], {**timing, "cached": False}

    def _search(self, question: str, top_k: int) -> tuple[list[dict], dict]:
        start = time.perf_counter()
        ids = self.candidates(question)
        searched = time.perf_counter()
        scores = reranker().predict([(question, self.chunks[i]["search_text"]) for i in ids],
                                    show_progress_bar=False) if ids else []   # no keyword matched
        results, seen = [], set()
        for i, score in sorted(zip(ids, scores), key=lambda x: -x[1]):
            chunk = self.chunks[i]
            if chunk["context"] in seen:    # another row of a table we already have
                continue
            seen.add(chunk["context"])
            results.append({**chunk, "score": float(score)})
        timing = {"search": searched - start, "rerank": time.perf_counter() - searched,
                  "candidate_pages": [self.chunks[i]["page"] for i in ids]}
        return results[:top_k], timing
