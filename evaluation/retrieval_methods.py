"""BM25, dense and hybrid retrieval for evaluation, on top of the production Retriever.

R1 bm25     the production BM25 (rank_bm25.BM25Okapi, retriever.tokenize), top SEARCH_K
R2 dense    BGE embeddings in FAISS IndexFlatIP. Vectors are L2-normalized, so inner product is
            cosine similarity. Queries get the BGE retrieval instruction (config.QUERY_PREFIX),
            documents don't, as the model card recommends. Top SEARCH_K.
R3 hybrid   Reciprocal Rank Fusion of the BM25 and dense top-SEARCH_K lists:
            score(chunk) = sum over lists of 1 / (k + rank). Only ranks are combined, so BM25 scores
            and cosine similarities, which are on unrelated scales, are never added. k is configurable;
            k = config.RRF_CONSTANT reproduces production exactly.

Every method feeds its top RERANK_K candidates to the inherited production Retriever.search():
cross-encoder re-ranking, de-duplication by context and timing are unchanged production code.

The index (chunks.json + vectors.faiss) is cached in index/experiments/retrieval-<hash>/, keyed by the
chunk texts and the embedding model; meta.json records how long building it took.
"""
import hashlib
import json
import pickle
import time

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

import config
from evaluation import chunking
from ingest import embedder
from retriever import Retriever, tokenize

METHODS = {"bm25": "R1 BM25", "dense": "R2 dense (BGE)", "hybrid": "R3 hybrid (RRF)"}


def cached_index(chunks: list[dict], rebuild: bool = False) -> tuple[object, dict]:
    """Folder with chunks.json and vectors.faiss for these chunks, built only if missing (or rebuild)."""
    key = hashlib.sha256((config.EMBED_MODEL + json.dumps([c["search_text"] for c in chunks],
                                                           ensure_ascii=False)).encode()).hexdigest()[:12]
    folder = chunking.EXPERIMENT_INDEX_DIR / f"retrieval-{key}"
    meta_file = folder / "meta.json"
    if meta_file.exists() and not rebuild:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        return folder, {**meta, "cache": "hit"}
    _, times = chunking.build_index(folder.name, chunks)
    start = time.perf_counter()
    BM25Okapi([tokenize(c["search_text"]) for c in chunks])
    meta = {"embedding_model": config.EMBED_MODEL, "chunks": len(chunks), **times,
            "bm25_build_seconds": round(time.perf_counter() - start, 3)}
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder, {**meta, "cache": "built"}


class MethodRetriever(Retriever):
    """Production Retriever whose candidate stage is one of: bm25, dense, hybrid."""

    def __init__(self, folder, method: str, rrf_k: float = config.RRF_CONSTANT,
                 query_prefix: str = config.QUERY_PREFIX):
        super().__init__(folder)
        if method not in METHODS:
            raise ValueError(f"method must be one of {list(METHODS)}")
        self.method, self.rrf_k, self.query_prefix = method, rrf_k, query_prefix

    def lexical(self, question: str) -> tuple[list[int], dict]:
        start = time.perf_counter()
        scores = self.bm25.get_scores(tokenize(question))
        ids = [int(i) for i in np.argsort(-scores)[:config.SEARCH_K] if scores[i] > 0]
        return ids, {"bm25_ms": (time.perf_counter() - start) * 1000}

    def query_vector(self, question: str) -> np.ndarray:
        return embedder().encode([self.query_prefix + question], normalize_embeddings=True)

    def dense(self, question: str) -> tuple[list[int], dict]:
        start = time.perf_counter()
        vector = self.query_vector(question)
        embedded = time.perf_counter()
        _, found = self.index.search(np.asarray(vector, dtype="float32"), config.SEARCH_K)
        return [int(i) for i in found[0] if i >= 0], {
            "query_embedding_ms": (embedded - start) * 1000, "faiss_ms": (time.perf_counter() - embedded) * 1000}

    def ranking(self, question: str) -> tuple[list[int], dict]:
        """The full first-stage ranking (before re-ranking), with per-step timings in ms."""
        start = time.perf_counter()
        timings = {}
        if self.method == "bm25":
            ids, timings = self.lexical(question)
        elif self.method == "dense":
            ids, timings = self.dense(question)
        else:
            dense, t_dense = self.dense(question)
            lexical, t_lex = self.lexical(question)
            fused = {}
            for ranked in (dense, lexical):      # same order and formula as Retriever.candidates
                for rank, i in enumerate(ranked):
                    fused[i] = fused.get(i, 0) + 1 / (self.rrf_k + rank + 1)
            ids = sorted(fused, key=fused.get, reverse=True)
            timings = {**t_dense, **t_lex}
        timings["first_stage_ms"] = (time.perf_counter() - start) * 1000
        return ids, timings

    def candidates(self, question: str) -> list[int]:
        return self.ranking(question)[0][:config.RERANK_K]


def dedup_contexts(chunks: list[dict], ids: list[int], field: str = "context") -> list[int]:
    """Keep the first chunk of each distinct context, as Retriever.search does before the LLM."""
    seen, out = set(), []
    for i in ids:
        if chunks[i][field] not in seen:
            seen.add(chunks[i][field])
            out.append(i)
    return out


def verify_bge(retriever: MethodRetriever, question: str = "What is the application fee?") -> dict:
    """Check that BGE embeds both documents and queries, independently of the ingest.embedder cache."""
    from sentence_transformers import SentenceTransformer
    reference = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    loaded = embedder()
    ids = list(range(min(5, len(retriever.chunks))))
    docs = reference.encode([retriever.chunks[i]["search_text"] for i in ids], normalize_embeddings=True)
    doc_cos = (docs * retriever.index.reconstruct_n(0, len(ids))).sum(axis=1)
    q_ref = reference.encode([config.QUERY_PREFIX + question], normalize_embeddings=True)[0]
    q_used = retriever.query_vector(question)[0]
    q_plain = reference.encode([question], normalize_embeddings=True)[0]
    return {"model": config.EMBED_MODEL,
            "loaded_model": loaded[0].auto_model.config._name_or_path,
            "dimension": int(retriever.index.d), "faiss_index": type(retriever.index).__name__,
            "vectors_normalized": bool(np.allclose(np.linalg.norm(retriever.index.reconstruct_n(0, 20), axis=1), 1, atol=1e-3)),
            "documents_min_cosine_vs_fresh_bge": round(float(doc_cos.min()), 4),
            "query_cosine_vs_fresh_bge_with_prefix": round(float(q_used @ q_ref), 4),
            "query_cosine_vs_without_prefix": round(float(q_used @ q_plain), 4),
            "query_prefix": config.QUERY_PREFIX}


def memory(retriever: MethodRetriever) -> dict:
    """Approximate memory: index structures, model weights, and this process."""
    import psutil

    def weights_mb(model):
        return round(sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 20, 1)

    from retriever import reranker
    return {"faiss_index_mb": round(len(faiss.serialize_index(retriever.index)) / 2 ** 20, 2),
            "bm25_index_mb": round(len(pickle.dumps(retriever.bm25)) / 2 ** 20, 2),
            "chunks_text_mb": round(len(json.dumps(retriever.chunks, ensure_ascii=False).encode()) / 2 ** 20, 2),
            "embedding_model_weights_mb": weights_mb(embedder()),
            "reranker_weights_mb": weights_mb(reranker().model),
            "process_rss_mb": round(psutil.Process().memory_info().rss / 2 ** 20, 1)}
