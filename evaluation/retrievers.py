"""Retriever variants for evaluation, built on the production Retriever without changing it.

production    Retriever.search() exactly as the app runs it: BGE dense top-SEARCH_K and BM25
              top-SEARCH_K, merged with Reciprocal Rank Fusion, top RERANK_K re-ranked by the
              cross-encoder, then de-duplicated by context.
bm25_rerank   The same, but the candidates come from BM25 alone (the production BM25 index and
              tokenizer). Re-ranking, de-duplication and timing are the inherited production code.
"""
import numpy as np

import config
from retriever import Retriever, tokenize


class BM25RerankRetriever(Retriever):
    def candidates(self, question: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(question))
        ranked = [int(i) for i in np.argsort(-scores)[:config.SEARCH_K] if scores[i] > 0]
        return ranked[:config.RERANK_K]


VARIANTS = {
    "production": {"class": Retriever, "first_stage": "hybrid: BGE dense + BM25, RRF fusion",
                   "uses_embeddings": True, "reranker": True},
    "bm25_rerank": {"class": BM25RerankRetriever, "first_stage": "BM25 only",
                    "uses_embeddings": False, "reranker": True},
}


def make(variant: str, folder) -> Retriever:
    return VARIANTS[variant]["class"](folder)


def check_embeddings(retriever: Retriever, n: int = 5) -> dict:
    """Re-embed a few chunks with config.EMBED_MODEL and compare with the vectors in the index.

    Cosine ~1.0 means the index really was built with that model.
    """
    from ingest import embedder
    ids = list(range(min(n, len(retriever.chunks))))
    fresh = embedder().encode([retriever.chunks[i]["search_text"] for i in ids], normalize_embeddings=True)
    stored = retriever.index.reconstruct_n(0, len(ids))
    cosines = (np.asarray(fresh) * stored).sum(axis=1)
    return {"model": config.EMBED_MODEL, "chunks_checked": len(ids),
            "min_cosine": round(float(cosines.min()), 4), "matches_index": bool(cosines.min() > 0.999)}
