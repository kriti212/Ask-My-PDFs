"""Decide which chunks are relevant to a question, from its ground-truth passages (spans).

Relevance is computed from text, never from chunk IDs, so it works for any chunking.

Coverage of a span by a chunk
    Both are normalized (documents.normalize: case, spacing, quotes, dashes) and split into word
    tokens; punctuation is ignored. A span token counts as covered if it is part of a run of
    NGRAM consecutive span tokens that also occurs, in the same order, in the chunk.
        coverage = covered span tokens / all span tokens          (0.0 to 1.0)
    A span wholly inside the chunk has coverage 1.0. A span cut by a chunk boundary has the share
    that falls in each chunk. Requiring runs of 3 tokens stops scattered common words ("of the")
    from counting. Spans shorter than NGRAM tokens must appear whole.

Partially matching chunks
    A chunk supports a span if coverage >= threshold (default 0.5: at least half of the passage).
    Relevance is binary: a chunk is relevant if it supports at least one span of the question, and
    it covers the evidence groups of the spans it supports. Coverage values are saved with the
    results so the threshold's effect can be checked.

Manual labels (data/relevance_labels.json) override the computed decision for one chunk text:
    [{"question_id": "Q002", "chunk_hash": "3f9c0d1a2b4e", "relevant": true, "groups": [0],
      "note": "why"}]
    chunk_hash is chunk_hash(text) of the text being judged (printed in the per-question results),
    so a label applies to that exact text in any configuration that produces it.
"""
import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from evaluation import documents
from evaluation.dataset import DATA_DIR

LABELS = DATA_DIR / "relevance_labels.json"
NGRAM = 3
THRESHOLD = 0.5


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", documents.normalize(text))


def chunk_hash(text: str) -> str:
    return hashlib.sha256(" ".join(tokens(text)).encode()).hexdigest()[:12]


@lru_cache(maxsize=4096)
def _ngrams(text: str, n: int) -> frozenset:
    t = tokens(text)
    return frozenset(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def coverage(span: str, text: str, ngram: int = NGRAM) -> float:
    """Share of the span's tokens found in the text in runs of `ngram` consecutive tokens."""
    t = tokens(span)
    if not t:
        return 0.0
    n = min(ngram, len(t))
    grams = _ngrams(text, n)
    hit = [False] * len(t)
    for i in range(len(t) - n + 1):
        if tuple(t[i:i + n]) in grams:
            hit[i:i + n] = [True] * n
    return sum(hit) / len(t)


def load_labels(path=LABELS) -> dict:
    """{(question_id, chunk_hash): label}"""
    if not path.exists():
        return {}
    labels = {}
    for item in json.loads(path.read_text(encoding="utf-8")):
        if not isinstance(item.get("relevant"), bool):
            raise ValueError(f"{path.name}: 'relevant' must be true or false in {item}")
        if item["relevant"] and not item.get("groups"):
            raise ValueError(f"{path.name}: a relevant label needs 'groups' (evidence group indices) in {item}")
        labels[(item["question_id"], item["chunk_hash"])] = item
    return labels


@dataclass
class Judgement:
    relevant: bool
    covers: set = field(default_factory=set)        # evidence groups supported
    coverage: list = field(default_factory=list)    # one value per span
    source: str = "match"                           # "match" or "label"


class RelevanceJudge:
    def __init__(self, threshold: float = THRESHOLD, ngram: int = NGRAM, labels: dict | None = None):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold, self.ngram = threshold, ngram
        self.labels = load_labels() if labels is None else labels

    def judge(self, record: dict, text: str) -> Judgement:
        spans = record["relevant_spans"]
        values = [round(coverage(s, text, self.ngram), 3) for s in spans]
        label = self.labels.get((record["question_id"], chunk_hash(text)))
        if label is not None:
            return Judgement(label["relevant"], set(label.get("groups", [])) if label["relevant"] else set(),
                             values, "label")
        groups = record.get("evidence_groups") or [[i] for i in range(len(spans))]
        supported = {i for i, v in enumerate(values) if v >= self.threshold}
        covers = {g for g, members in enumerate(groups) if supported & set(members)}
        return Judgement(bool(supported), covers, values)

    def settings(self) -> dict:
        return {"method": "span token coverage by shared n-grams", "threshold": self.threshold,
                "ngram": self.ngram, "manual_labels": len(self.labels)}
