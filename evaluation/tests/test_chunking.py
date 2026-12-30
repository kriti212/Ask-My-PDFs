"""Tests for evaluation/chunking.py (needs the BGE tokenizer, downloaded with the app's models)."""
import pytest

import config
from evaluation.chunking import chunk_settings, chunk_stats, production_chunks, strict_chunks
from extract import Element
from ingest import count_tokens

SENTENCE = "Candidates must upload a recent photograph and signature during the online application. "
ELEMENTS = [
    Element("heading", 1, "6. Pre-Examination Related Information", level=1),
    Element("heading", 1, "6.4 Application Process and Detailed Requirements for Candidates", level=2),
    *[Element("text", 1 + i // 4, f"Paragraph {i}. " + SENTENCE * 3) for i in range(24)],
    Element("text", 7, "One very long paragraph. " + SENTENCE * 40),
    Element("table", 8, "Table 5: Application fee per test paper.",
            rows=[f"Category: Group {i} | Regular period: ₹ {1000 + i} | Extended period: ₹ {1500 + i}"
                  for i in range(60)]),
]


@pytest.mark.parametrize("limit,overlap", [(120, 20), (250, 50), (350, 50), (500, 100)])
def test_strict_chunks_respect_the_token_limit(limit, overlap):
    chunks = strict_chunks(ELEMENTS, limit, overlap)
    assert chunks
    for c in chunks:
        assert count_tokens(c["search_text"]) <= limit
        assert count_tokens(c["context"]) <= limit


def test_production_chunker_can_exceed_the_limit_because_of_the_header():
    # The reason the strict chunker exists: the section header is not counted.
    over = [c for c in production_chunks(ELEMENTS, 120, 20) if count_tokens(c["search_text"]) > 120]
    assert over


def test_overlap_repeats_whole_trailing_paragraphs():
    chunks = [c for c in strict_chunks(ELEMENTS, 250, 50) if c["kind"] == "text"]
    stats = chunk_stats(chunks, 250)["overlap"]
    assert stats["boundaries_with_overlap"] > 0
    assert stats["mean_overlap_tokens_when_present"] <= 50


def test_no_overlap_when_overlap_is_zero():
    chunks = strict_chunks(ELEMENTS, 250, 0)
    assert chunk_stats(chunks, 250)["overlap"]["boundaries_with_overlap"] == 0


def test_larger_limit_gives_fewer_chunks():
    assert len(strict_chunks(ELEMENTS, 500, 50)) < len(strict_chunks(ELEMENTS, 250, 50))


def test_table_rows_share_their_group_context():
    rows = [c for c in strict_chunks(ELEMENTS, 250, 50) if c["kind"] == "table row"]
    assert len(rows) == 60
    assert len({c["context"] for c in rows}) > 1          # split into several groups
    assert all(c["search_text"].split("\n")[-1] in c["context"] for c in rows)


def test_chunk_settings_restores_config_even_after_an_error():
    saved = (config.CHUNK_TOKENS, config.OVERLAP_TOKENS)
    with pytest.raises(RuntimeError):
        with chunk_settings(999, 99):
            assert (config.CHUNK_TOKENS, config.OVERLAP_TOKENS) == (999, 99)
            raise RuntimeError
    assert (config.CHUNK_TOKENS, config.OVERLAP_TOKENS) == saved
