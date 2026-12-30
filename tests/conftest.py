import sys

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "llm: needs Ollama with the generator model (slow)")
    for stream in (sys.stdout, sys.stderr):   # answers contain ₹; the Windows console default can't print it
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


@pytest.fixture(autouse=True)
def temporary_library(tmp_path, monkeypatch):
    """No test may use or change the user's own PDFs in library/."""
    import library
    monkeypatch.setattr(library, "DIR", tmp_path / "library")
