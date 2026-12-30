"""Tests of background indexing (jobs.py) and of questions asked before embedding is finished.

PDFs are indexed in a temporary folder; the project's index/ is only read."""
import time

import pytest

import numpy as np

import config
import ingest
import jobs
from retriever import Retriever, load_index

REAL_INDEX = config.INDEX_DIR
GATE = config.DEFAULT_PDF.read_bytes()


def wait(condition, seconds=600):
    end = time.time() + seconds
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.05)


def small_pdf(word, pages=3):
    import pymupdf
    doc = pymupdf.open()
    for n in range(pages):
        doc.new_page().insert_textbox((72, 72, 520, 700), f"{word} Fellowship guide, part {n + 1}. The {word} "
                                      f"stipend in year {n + 1} is {4321 + n} rupees per month for each fellow.")
    return doc.tobytes()


@pytest.fixture(autouse=True)
def temporary_index(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)


def test_gate_index_equals_the_current_one_and_questions_work_early():
    current = REAL_INDEX / ingest.index_path(GATE).name
    if not (current / "chunks.json").exists():
        pytest.skip("the current app has not indexed the brochure")
    start = time.perf_counter()
    job = jobs.submit(GATE)
    wait(lambda: job.searchable or job.state == jobs.FAILED)
    assert job.state == jobs.EMBEDDING, job.error
    early = time.perf_counter() - start
    chunks = job.chunks

    quick = Retriever([], [], [(chunks, "gate.pdf")])
    assert "2/3" in " ".join(c["context"] for c in quick.search(
        "How much is deducted for a wrong answer to a 2-mark MCQ?")[0])
    assert quick.search("zzzz qqqq")[0] == []            # no keyword matches: no crash

    wait(lambda: job.state != jobs.EMBEDDING)
    assert job.state == jobs.READY, job.error
    print(f"\nquestions possible after {early:.0f} s, full search after {time.perf_counter() - start:.0f} s")
    new_chunks, new = load_index(job.folder)
    old_chunks, old = load_index(current)
    assert new_chunks == old_chunks
    a, b = new.reconstruct_n(0, new.ntotal), old.reconstruct_n(0, old.ntotal)
    assert np.allclose(a, b, atol=1e-4)

    from evaluation import dataset
    from evaluation.relevance import RelevanceJudge
    judge, missed = RelevanceJudge(), []
    for r in dataset.load():
        if r["answerable"]:
            covered = set().union(*(judge.judge(r, c["context"]).covers for c in quick.search(r["question"])[0]))
            if len(covered) < len(r["evidence_groups"]):
                missed.append(r["question_id"])
    print("keyword search misses a fact in the top 3 for:", missed or "none")
    assert len(missed) <= 2


def test_ready_and_pending_pdfs_are_searched_together():
    a = ingest.build_index(small_pdf("Zorbex"))
    pending = ingest.read_chunks(small_pdf("Quimble"))
    both = Retriever([a], ["a.pdf"], [(pending, "b.pdf")])
    assert both.search("What is the Zorbex stipend?")[0][0]["document"] == "a.pdf"
    assert both.search("What is the Quimble stipend?")[0][0]["document"] == "b.pdf"


def test_submitting_again_does_not_restart(monkeypatch):
    calls, real = [], ingest.extract
    monkeypatch.setattr(ingest, "extract", lambda *a, **k: (calls.append(1), time.sleep(1), real(*a, **k))[2])
    pdf = small_pdf("Repeat")
    job = jobs.submit(pdf)
    assert all(jobs.submit(pdf) is job for _ in range(5))
    wait(lambda: job.state == jobs.READY)
    assert jobs.submit(pdf).state == jobs.READY and len(calls) == 1


def test_failed_pdf_is_reported_and_can_be_retried():
    import pymupdf
    doc = pymupdf.open()
    doc.new_page()
    pdf = doc.tobytes()
    job = jobs.submit(pdf)
    wait(lambda: job.state == jobs.FAILED)
    assert "No readable text" in job.error
    jobs.forget(job)
    assert jobs.submit(pdf) is not job


@pytest.mark.llm
def test_app_clear_chat_during_reading_and_question_before_embedding(tmp_path, monkeypatch):
    import threading
    from generator import OllamaProblem, warm_up
    from streamlit.testing.v1 import AppTest
    try:
        warm_up()
    except OllamaProblem as problem:
        pytest.skip(str(problem))
    pdf = tmp_path / "fellowship.pdf"
    pdf.write_bytes(small_pdf("Marlow"))
    monkeypatch.setattr(config, "DEFAULT_PDF", pdf)
    calls, may_read, may_embed = [], threading.Event(), threading.Event()
    extract, embed = ingest.extract, ingest.embed_chunks
    monkeypatch.setattr(ingest, "extract", lambda *a, **k: (calls.append(1), may_read.wait(), extract(*a, **k))[2])
    monkeypatch.setattr(ingest, "embed_chunks", lambda *a, **k: (may_embed.wait(), embed(*a, **k))[1])

    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=300).run()
    assert not app.exception and app.chat_input[0].disabled
    clear = lambda: next(b for b in app.button if b.label == "Clear chat").click().run()
    clear(); clear()
    assert len(calls) == 1                                # Clear chat did not start again
    job = jobs.submit(pdf.read_bytes())
    may_read.set()
    wait(lambda: job.state == jobs.EMBEDDING)

    app.run()
    assert not app.exception and not app.chat_input[0].disabled
    app.chat_input[0].set_value("What is the Marlow stipend in year 1?").run()
    assert not app.exception and not app.error
    assert "4321" in app.chat_message[-1].markdown[0].value.replace(",", "")
    clear()
    assert len(app.chat_message) == 0 and len(calls) == 1

    app.chat_input[0].set_value("What is the Marlow stipend in year 2?").run()
    may_embed.set()
    wait(lambda: job.state == jobs.READY)
    app.run()
    assert not app.exception and len(app.chat_message) == 2    # chat kept when full search arrives
    assert not app.info
