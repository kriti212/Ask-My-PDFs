"""Tests of the Chat and Documents pages, the PDF library, background answers and cited pages.

Uses a temporary library and index; the project's own are not touched."""
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import config
import ingest
import jobs
import library

VIEWS = config.ROOT / "views"


def make_pdf(word, password=None):
    import pymupdf
    doc = pymupdf.open()
    for n in (1, 2):
        doc.new_page().insert_textbox((72, 72, 520, 700), f"{word} Fellowship guide, part {n}. The {word} stipend "
                                      f"in year {n} is {4320 + n} rupees per month for each fellow.")
    if password:
        return doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
    return doc.tobytes()


def wait(job):
    end = time.time() + 120
    while job.state not in (jobs.READY, jobs.FAILED):
        assert time.time() < end, "timed out"
        time.sleep(0.05)


@pytest.fixture(autouse=True)
def temporary(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(library, "DIR", tmp_path / "library")
    brochure = tmp_path / "brochure.pdf"
    brochure.write_bytes(make_pdf(f"Brochure{tmp_path.name}"))
    monkeypatch.setattr(config, "DEFAULT_PDF", brochure)


def page():
    app = AppTest.from_file(str(VIEWS / "documents.py"), default_timeout=120).run()
    assert not app.exception
    return app


def test_brochure_is_listed_and_cannot_be_removed():
    [brochure] = library.documents()
    assert brochure.built_in and brochure.selected and brochure.pages == 2
    with pytest.raises(ValueError):
        library.remove(brochure)


def test_upload_is_kept_and_duplicates_are_recognised():
    pdf = make_pdf("Keep")
    added, new = library.add("guide.pdf", pdf)
    assert new and added.pages == 2 and added.path.read_bytes() == pdf
    assert library.add("other name.pdf", pdf) == (added, False)
    second, _ = library.add("guide.pdf", make_pdf("Different"))
    assert second.name == "guide (2).pdf"
    assert [d.name for d in library.documents()] == ["brochure.pdf", "guide.pdf", "guide (2).pdf"]


@pytest.mark.parametrize("content, message", [(b"not a pdf", "damaged"), (b"", "damaged"),
                                              (make_pdf("Locked", "secret"), "password")])
def test_unusable_files_are_refused(content, message):
    with pytest.raises(ValueError, match=message):
        library.add("bad.pdf", content)
    assert len(library.documents()) == 1 and not list(library.DIR.glob("*.partial"))


def test_remove_deletes_the_copy_and_the_index_only_when_finished(monkeypatch):
    import threading
    go, extract = threading.Event(), ingest.extract
    monkeypatch.setattr(ingest, "extract", lambda *a, **k: (go.wait(), extract(*a, **k))[1])
    pdf = make_pdf("Remove")
    document, _ = library.add("gone.pdf", pdf)
    job = document.job
    with pytest.raises(ValueError, match="Wait"):
        library.remove(document)
    go.set()
    wait(job)
    folder = ingest.index_path(pdf)
    assert ingest.is_indexed(folder)
    library.remove(document)
    assert not folder.exists() and not document.path.exists()
    assert "gone.pdf" not in [d.name for d in library.documents()]
    again, new = library.add("gone.pdf", pdf)      # adding it later processes it again
    wait(again.job)
    assert new and ingest.is_indexed(folder)


def test_page_lists_selects_and_asks_before_removing():
    document, _ = library.add("guide.pdf", make_pdf("Page"))
    for d in library.documents():
        wait(d.job)
    app = page()
    assert {"brochure.pdf", "guide.pdf"} <= {t.value for t in app.text}
    app.toggle(key=f"select-{document.id}").set_value(False).run()
    assert [d.selected for d in library.documents()] == [True, False]
    assert not page().toggle(key=f"select-{document.id}").value     # remembered after a refresh
    app.button(key=f"remove-{document.id}").click().run()
    # AppTest reruns the whole page on a click, which closes the dialog, so confirming can't be tested here.
    assert not app.exception and app.button(key="confirm-remove")
    assert len(library.documents()) == 2                              # nothing is removed before confirming


def test_page_shows_failed_pdf():
    import pymupdf
    doc = pymupdf.open()
    doc.new_page()
    document, _ = library.add("scan.pdf", doc.tobytes())
    wait(document.job)
    app = page()
    assert any("No readable text" in e.value for e in app.error)
    assert app.button(key=f"retry-{document.id}")


def test_chat_page_asks_for_a_pdf_when_none_is_chosen():
    library.select(library.documents()[0].id, False)
    app = AppTest.from_file(str(VIEWS / "chat.py"), default_timeout=120).run()
    assert not app.exception and "Documents page" in app.info[0].value


# ---------- answers in the background ----------

class FakeRetriever:
    def search(self, question):
        return [{"page": 1, "context": "x"}], {}


def finish(answer):
    end = time.time() + 20
    while not answer.done:
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def test_answer_continues_when_the_page_stops_showing_it(monkeypatch):
    import generator
    from answers import Answer
    monkeypatch.setattr(generator, "answer", lambda q, c: (time.sleep(0.02) or f"{n} " for n in range(30)))
    answer = Answer("q", FakeRetriever())
    view = answer.stream()
    next(view)
    view.close()                                         # the user leaves the page
    finish(answer)
    whole = "".join(f"{n} " for n in range(30))
    assert answer.text == whole and "".join(answer.stream()) == whole and answer.sources


def test_cancelled_answer_stops_and_the_next_one_runs(monkeypatch):
    import generator
    from answers import Answer
    monkeypatch.setattr(generator, "answer", lambda q, c: (time.sleep(0.02) or q for _ in range(200 if q == "a" else 2)))
    first, second = Answer("a", FakeRetriever()), Answer("b", FakeRetriever())
    first.wait_for_text()
    first.cancel()
    finish(first)
    finish(second)
    assert len(first.text) < 100 and second.text == "bb"


def test_ollama_problem_is_shown_as_an_error(monkeypatch):
    import generator
    from answers import Answer

    def fail(question, chunks):
        raise generator.OllamaProblem("Can't reach Ollama.")
        yield
    monkeypatch.setattr(generator, "answer", fail)
    answer = Answer("q", FakeRetriever())
    finish(answer)
    assert answer.error == "Can't reach Ollama."


# ---------- the cited page beside the answer ----------

def source(document, *pages):
    return {"document": document, "page": pages[0], "pages": list(pages), "section": "S", "context": "[S]\ntext"}


@pytest.mark.parametrize("text, expected", [
    ("The fee is 1000 (page 18).", [("a.pdf", 18)]),
    ("Two (page 26, page 8). More (page 26).", [("a.pdf", 26), ("a.pdf", 8)]),
    ("Range (pages 26-27).", [("a.pdf", 26), ("a.pdf", 27)]),
    ("In (a.pdf, page 8) and (guide (2).pdf, page 8).", [("a.pdf", 8), ("guide (2).pdf", 8)]),
    ("Only (guide (2).pdf, page 8).", [("guide (2).pdf", 8)]),
    ("Invented (page 99).", []),
    ("I couldn't find that in the brochure.", []),
])
def test_cited_pages(text, expected):
    import page_images
    sources = [source("a.pdf", 18), source("a.pdf", 26, 27), source("a.pdf", 8)]
    if "guide" in text:
        sources.append(source("guide (2).pdf", 8))
    assert page_images.cited_pages(text, sources) == expected


def test_page_is_drawn_and_a_bad_page_is_reported():
    import page_images
    assert page_images.render(config.DEFAULT_PDF, 2).startswith(b"\x89PNG")
    with pytest.raises(ValueError):
        page_images.render(config.DEFAULT_PDF, 99)


def test_chat_shows_the_cited_page_and_can_go_back_to_an_older_one(monkeypatch):
    import generator
    import retriever
    [brochure] = library.documents()
    wait(brochure.job)

    class Fake:
        def __init__(self, *args): pass
        def search(self, question):
            return [source("brochure.pdf", 1), source("brochure.pdf", 2)], {}
    monkeypatch.setattr(retriever, "Retriever", Fake)
    monkeypatch.setattr(retriever, "reranker", lambda: None)
    monkeypatch.setattr(generator, "warm_up", lambda: None)
    monkeypatch.setattr(generator, "answer", lambda q, c: (part for part in [q, " (page 2)" if q == "two" else " none"]))
    app = AppTest.from_file(str(VIEWS / "chat.py"), default_timeout=120).run()
    app.chat_input[0].set_value("two").run()
    assert not app.exception and not app.error
    assert not any("doesn't cite" in c.value for c in app.caption)
    app.chat_input[0].set_value("other").run()
    assert not app.exception and any("doesn't cite" in c.value for c in app.caption)
    app.button(key="view-1").click().run()
    assert not app.exception and not any("doesn't cite" in c.value for c in app.caption)
    brochure.path.unlink()                              # a removed PDF gives a message, not a crash
    monkeypatch.setattr(library, "documents", lambda: [brochure])
    monkeypatch.setattr(library.Document, "job", property(lambda self: type("J", (), {
        "state": jobs.READY, "chunks": None, "folder": Path("x"), "message": ""})()))
    app.run()
    assert not app.exception and any("has been removed" in i.value for i in app.info)


def test_example_question_is_asked_and_citations_are_marked(monkeypatch):
    import generator
    import retriever
    [brochure] = library.documents()
    wait(brochure.job)

    class Fake:
        def __init__(self, *args): pass
        def search(self, question):
            return [source("brochure.pdf", 1), source("brochure.pdf", 2)], {}
    monkeypatch.setattr(retriever, "Retriever", Fake)
    monkeypatch.setattr(retriever, "reranker", lambda: None)
    monkeypatch.setattr(generator, "warm_up", lambda: None)
    monkeypatch.setattr(generator, "answer", lambda q, c: (part for part in ["It is 5 (page 1", ", page 2)."]))
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception
    example = app.button(key="example-0")
    example.click().run()
    assert not app.exception and not app.error
    assert [m.name for m in app.chat_message] == ["user", "assistant"]
    assert app.chat_message[0].markdown[0].value == example.label
    assert app.chat_message[1].markdown[0].value == "It is 5 :yellow-background[(page 1, page 2)]."
    assert app.button(key="view-1").label == "See pages 1, 2"
    assert not next(b for b in app.button if b.label == "Clear chat").disabled     # right after the first answer
    app.run()
    assert len(app.chat_message) == 2                   # the example is asked only once
    next(b for b in app.button if b.label == "Clear chat").click().run()
    assert not app.chat_message and app.button(key="example-0")
