"""Integration tests for the chat application with the approved configuration.

python -m pytest tests -v            all tests (LLM tests are skipped if Ollama isn't running)
python -m pytest tests -m "not llm"  without the LLM

The GATE brochure index is reused from index/ (built on first use). A small second PDF is
generated in a temporary folder for the multi-document tests."""
import ast
import re
import statistics
import time
from pathlib import Path

import pytest

import config
import ingest
from retriever import Retriever

ROOT = config.ROOT
GATE = config.DEFAULT_PDF.name
OTHER = "zorbex_fellowship.pdf"
OTHER_TEXT = [
    "Zorbex Fellowship Guide 2027\n\nThe Zorbex Fellowship supports research students in marine "
    "robotics. Each fellow receives a monthly stipend of 4,321 rupees for up to three years. "
    "Applications open on 2 February 2027 and close on 14 March 2027.",
    "Selection\n\nCandidates are selected by an interview panel at the Zorbex Institute in Kochi. "
    "Results are announced on 30 April 2027. Questions can be sent to fellowship@zorbex.example.",
]


# ---------- fixtures ----------

@pytest.fixture(scope="session")
def gate_folder():
    return ingest.build_index(config.DEFAULT_PDF.read_bytes())


@pytest.fixture(scope="session")
def other_pdf(tmp_path_factory):
    import fitz
    path = tmp_path_factory.mktemp("pdf") / OTHER
    doc = fitz.open()
    for text in OTHER_TEXT:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 520, 760), text, fontsize=11)
    doc.save(path)
    return path.read_bytes()


@pytest.fixture(scope="session")
def other_folder(other_pdf, tmp_path_factory):
    original = config.INDEX_DIR
    config.INDEX_DIR = tmp_path_factory.mktemp("index")
    try:
        return ingest.build_index(other_pdf)
    finally:
        config.INDEX_DIR = original


@pytest.fixture(scope="session")
def gate(gate_folder):
    return Retriever(gate_folder, [GATE])


@pytest.fixture(scope="session")
def both(gate_folder, other_folder):
    return Retriever([gate_folder, other_folder], [GATE, OTHER])


@pytest.fixture(scope="session")
def records():
    from evaluation import dataset
    return dataset.load()


@pytest.fixture(scope="session")
def single_pdf_run(gate, records):
    """Every answerable question once through the application's retriever (uncached)."""
    gate.cache.clear()
    runs = {}
    for r in records:
        if r["answerable"]:
            chunks, timing = gate.search(r["question"])
            runs[r["question_id"]] = (r, chunks, timing)
    return runs


# ---------- configuration ----------

def test_config_is_valid():
    assert config.validate() == []


def test_config_matches_approved_evaluation_config():
    assert config.approved_differences() == []


@pytest.mark.parametrize("name, value, message", [
    ("CHUNK_TOKENS", 480, "512-token limit"),
    ("OVERLAP_TOKENS", 400, "OVERLAP_TOKENS"),
    ("TOP_K", 30, "TOP_K <= RERANK_K"),
    ("SEARCH_K", 0, "positive"),
    ("NUM_CTX", 1000, "NUM_CTX"),
    ("TEMPERATURE", 5, "TEMPERATURE"),
    ("EMBED_MODEL", "", "EMBED_MODEL"),
])
def test_validation_catches_bad_values(monkeypatch, name, value, message):
    monkeypatch.setattr(config, name, value)
    assert any(message in e for e in config.validate())


def test_drift_from_approved_config_is_reported(monkeypatch):
    monkeypatch.setattr(config, "RERANK_K", 10)
    assert any(d.startswith("RERANK_K") for d in config.approved_differences())


def test_ragas_is_not_part_of_the_chat_workflow():
    for name in ("app.py", "retriever.py", "generator.py", "ingest.py", "jobs.py", "extract.py", "config.py",
                 "library.py", "answers.py", "page_images.py", "views/chat.py", "views/documents.py"):
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert not imported & {"ragas", "evaluation", "openai"}, name


# ---------- index persistence ----------

def test_index_is_reused_not_rebuilt(gate_folder, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the PDF was extracted again")
    monkeypatch.setattr(ingest, "extract", fail)
    start = time.perf_counter()
    assert ingest.build_index(config.DEFAULT_PDF.read_bytes()) == gate_folder
    assert time.perf_counter() - start < 1.0
    assert (gate_folder / "chunks.json").exists() and (gate_folder / "vectors.faiss").exists()


@pytest.mark.parametrize("name, value", [("CHUNK_TOKENS", 250), ("OVERLAP_TOKENS", 100),
                                         ("EMBED_MODEL", "other/model"), ("INDEX_VERSION", 99)])
def test_index_is_rebuilt_when_relevant_settings_change(monkeypatch, name, value):
    pdf = config.DEFAULT_PDF.read_bytes()
    before = ingest.index_path(pdf)
    monkeypatch.setattr(config, name, value)
    assert ingest.index_path(pdf) != before


def test_index_does_not_depend_on_query_settings(monkeypatch):
    pdf = config.DEFAULT_PDF.read_bytes()
    before = ingest.index_path(pdf)
    for name, value in (("TOP_K", 5), ("RERANK_K", 20), ("SEARCH_K", 30), ("RRF_CONSTANT", 10)):
        monkeypatch.setattr(config, name, value)
    assert ingest.index_path(pdf) == before


def test_new_document_is_indexed_once(other_pdf, other_folder, monkeypatch):
    assert (other_folder / "chunks.json").exists()
    monkeypatch.setattr(config, "INDEX_DIR", other_folder.parent)
    monkeypatch.setattr(ingest, "extract", lambda *a, **k: pytest.fail("indexed again"))
    assert ingest.build_index(other_pdf) == other_folder


# ---------- single PDF: retrieval, citations, latency ----------

def test_single_pdf_finds_every_fact_in_the_top_3(single_pdf_run):
    """The evaluated result (Recall@3 = 1.000 on 64 questions) holds in the application."""
    from evaluation.relevance import RelevanceJudge
    judge = RelevanceJudge()
    missed = []
    for qid, (record, chunks, _) in single_pdf_run.items():
        assert len(chunks) == config.TOP_K
        covered = set()
        for c in chunks:
            covered |= judge.judge(record, c["context"]).covers
        groups = len(record.get("evidence_groups") or record["relevant_spans"])
        if len(covered) < groups:
            missed.append(qid)
    assert len(single_pdf_run) == 64
    assert missed == []


def test_source_pages_are_correct(single_pdf_run):
    """Every answer's sources include a page the verified answer is on, and carry citation fields."""
    wrong = []
    for qid, (record, chunks, _) in single_pdf_run.items():
        for c in chunks:
            assert c["document"] == GATE and isinstance(c["page"], int) and 1 <= c["page"] <= 143
            assert c["section"] is not None and c["context"]
            assert c["pages"][0] == c["page"] and c["pages"] == sorted(c["pages"])
        if not set().union(*(c["pages"] for c in chunks)) & set(record["relevant_pages"]):
            wrong.append(qid)
    assert wrong == []


def test_page_breaks_are_marked(gate):
    """A chunk over a page break lists both pages and marks where the second begins (Q052: 26-27)."""
    from generator import build_messages, excerpt_text, page_label
    multi = [c for c in gate.chunks if len(c["pages"]) > 1]
    assert multi
    for c in multi:
        text = excerpt_text(c)
        for offset, page in c["page_starts"][1:]:
            assert f"[page {page}] " in text
    msq = next(c for c in multi if "MORE than ONE" in c["context"])
    assert page_label(msq) == "pages 26-27"
    marked = excerpt_text(msq)
    assert marked.index("[page 27]") < marked.index("Multiple Select Question (MSQ) carries")
    _, user = build_messages("q", [msq])
    assert user["content"].startswith("### Excerpt from pages 26-27\n")
    single = next(c for c in gate.chunks if len(c["pages"]) == 1)
    assert excerpt_text(single) == single["context"] and page_label(single) == f"page {single['page']}"


def all_pages(chunks):
    return set().union(*(c.get("pages") or [c["page"]] for c in chunks))


def test_retrieval_latency(single_pdf_run):
    totals = [t["search"] + t["rerank"] for _, _, t in single_pdf_run.values()]
    median, worst = statistics.median(totals), max(totals)
    print(f"\nretrieval latency over {len(totals)} questions: median {median:.2f} s, max {worst:.2f} s")
    assert median < 3.0 and worst < 10.0


def test_repeated_question_uses_the_cache(gate, single_pdf_run):
    record, first, _ = single_pdf_run["Q001"]
    start = time.perf_counter()
    again, timing = gate.search("  " + record["question"] + " ")   # extra spaces: same question
    assert timing["cached"] is True
    assert time.perf_counter() - start < 0.05
    assert [c["context"] for c in again] == [c["context"] for c in first]
    again[0]["page"] = -1                                           # callers can't corrupt the cache
    assert gate.search(record["question"])[0][0]["page"] == first[0]["page"]


def test_names_do_not_change_the_ranking(gate_folder, records):
    plain = Retriever(gate_folder)
    named = Retriever(gate_folder, [GATE])
    for r in records[:5]:
        a, _ = plain.search(r["question"])
        b, _ = named.search(r["question"])
        assert [c["context"] for c in a] == [c["context"] for c in b]
        assert "document" not in a[0] and b[0]["document"] == GATE


# ---------- multiple PDFs ----------

def test_multiple_pdfs_are_searched_together(both, gate_folder, other_folder):
    assert len(both.chunks) == len(Retriever(gate_folder).chunks) + len(Retriever(other_folder).chunks)
    chunks, _ = both.search("What is the monthly stipend of the Zorbex Fellowship?")
    assert chunks[0]["document"] == OTHER and chunks[0]["page"] == 1
    assert "4,321" in chunks[0]["context"]
    chunks, _ = both.search("What is the application fee for a female candidate for one paper "
                            "in the regular period?")
    assert chunks[0]["document"] == GATE and chunks[0]["page"] in (2, 18)


def test_prompt_names_files_only_with_several_documents():
    from generator import SYSTEM, build_messages
    one = [{"page": 3, "context": "a", "document": GATE}, {"page": 4, "context": "b", "document": GATE}]
    system, user = build_messages("q", one)
    assert system["content"] == SYSTEM
    assert user["content"].startswith("### Excerpt from page 3\na")
    two = [{"page": 3, "context": "a", "document": GATE}, {"page": 1, "context": "b", "document": OTHER}]
    system, user = build_messages("q", two)
    assert f"### Excerpt from {OTHER}, page 1" in user["content"] and "several files" in system["content"]


def test_bad_retriever_input_is_rejected(gate_folder):
    with pytest.raises(ValueError):
        Retriever([])
    with pytest.raises(ValueError):
        Retriever([gate_folder], [GATE, OTHER])


# ---------- with the LLM (skipped when Ollama is not running) ----------

@pytest.fixture(scope="session")
def llm():
    from generator import OllamaProblem, warm_up
    try:
        warm_up()
    except OllamaProblem as problem:
        pytest.skip(str(problem))


def ask(retriever, question):
    from generator import answer
    chunks, _ = retriever.search(question)
    return "".join(answer(question, chunks)).strip(), chunks


def cited_pages(text):
    return {int(p) for p in re.findall(r"page\s+(\d+)", text, flags=re.I)}


KNOWN_NON_REFUSALS = {"Q047", "Q070"}   # found in the RAGAS run; the prompt fix is not approved yet


@pytest.mark.llm
@pytest.mark.parametrize("qid", ["Q047", "Q048", "Q049", "Q050", "Q069", "Q070"])
def test_unanswerable_question_is_refused(llm, gate, records, qid):
    record = next(r for r in records if r["question_id"] == qid)
    text, chunks = ask(gate, record["question"])
    print(f"\n{qid}: {text}")
    # whatever it says, it must not cite a page it was not given
    assert cited_pages(text) <= all_pages(chunks)
    if qid in KNOWN_NON_REFUSALS and "couldn't find" not in text.replace("\u2019", "'"):
        pytest.xfail("known limitation: answers with a related fact instead of refusing")
    assert "couldn't find that in the brochure" in text.replace("\u2019", "'").lower()


@pytest.mark.llm
@pytest.mark.parametrize("qid, expected", [("Q001", "1000"), ("Q007", "2/3"), ("Q016", "XL5"),
                                           ("Q063", "3000"), ("Q065", "20 minutes"), ("Q052", "MORE")])
def test_answers_cite_the_pages_they_were_given(llm, gate, records, qid, expected):
    record = next(r for r in records if r["question_id"] == qid)
    text, chunks = ask(gate, record["question"])
    print(f"\n{qid}: {text}")
    assert expected.lower() in text.replace(",", "").replace("₹ ", "₹").lower()
    pages = cited_pages(text)
    assert pages, "no page reference in the answer"
    assert pages <= all_pages(chunks)
    if qid == "Q052":                       # the MSQ definition is on page 27, after a page break
        assert 27 in pages


@pytest.mark.llm
def test_answer_from_the_second_pdf(llm, both):
    text, chunks = ask(both, "What is the monthly stipend of the Zorbex Fellowship?")
    print(f"\n{text}")
    assert "4,321" in text or "4321" in text
    assert chunks[0]["document"] == OTHER


@pytest.mark.llm
def test_streamlit_app_answers_a_question(llm):
    """The real app.py, run headless: loads the default PDF, answers, and shows sources."""
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600).run()
    assert not app.exception and not app.error
    app.chat_input[0].set_value("How much is deducted for a wrong answer to a 2-mark MCQ?").run()
    assert not app.exception and not app.error
    replies = [m for m in app.chat_message if m.name == "assistant"]
    assert replies and "2/3" in replies[-1].markdown[0].value
    assert any("Text used" in e.label for e in app.expander)
    app.chat_input[0].set_value("How much is deducted for a wrong answer to a 2-mark MCQ?").run()
    assert len([m for m in app.chat_message if m.name == "assistant"]) == 2
