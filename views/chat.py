"""Chat page: questions on the left, the cited page of the PDF on the right."""
import re
from pathlib import Path

import streamlit as st

import config
import jobs
import library
import page_images
from answers import Answer
from generator import OllamaProblem, excerpt_text, page_label, warm_up
from retriever import Retriever, reranker

BOX_HEIGHT = 600    # both halves scroll on their own; app.py fits them to the window
EXAMPLES = [        # shown on the empty page while the built-in brochure is searched
    "What is the application fee for a female candidate for one paper in the regular period?",
    "How much is deducted for a wrong answer to a 2-mark MCQ?",
    "How much compensatory time per hour do PwD candidates get?",
]

st.set_page_config(layout="wide")


@st.cache_resource(show_spinner=False, max_entries=2)
def load_retriever(folders: tuple, names: tuple, pending_folders: tuple, _pending: list):
    reranker()   # load now, so the first question isn't slower than the rest
    return Retriever(list(folders), list(names), _pending)


@st.cache_resource(show_spinner=False)
def load_llm():
    warm_up()
    return True


@st.cache_data(show_spinner=False, max_entries=50)
def page_picture(path: str, page: int) -> bytes:
    return page_images.render(path, page)


def mark_citations(text: str) -> str:
    """Page references in the answer get a highlighter background."""
    return re.sub(r"\([^()\[\]]*\bpages?\s+\d[^()\[\]]*\)", lambda m: f":yellow-background[{m[0]}]", text, flags=re.I)


def source_label(answer) -> str:
    numbers = list(dict.fromkeys(page for _, page in page_images.cited_pages(answer.text, answer.sources)))
    if not numbers:
        return "See the pages searched"
    return ("See page " if len(numbers) == 1 else "See pages ") + ", ".join(map(str, numbers))


@st.fragment
def show_pages(turn):
    """The pages an answer cites. A fragment: choosing another page doesn't redraw the chat."""
    answer, paths = turn["answer"], turn["paths"]
    st.text(answer.question)
    if not answer.sources:
        st.info("No matching text was found in the PDFs.")
        return
    pages = page_images.cited_pages(answer.text, answer.sources)
    if not pages:
        st.caption("The answer doesn't cite a page. These are the pages that were searched for it.")
        pages = page_images.given_pages(answer.sources)
    several = len({document for document, _ in pages}) > 1
    document, page = pages[0]
    if len(pages) > 1:
        document, page = st.segmented_control(
            "Page", pages, default=[pages[0]], label_visibility="collapsed", key=f"page-{turn['id']}",
            format_func=lambda p: f"{p[0]} · page {p[1]}" if several else f"Page {p[1]}") or pages[0]
    path = paths.get(document)
    if not path or not Path(path).exists():
        st.info(f"{document} has been removed, so its page can't be shown.")
    else:
        try:
            with st.spinner("Loading the page"):
                picture = page_picture(path, page)
            st.image(picture, caption=f"{document}, page {page}", width="stretch")
        except Exception as error:
            st.error(f"Couldn't show the page: {error}")
    with st.expander("Text used for the answer"):
        for s in answer.sources:
            st.markdown(f"**{s['document']} · {page_label(s)}** · {s['section']}")
            st.text(excerpt_text(s).split("\n", 1)[-1])


def clear_chat():
    for turn in st.session_state.pop("turns", []):
        turn["answer"].cancel()


documents = [d for d in library.documents() if d.selected]

heading, clear = st.columns([5, 1], vertical_alignment="center")
with heading:
    st.title("Ask My PDFs", anchor=False)
clear.button("Clear chat", icon=":material/delete_sweep:", on_click=clear_chat, width="stretch")

drift = config.approved_differences()
if drift:
    st.warning("Settings differ from the evaluated configuration: " + "; ".join(drift))

if not documents:
    st.info("No PDF is chosen for searching. Add or choose one on the Documents page.")
    st.stop()

items = [(d.name, d.job) for d in documents]
shown = [job.state for _, job in items]   # what this run of the page is based on
full_run = [True]           # a redraw now could drop a question that was just submitted


@st.fragment(run_every=2 if any(s in (jobs.READING, jobs.EMBEDDING) for s in shown) else None)
def show_progress():
    """Updates by itself every 2 seconds; redraws the page only when a PDF reaches the next step."""
    for name, job in items:
        if job.state == jobs.READING:
            st.info(f"**{name}**: {job.message}. You can ask questions when reading is done.",
                    icon=":material/hourglass_top:")
        elif job.state == jobs.EMBEDDING:
            st.info(f"**{name}**: ready for questions with keyword search. "
                    f"Full search is being prepared. {job.message}.", icon=":material/hourglass_bottom:")
    if not full_run[0] and [job.state for _, job in items] != shown:
        st.rerun()


show_progress()
full_run[0] = False

for name, job in items:
    if job.state == jobs.FAILED:
        st.warning(f"Skipped {name}: {job.error}")
        if st.button("Try again", key=f"retry-{job.folder.name}"):
            jobs.forget(job)
            st.rerun()

ready, pending = [], []
for name, job in items:
    chunks = job.chunks               # read before the state: a job can finish at any moment
    if job.state == jobs.READY:
        ready.append((name, job.folder))
    elif job.state == jobs.EMBEDDING and chunks:
        pending.append((name, job.folder, chunks))

if not ready and not pending:
    st.chat_input("Ask a question about your PDFs", disabled=True)
    st.stop()

try:
    with st.spinner("Loading the models"):
        retriever = load_retriever(tuple(f for _, f in ready), tuple(n for n, _ in ready),
                                   tuple((n, f) for n, f, _ in pending),
                                   [(c, n) for n, _, c in pending])
        load_llm()
except OllamaProblem as problem:
    st.error(str(problem))
    st.stop()
except Exception as error:
    st.error(f"Couldn't prepare the PDF: {error}")
    st.stop()


def choose(number):
    st.session_state.shown_turn = number


def ask_example(text):
    st.session_state.example = text


chat, panel = st.columns(2)
with chat:
    chat_box = st.container(border=True, height=BOX_HEIGHT, key="chat_box")
    typed = st.chat_input("Ask a question about your PDFs")
    st.caption("Each question is answered on its own, so write it in full. "
               "Check important dates and fees on the official website.")
with panel.container(border=True, height=BOX_HEIGHT, key="page_box"):
    slot = st.empty()

turns = st.session_state.setdefault("turns", [])
question = (typed or st.session_state.pop("example", "")).strip()
if question:
    number = st.session_state["turn_count"] = st.session_state.get("turn_count", 0) + 1
    turns.append({"id": number, "answer": Answer(question, retriever), "keyword_only": bool(pending),
                  "paths": {d.name: str(d.path) for d in documents}})
    st.session_state.shown_turn = number

shown_turn = next((t for t in turns if t["id"] == st.session_state.get("shown_turn")), turns[-1] if turns else None)
waiting = shown_turn is not None and not shown_turn["answer"].done
if shown_turn is None:
    with slot.container():
        st.subheader("Source page", anchor=False)
        st.write("When an answer is ready, the PDF page it comes from opens here, so you can check it.")
elif waiting:
    slot.caption("The source page opens here when the answer is finished.")
else:
    with slot.container():
        show_pages(shown_turn)

with chat_box:
    if not turns:
        st.subheader("What would you like to know?", anchor=False)
        st.caption("Searching " + ", ".join(name for name, *_ in ready + pending))
        if any(d.built_in and d.job.state in (jobs.READY, jobs.EMBEDDING) for d in documents):
            st.write("Type a question below, or try one of these:")
            for n, example in enumerate(EXAMPLES):
                st.button(example, key=f"example-{n}", icon=":material/arrow_forward:",
                          on_click=ask_example, args=(example,))
        else:
            st.write("Type a question below.")
    # An unfinished answer is picked up where it is, also after a visit to another page.
    for turn in turns:
        answer = turn["answer"]
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(answer.question)
        with st.chat_message("assistant", avatar=":material/menu_book:"):
            body = st.empty()
            if not answer.done:
                with st.spinner("Searching the PDFs"):
                    answer.wait_for_text()
                body.write_stream(answer.stream())
            body.markdown(mark_citations(answer.text))
            if answer.error:
                st.error(answer.error)
                continue
            with st.container(horizontal=True, vertical_alignment="center"):
                st.button(source_label(answer), key=f"view-{turn['id']}", icon=":material/find_in_page:",
                          on_click=choose, args=(turn["id"],), disabled=turn is shown_turn,
                          help="Shown beside the chat" if turn is shown_turn else None)
                st.caption(f"{answer.seconds:.0f} seconds"
                           + (" · keyword search only for PDFs still being prepared" if turn["keyword_only"] else ""))

if waiting:
    with slot.container():
        show_pages(shown_turn)
