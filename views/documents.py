"""Documents page: add PDFs, follow their processing, choose which are searched, remove them."""
import streamlit as st

import jobs
import library
import page_images

st.set_page_config(layout="centered")

BUSY = (jobs.READING, jobs.EMBEDDING)


@st.cache_data(show_spinner=False, max_entries=50)
def first_page(path: str) -> bytes | None:
    try:
        return page_images.render(path, 1, dpi=40)
    except Exception:
        return None      # the list works without the picture


@st.dialog("Remove this PDF?")
def confirm_removal(document):
    st.text(document.name)
    st.write("This deletes the app's saved copy and its search index. Your original file is not touched.")
    if st.button("Remove", type="primary", key="confirm-remove"):
        try:
            library.remove(document)
        except (ValueError, OSError) as error:
            st.error(f"Couldn't remove it: {error}")
        else:
            st.rerun()


st.title("Documents", anchor=False)
st.write("Add PDFs and choose which ones the chat searches. Files stay on this computer.")

# A new key empties the upload box once its files are saved.
round_ = st.session_state.setdefault("upload_round", 0)
uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True, key=f"upload-{round_}")
if uploads:
    messages = []
    with st.spinner("Saving"):
        for upload in uploads:
            try:
                document, new = library.add(upload.name, upload.getvalue())
                messages.append(("success", f"Added {document.name}") if new else
                                ("info", f"{upload.name} was already added as {document.name}"))
            except (ValueError, OSError) as error:
                messages.append(("error", f"{upload.name} was not added. {error}"))
    st.session_state.upload_messages = messages
    st.session_state.upload_round += 1
    st.rerun()
notices = st.container()      # always there, so the list below keeps its place when the messages go
for kind, message in st.session_state.pop("upload_messages", []):
    getattr(notices, kind)(message)

items = [(d, d.job) for d in library.documents()]
shown = [job.state for _, job in items]
full_run = [True]


def show_document(document, job):
    thumbnail = first_page(str(document.path))
    state = job.state          # read after the slow picture, so it fits the message shown with it
    with st.container(border=True):
        picture, details, actions = st.columns([1, 5, 2], vertical_alignment="center")
        if thumbnail:
            with picture.container(key=f"thumb-{document.id}"):
                st.image(thumbnail, width="stretch")
        with details:
            with st.container(key=f"name-{document.id}", gap=None):
                st.text(document.name)
                st.caption(f"{document.pages} pages" + (" · built-in" if document.built_in else ""))
            if state == jobs.READY:
                st.badge("Ready", icon=":material/check:", color="green")
            elif state == jobs.READING:
                st.progress(library.progress(job), text=f"Step 1 of 2 · {job.message}")
            elif state == jobs.EMBEDDING:
                st.progress(library.progress(job), text=f"Step 2 of 2 · {job.message}")
                st.caption("You can already ask questions. Keyword search is used until this step is done.")
            else:
                st.error(f"Couldn't process this PDF: {job.error}")
                if st.button("Try again", key=f"retry-{document.id}"):
                    jobs.forget(job)
                    st.rerun()
        with actions:
            chosen = st.toggle("Search this PDF", value=document.selected, key=f"select-{document.id}",
                               disabled=state == jobs.FAILED)
            if chosen != document.selected:
                library.select(document.id, chosen)
                document.selected = chosen
            if not document.built_in and st.button(
                    "Remove", key=f"remove-{document.id}", icon=":material/delete:", type="tertiary",
                    disabled=state in BUSY, help="Available when processing is finished" if state in BUSY else None):
                confirm_removal(document)


@st.fragment(run_every=2 if any(s in BUSY for s in shown) else None)
def show_documents():
    """Updates by itself while a PDF is being processed."""
    for document, job in items:
        show_document(document, job)
    if not full_run[0] and [job.state for _, job in items] != shown:
        st.rerun()


if items:
    show_documents()
    full_run[0] = False
else:
    st.info("Add a PDF to begin.")
