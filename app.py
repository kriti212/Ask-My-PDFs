"""Streamlit chatbot.  Start with:  streamlit run app.py

This file sets up the pages and the look; the pages are in views/, the colours in .streamlit/config.toml."""
from pathlib import Path

import streamlit as st

import config

VIEWS = Path(__file__).resolve().parent / "views"

# Only what the theme settings can't do: less empty space at the top, and chat halves as high as the window.
STYLE = """<style>
[data-testid="stMainBlockContainer"] { padding-top: 4.75rem; padding-bottom: 1rem; }
[class*="st-key-name-"] [data-testid="stText"] { font-weight: 600; }
[class*="st-key-thumb-"] img { border: 1px solid rgba(128, 128, 128, .35); border-radius: 3px; }
[class*="st-key-example-"] button { justify-content: flex-start; text-align: left; }
.st-key-page_box { background: rgba(110, 140, 130, .12); }
.st-key-page_box [data-testid="stImage"] img { border-radius: 2px; box-shadow: 0 2px 10px rgba(0, 0, 0, .22); }
@media (min-width: 641px) {
  [data-testid="stLayoutWrapper"]:has(> .st-key-chat_box), .st-key-chat_box { height: max(22rem, calc(100vh - 18.5rem)) !important; flex: none !important; }
  [data-testid="stLayoutWrapper"]:has(> .st-key-page_box), .st-key-page_box { height: max(28.5rem, calc(100vh - 12rem)) !important; flex: none !important; }
}
</style>"""

st.set_page_config(page_title="Ask My PDFs", page_icon=":material/menu_book:")

problems = config.validate()
if problems:
    st.error("The settings in config.py are not valid:\n\n" + "\n".join(f"- {p}" for p in problems))
    st.stop()

page = st.navigation([
    st.Page(VIEWS / "chat.py", title="Chat", icon=":material/forum:", default=True),
    st.Page(VIEWS / "documents.py", title="Documents", icon=":material/description:"),
], position="top")
st.html(STYLE)
page.run()
