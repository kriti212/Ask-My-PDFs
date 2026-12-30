"""Which pages an answer cites, and pictures of those pages."""
import re
import subprocess
import sys

DPI = 130

# Runs in its own process: PyMuPDF must not be used by two threads at once, and a PDF may be
# being read in the background at this moment.
_RENDER = """
import sys, pymupdf
page = pymupdf.open(sys.argv[1], filetype="pdf")[int(sys.argv[2]) - 1]
sys.stdout.buffer.write(page.get_pixmap(dpi=int(sys.argv[3])).tobytes("png"))
"""


def render(path: str, page: int, dpi: int = DPI) -> bytes:
    """The page as a PNG picture."""
    result = subprocess.run([sys.executable, "-I", "-c", _RENDER, str(path), str(page), str(dpi)],
                            capture_output=True, timeout=60,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode or not result.stdout.startswith(b"\x89PNG"):
        raise ValueError(f"Page {page} could not be shown.")
    return result.stdout


def given_pages(sources: list[dict]) -> list[tuple[str, int]]:
    """(document, page) for every page the model was given, best source first."""
    return list(dict.fromkeys((s["document"], p) for s in sources for p in s.get("pages") or [s["page"]]))


def cited_pages(text: str, sources: list[dict]) -> list[tuple[str, int]]:
    """(document, page) for the pages named in the answer, in that order.

    Understands (page 12), (page 8, page 26), (pages 26-27) and (file.pdf, page 12). Only pages the
    model was given count, so a made-up page number is never shown as a source."""
    given = given_pages(sources)
    names = {document for document, _ in given}
    found = []
    # A bracket can hold several citations; a file name applies to the pages in its bracket.
    # File names may contain brackets themselves, e.g. "guide (2).pdf", so they are swapped out first.
    tokens = {name: f"\x00{n}\x00" for n, name in enumerate(sorted(names, key=len, reverse=True))}
    for name, token in tokens.items():
        text = text.replace(name, token)
    for group in re.findall(r"\([^()]*\)|[^()]+", text):
        named = {name for name, token in tokens.items() if token in group}
        for mention in re.finditer(r"\bpages?\s+(\d+(?:\s*(?:-|–|,|and|to)\s*\d+)*)", group, flags=re.I):
            for first, last in re.findall(r"(\d+)(?:\s*(?:-|–|to)\s*(\d+))?", mention[1]):
                for document, page in given:
                    if int(first) <= page <= int(last or first) and (not named or document in named):
                        found.append((document, page))
    return list(dict.fromkeys(found))
