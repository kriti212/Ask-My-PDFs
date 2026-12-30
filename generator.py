"""Question + retrieved chunks -> answer streamed from Ollama."""
from collections.abc import Iterator

import ollama

import config

SYSTEM = """You answer questions about an exam information brochure.
Rules:
- Use only the excerpts given. Never use outside knowledge.
- If the excerpts do not contain the answer, reply exactly: "I couldn't find that in the brochure."
- In table rows, " | " separates columns of the same row, written as "column: value". Everything in a row belongs together.
- Read every excerpt before answering. If any excerpt gives the specific date, amount, name or code asked for, state it.
- Keep numbers, dates, fees and paper codes exactly as written.
- Answer directly and briefly. Include conditions or exceptions that change the answer.
- End each fact with its page, like (page 12)."""


class OllamaProblem(Exception):
    """An Ollama failure, with a message suitable for the user."""


def page_label(chunk: dict) -> str:
    """'page 12', or 'pages 26-27' for a chunk that runs over a page break."""
    pages = chunk.get("pages") or [chunk["page"]]
    return f"page {pages[0]}" if len(pages) == 1 else f"pages {pages[0]}-{pages[-1]}"


def excerpt_heading(chunk: dict, several_documents: bool) -> str:
    if several_documents:
        return f"### Excerpt from {chunk['document']}, {page_label(chunk)}"
    return f"### Excerpt from {page_label(chunk)}"


def excerpt_text(chunk: dict) -> str:
    """The chunk's context, with a [page N] marker where a new page begins."""
    text = chunk["context"]
    for offset, page in reversed((chunk.get("page_starts") or [])[1:]):
        text = f"{text[:offset]}[page {page}] {text[offset:]}"
    return text


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """With one document the prompt is exactly the evaluated one; with several, each excerpt names its file."""
    several = len({c.get("document") for c in chunks}) > 1
    excerpts = "\n\n".join(f"{excerpt_heading(c, several)}\n{excerpt_text(c)}" for c in chunks)
    system = SYSTEM + ("\n- The excerpts come from several files: cite the file and page, "
                       "like (file.pdf, page 12)." if several else "")
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{excerpts}\n\n### Question\n{question}"}]


def _explain(error: Exception) -> OllamaProblem:
    if isinstance(error, ollama.ResponseError):
        if error.status_code == 404:
            return OllamaProblem(f"Model not found. Run: ollama pull {config.LLM_MODEL}")
        return OllamaProblem(f"Ollama reported an error: {error.error}")
    return OllamaProblem("Can't reach Ollama. Start the Ollama app and try again.")


OPTIONS = {"num_ctx": config.NUM_CTX, "temperature": config.TEMPERATURE,
           "num_predict": config.MAX_ANSWER_TOKENS}


def warm_up() -> None:
    """Load the model into memory before the first question."""
    try:
        ollama.generate(model=config.LLM_MODEL, options=OPTIONS, keep_alive=config.KEEP_ALIVE)
    except (ollama.ResponseError, ConnectionError, OSError) as error:
        raise _explain(error) from error


def answer(question: str, chunks: list[dict]) -> Iterator[str]:
    try:
        for part in ollama.chat(model=config.LLM_MODEL, messages=build_messages(question, chunks),
                                stream=True, think=False, options=OPTIONS,
                                keep_alive=config.KEEP_ALIVE):
            if part.message.content:
                yield part.message.content
    except (ollama.ResponseError, ConnectionError, OSError) as error:
        raise _explain(error) from error
