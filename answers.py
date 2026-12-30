"""Answers questions in background threads, so leaving the Chat page doesn't stop an answer."""
import logging
import threading
import time
from collections.abc import Iterator

import generator

_one_at_a_time = threading.Lock()    # the search models and Ollama handle one question at a time


class Answer:
    """One answer in progress or finished. The page shows it; the thread writes it."""

    def __init__(self, question: str, retriever):
        self.question = question
        self.text = ""
        self.sources = []
        self.error = ""
        self.seconds = 0.0
        self.done = False
        self._cancelled = False
        threading.Thread(target=self._run, args=(retriever,), daemon=True).start()

    def cancel(self) -> None:
        """Stop writing, e.g. because the chat was cleared."""
        self._cancelled = True

    def _run(self, retriever) -> None:
        try:
            with _one_at_a_time:
                if self._cancelled:
                    return
                start = time.perf_counter()
                self.sources, _ = retriever.search(self.question)
                parts = generator.answer(self.question, self.sources)
                try:
                    for part in parts:
                        if self._cancelled:
                            return
                        self.text += part
                finally:
                    parts.close()    # also tells Ollama to stop
                    self.seconds = time.perf_counter() - start
        except generator.OllamaProblem as problem:
            self.error = str(problem)
        except Exception as error:
            logging.getLogger(__name__).exception("Answering failed")
            self.error = f"Something went wrong: {error}"
        finally:
            self.done = True

    def wait_for_text(self) -> None:
        while not self.text and not self.done:
            time.sleep(0.05)

    def stream(self) -> Iterator[str]:
        """Everything written so far, then the rest as it arrives."""
        shown = 0
        while True:
            done = self.done         # read before the text, so the last part is never missed
            text = self.text
            if len(text) > shown:
                yield text[shown:]
                shown = len(text)
            if done:
                return
            time.sleep(0.05)
