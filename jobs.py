"""Reads and embeds PDFs in background threads, so nothing done in the app can restart the work.

Two threads: one reads PDFs, one embeds them. A second PDF can therefore be read while the first
is still being embedded. Jobs belong to the running app, not to a browser tab."""
import logging
import queue
import threading
from pathlib import Path

import ingest

READING, EMBEDDING, READY, FAILED = "reading", "embedding", "ready", "failed"


class Job:
    def __init__(self, folder: Path, pdf_bytes: bytes):
        self.folder = folder
        self.pdf_bytes = pdf_bytes
        self.state = READING
        self.message = "Waiting to be read"
        self.chunks = None      # set once the PDF is read; keyword search works from then on
        self.error = ""

    @property
    def searchable(self) -> bool:
        return self.state in (EMBEDDING, READY)


_jobs: dict[Path, Job] = {}
_lock = threading.Lock()
_to_read: queue.Queue = queue.Queue()
_to_embed: queue.Queue = queue.Queue()
_started = False


def submit(pdf_bytes: bytes) -> Job:
    """The job for this PDF. Starts one only if the PDF is neither indexed nor in progress."""
    global _started
    folder = ingest.index_path(pdf_bytes)
    with _lock:
        job = _jobs.get(folder)
        if job and (job.state != READY or ingest.is_indexed(folder)):
            return job
        job = _jobs[folder] = Job(folder, pdf_bytes)
        if ingest.is_indexed(folder):
            _finish(job)
            return job
        if not _started:
            for work, step in ((_to_read, _read), (_to_embed, _embed)):
                threading.Thread(target=_worker, args=(work, step), daemon=True).start()
            _started = True
        _to_read.put(job)
        return job


def forget(job: Job) -> None:
    """Drop a failed job, so that the next submit tries again."""
    with _lock:
        if job.state == FAILED:
            _jobs.pop(job.folder, None)


def _finish(job: Job) -> None:
    job.message = "Ready"
    job.state = READY
    job.pdf_bytes = job.chunks = None    # both are on disk or no longer needed


def _worker(work: queue.Queue, step) -> None:
    while True:
        job = work.get()
        try:
            step(job)
        except Exception as error:
            if not isinstance(error, ValueError):    # ValueError: a PDF without readable text
                logging.getLogger(__name__).exception("Indexing failed")
            job.error = str(error) or type(error).__name__
            job.pdf_bytes = job.chunks = None
            job.state = FAILED


def _read(job: Job) -> None:
    def status(message):
        job.message = message
    job.chunks = ingest.read_chunks(job.pdf_bytes, status)
    job.message = "Waiting to be embedded"
    job.state = EMBEDDING
    _to_embed.put(job)


def _embed(job: Job) -> None:
    def status(message):
        job.message = message
    vectors = ingest.embed_chunks(job.chunks, status)
    ingest.save_index(job.folder, job.chunks, vectors)
    _finish(job)
