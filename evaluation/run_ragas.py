"""End-to-end answer evaluation with RAGAS, using local Gemma (Ollama) as generator and judge.

The production pipeline is used unchanged: Retriever.search (hybrid BGE + BM25, cross-encoder
re-ranking, top config.TOP_K chunks) followed by the production prompt in generator.py.

python -m evaluation.run_ragas                      new run on the representative subset
python -m evaluation.run_ragas --questions Q001 Q047  new run on chosen questions
python -m evaluation.run_ragas --resume DIR         continue a stopped run (scores not redone)

Nothing in config.py is changed. Each run is saved in evaluation/results/ragas/<time>/."""

import argparse
import asyncio
import csv
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import config
from evaluation import dataset
from evaluation.relevance import RelevanceJudge
from evaluation.run_retrieval import RESULTS_DIR, dataset_version

OUT_DIR = RESULTS_DIR / "ragas"

# Representative subset, chosen by hand before running. The dataset has no type field, so the
# type is recorded here: Q001-Q046 are factual look-ups (incl. syllabus), Q051-Q062 conceptual or
# definition questions, Q063-Q068 multi-hop questions and the rest unanswerable.
SELECTION = {   # 4 per type: about 75 s per metric with Gemma as judge keeps the run under 2 hours
    "Q001": "factual", "Q007": "factual", "Q016": "factual", "Q032": "factual",
    "Q052": "conceptual", "Q053": "conceptual", "Q057": "conceptual", "Q058": "conceptual",
    "Q063": "multi_hop", "Q064": "multi_hop", "Q065": "multi_hop", "Q066": "multi_hop",
    "Q047": "unanswerable", "Q049": "unanswerable", "Q069": "unanswerable", "Q070": "unanswerable",
}

METRICS = ["faithfulness", "answer_relevancy", "answer_correctness",
           "context_precision", "context_recall"]
INPUTS = {"faithfulness": ("user_input", "response", "retrieved_contexts"),
          "answer_relevancy": ("user_input", "response"),
          "answer_correctness": ("user_input", "response", "reference"),
          "context_precision": ("user_input", "reference", "retrieved_contexts"),
          "context_recall": ("user_input", "retrieved_contexts", "reference")}
# With no supporting text in the PDF, context precision and recall against the reference
# "I couldn't find that in the brochure." measure nothing, so they are not scored there.
UNANSWERABLE_METRICS = ["faithfulness", "answer_relevancy", "answer_correctness"]

REFUSAL = "couldn't find that in the brochure"
SEED = 42
GEN_TIMEOUT = 240       # seconds for one answer
GEN_ATTEMPTS = 2
METRIC_TIMEOUT = 900    # seconds for one metric on one question (several judge calls)


def type_of(question_id: str) -> str:
    return SELECTION.get(question_id, "unanswerable" if question_id in
                         {"Q047", "Q048", "Q049", "Q050", "Q069", "Q070"} else "other")


def refused(response: str | None) -> bool:
    return bool(response) and REFUSAL in response.replace("\u2019", "'").lower()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------- configuration ----------

def judge_settings() -> dict:
    return {"model": config.JUDGE_MODEL, "url": config.JUDGE_URL, "temperature": config.JUDGE_TEMPERATURE,
            "reasoning_effort": config.JUDGE_REASONING, "seed": SEED,
            "request_timeout_s": config.EVAL_TIMEOUT, "retries": config.EVAL_RETRIES,
            "metric_timeout_s": METRIC_TIMEOUT, "concurrency": 1}


def check_local() -> None:
    """Refuse to run if the judge would call anything but a local server."""
    host = config.JUDGE_URL.split("//", 1)[-1].split(":", 1)[0].split("/", 1)[0]
    if host not in {"localhost", "127.0.0.1"}:
        sys.exit(f"Judge URL {config.JUDGE_URL} is not local; refusing to send data to it.")
    # The embedding model is already cached; stop Hugging Face from reaching the network.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from ragas_eval import check_judge
    check_judge()


def build_metrics() -> dict:
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (AnswerCorrectness, AnswerRelevancy, ContextPrecision,
                                           ContextRecall, Faithfulness)

    client = AsyncOpenAI(base_url=config.JUDGE_URL, api_key="ollama",
                         timeout=config.EVAL_TIMEOUT, max_retries=config.EVAL_RETRIES)
    llm = llm_factory(config.JUDGE_MODEL, client=client, temperature=config.JUDGE_TEMPERATURE,
                      reasoning_effort=config.JUDGE_REASONING, seed=SEED)
    embeddings = HuggingFaceEmbeddings(model=config.EVAL_EMBED_MODEL, use_api=False, device="cpu")
    return {"faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
            "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
            "context_precision": ContextPrecision(llm=llm),
            "context_recall": ContextRecall(llm=llm)}


# ---------- answers ----------

def generate(question: str, chunks: list[dict], client, seed: int) -> tuple[str | None, str | None, int]:
    """The production prompt and options, with a timeout, a retry and a fixed seed."""
    import generator
    error = None
    for attempt in range(1, GEN_ATTEMPTS + 1):
        try:
            reply = client.chat(model=config.LLM_MODEL, messages=generator.build_messages(question, chunks),
                                think=False, options={**generator.OPTIONS, "seed": seed},
                                keep_alive=config.KEEP_ALIVE)
            text = (reply.message.content or "").strip()
            if text:
                return text, None, attempt
            error = "empty answer"
        except Exception as problem:   # timeout, connection or Ollama error
            error = f"{type(problem).__name__}: {problem}"[:300]
    return None, error, GEN_ATTEMPTS


def collect(records: list[dict], path: Path, seed: int) -> list[dict]:
    import ollama
    from generator import warm_up
    from ingest import build_index
    from retriever import Retriever

    retriever = Retriever(build_index(config.DEFAULT_PDF.read_bytes()))
    judge = RelevanceJudge()
    client = ollama.Client(timeout=GEN_TIMEOUT)
    warm_up()
    samples = []
    with path.open("w", encoding="utf-8") as file:
        for n, record in enumerate(records, 1):
            start = time.perf_counter()
            chunks, timing = retriever.search(record["question"])
            retrieved = time.perf_counter()
            response, error, attempts = generate(record["question"], chunks, client, seed)
            contexts = [c["context"] for c in chunks]
            covered = set()
            for text in contexts:
                covered |= judge.judge(record, text).covers
            groups = len(record.get("evidence_groups") or record["relevant_spans"])
            sample = {"question_id": record["question_id"], "question_type": type_of(record["question_id"]),
                      "answerable": record["answerable"], "user_input": record["question"],
                      "retrieved_contexts": contexts, "retrieved_pages": [c["page"] for c in chunks],
                      "response": response, "reference": record["reference_answer"],
                      "generation_error": error, "generation_attempts": attempts,
                      "refused": refused(response),
                      "span_recall": round(len(covered) / groups, 3) if record["answerable"] and groups else None,
                      "retrieval_seconds": round(retrieved - start, 2),
                      "answer_seconds": round(time.perf_counter() - retrieved, 1)}
            file.write(json.dumps(sample, ensure_ascii=False) + "\n")
            file.flush()
            samples.append(sample)
            state = "FAILED: " + error if error else ("refused" if sample["refused"] else "answered")
            print(f"[{n}/{len(records)}] {sample['question_id']} {state} in {sample['answer_seconds']}s",
                  flush=True)
    return samples


# ---------- scoring ----------

def todo_metrics(sample: dict) -> list[str]:
    if sample["response"] is None:
        return []
    return METRICS if sample["answerable"] else UNANSWERABLE_METRICS


def load_scores(path: Path) -> dict:
    done = {}
    for row in read_jsonl(path):
        if row["value"] is not None:
            done[(row["question_id"], row["metric"])] = row
    return done


async def score(samples: list[dict], metrics: dict, path: Path) -> None:
    """One metric on one question at a time, each result saved as soon as it is known."""
    done = load_scores(path)
    todo = [(s, m) for s in samples for m in todo_metrics(s) if (s["question_id"], m) not in done]
    print(f"\nScoring {len(todo)} question-metric pairs ({len(done)} already done)", flush=True)
    with path.open("a", encoding="utf-8") as file:
        for n, (sample, name) in enumerate(todo, 1):
            start = time.perf_counter()
            try:
                result = await asyncio.wait_for(
                    metrics[name].ascore(**{k: sample[k] for k in INPUTS[name]}), METRIC_TIMEOUT)
                value = None if result.value is None else float(result.value)
                error = None if value is not None and not math.isnan(value) else "judge gave no score"
                reason = getattr(result, "reason", None)
            except asyncio.TimeoutError:
                value, error, reason = None, f"timeout after {METRIC_TIMEOUT}s", None
            except Exception as problem:   # one failure must not end the run
                value, error, reason = None, f"{type(problem).__name__}: {problem}"[:500], None
            if error:
                value = None
            seconds = round(time.perf_counter() - start, 1)
            file.write(json.dumps({"question_id": sample["question_id"], "metric": name, "value": value,
                                   "error": error, "reason": reason if isinstance(reason, str) else None,
                                   "seconds": seconds}, ensure_ascii=False) + "\n")
            file.flush()
            shown = f"{value:.3f}" if value is not None else f"FAILED ({error[:70]})"
            print(f"  [{n}/{len(todo)}] {sample['question_id']} {name:<18} {shown}  {seconds}s", flush=True)


# ---------- results ----------

def stats(values: list[float]) -> dict:
    return {"mean": round(statistics.mean(values), 3) if values else None,
            "median": round(statistics.median(values), 3) if values else None, "n": len(values)}


def summarize(samples: list[dict], scores: dict) -> dict:
    groups = {"answerable": [s for s in samples if s["answerable"]],
              "unanswerable": [s for s in samples if not s["answerable"]]}
    for kind in ("factual", "conceptual", "multi_hop"):
        groups[kind] = [s for s in samples if s["question_type"] == kind]
    out = {}
    for group, items in groups.items():
        entry = {"questions": len(items)}
        for name in METRICS:
            wanted = [s for s in items if name in todo_metrics(s) or
                      (s["response"] is None and (s["answerable"] or name in UNANSWERABLE_METRICS))]
            values = [scores[(s["question_id"], name)]["value"] for s in wanted
                      if (s["question_id"], name) in scores]
            entry[name] = {**stats(values), "failed": len(wanted) - len(values)} if wanted else None
        spans = [s["span_recall"] for s in items if s["span_recall"] is not None]
        entry["span_recall_top3"] = stats(spans)
        entry["refused"] = sum(s["refused"] for s in items)
        entry["generation_failed"] = sum(s["response"] is None for s in items)
        entry["answer_seconds"] = stats([s["answer_seconds"] for s in items])
        out[group] = entry
    return out


def failures(samples: list[dict], path: Path) -> list[dict]:
    rows = [{"question_id": s["question_id"], "stage": "generation", "error": s["generation_error"]}
            for s in samples if s["response"] is None]
    latest = {}
    for row in read_jsonl(path):
        latest[(row["question_id"], row["metric"])] = row
    rows += [{"question_id": k[0], "stage": k[1], "error": r["error"]}
             for k, r in sorted(latest.items()) if r["value"] is None]
    return rows


def flags(samples: list[dict], scores: dict) -> list[dict]:
    """Cases worth a manual look: refusal errors, low scores, and judge vs span-match disagreements."""
    out = []
    get = lambda s, m: scores.get((s["question_id"], m), {}).get("value")
    for s in samples:
        q = s["question_id"]
        if not s["answerable"] and not s["refused"] and s["response"]:
            out.append({"question_id": q, "issue": "unanswerable question was answered (possible invention)"})
        if s["answerable"] and s["refused"]:
            out.append({"question_id": q, "issue": "answerable question was refused"})
        for m in METRICS:
            v = get(s, m)
            if s["answerable"] and v is not None and v < 0.5:
                out.append({"question_id": q, "issue": f"low {m} ({v:.2f})"})
        cr = get(s, "context_recall")
        if s["span_recall"] is not None and cr is not None and abs(cr - s["span_recall"]) >= 0.5:
            out.append({"question_id": q, "issue": f"RAGAS context recall {cr:.2f} vs span match "
                                                   f"{s['span_recall']:.2f}: judge and span match disagree"})
    return out


def write_outputs(folder: Path, run: dict, samples: list[dict]) -> dict:
    scores = load_scores(folder / "scores.jsonl")
    summary = summarize(samples, scores)
    errors = failures(samples, folder / "scores.jsonl")
    flagged = flags(samples, scores)
    with (folder / "per_question.csv").open("w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(["question_id", "question_type", "answerable", "question", "reference", "response",
                    "refused", "retrieved_pages", "span_recall_top3", *METRICS, "answer_seconds", "errors"])
        for s in samples:
            q = s["question_id"]
            w.writerow([q, s["question_type"], s["answerable"], s["user_input"], s["reference"],
                        s["response"] or "", s["refused"], " ".join(map(str, s["retrieved_pages"])),
                        "" if s["span_recall"] is None else s["span_recall"],
                        *["" if (q, m) not in scores else round(scores[(q, m)]["value"], 4) for m in METRICS],
                        s["answer_seconds"], " | ".join(f"{e['stage']}: {e['error']}" for e in errors
                                                        if e["question_id"] == q)])
    result = {"run": run, "updated": datetime.now().isoformat(timespec="seconds"),
              "summary": summary, "failures": errors, "flags": flagged}
    (folder / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (folder / "inspection.md").write_text(inspection(samples, scores), encoding="utf-8")
    return result


def inspection(samples: list[dict], scores: dict) -> str:
    """Every answer next to its reference and contexts, for reading by a person."""
    lines = ["# Answers for manual inspection", ""]
    for s in samples:
        q = s["question_id"]
        cells = ", ".join(f"{m} {scores[(q, m)]['value']:.2f}" for m in METRICS if (q, m) in scores)
        lines += [f"## {q} ({s['question_type']})", "", f"**Question:** {s['user_input']}", "",
                  f"**Reference:** {s['reference']}", "", f"**Answer:** {s['response']}", "",
                  f"**Scores:** {cells or 'none'}; span recall (top 3): {s['span_recall']}", "",
                  f"**Contexts** (pages {s['retrieved_pages']}):", ""]
        lines += [f"{i}. {c[:700].replace(chr(10), ' ')}{' ...' if len(c) > 700 else ''}"
                  for i, c in enumerate(s["retrieved_contexts"], 1)]
        lines.append("")
    return "\n".join(lines)


def print_summary(result: dict, folder: Path) -> None:
    s = result["summary"]
    print(f"\n{'group':<13}" + "".join(f"{m[:17]:>19}" for m in METRICS) + f"{'span R@3':>10}")
    for group, data in s.items():
        cells = ["-" if data[m] is None or data[m]["mean"] is None else f"{data[m]['mean']:.3f} ({data[m]['n']})"
                 for m in METRICS]
        span = data["span_recall_top3"]["mean"]
        print(f"{group:<13}" + "".join(f"{c:>19}" for c in cells) + f"{'-' if span is None else span:>10}")
    u = s["unanswerable"]
    print(f"\nUnanswerable refused: {u['refused']}/{u['questions']}   "
          f"answerable refused: {s['answerable']['refused']}/{s['answerable']['questions']}   "
          f"failures: {len(result['failures'])}")
    print(f"Saved in {folder}")


# ---------- main ----------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", nargs="+", help="question ids (default: the representative subset)")
    parser.add_argument("--resume", type=Path, help="run folder to continue")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    check_local()
    if args.resume:
        folder = args.resume.resolve()
        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if run["judge"]["model"] != config.JUDGE_MODEL:
            sys.exit("This run used a different judge; scores from two judges can't be mixed.")
        samples = read_jsonl(folder / "samples.jsonl")
    else:
        ids = args.questions or list(SELECTION)
        records = {r["question_id"]: r for r in dataset.load()}
        missing = [q for q in ids if q not in records]
        if missing:
            sys.exit(f"Unknown question ids: {missing}")
        folder = args.out / datetime.now().strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        run = {"created": datetime.now().isoformat(timespec="seconds"),
               "dataset": dataset_version(dataset.DATASET), "questions": ids,
               "question_types": {q: type_of(q) for q in ids},
               "pipeline": {"retriever": "retriever.Retriever.search (production, unchanged)",
                            "embedding_model": config.EMBED_MODEL, "reranker": config.RERANK_MODEL,
                            "search_k": config.SEARCH_K, "rerank_k": config.RERANK_K,
                            "top_k": config.TOP_K, "chunk_tokens": config.CHUNK_TOKENS,
                            "overlap_tokens": config.OVERLAP_TOKENS, "index_version": config.INDEX_VERSION},
               "generator": {"model": config.LLM_MODEL, "server": "local Ollama",
                             "temperature": config.TEMPERATURE, "num_ctx": config.NUM_CTX,
                             "max_tokens": config.MAX_ANSWER_TOKENS, "seed": args.seed, "think": False,
                             "timeout_s": GEN_TIMEOUT, "attempts": GEN_ATTEMPTS,
                             "prompt": "generator.SYSTEM (production)"},
               "judge": judge_settings(),
               "evaluator_embeddings": {"model": config.EVAL_EMBED_MODEL, "provider":
                                        "ragas HuggingFaceEmbeddings, local sentence-transformers, CPU",
                                        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE")},
               "ragas_version": version("ragas"), "metrics": METRICS,
               "unanswerable_metrics": UNANSWERABLE_METRICS,
               "span_match": RelevanceJudge().settings(),
               "same_model_generates_and_judges": config.JUDGE_MODEL == config.LLM_MODEL}
        (folder / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
        samples = collect([records[q] for q in ids], folder / "samples.jsonl", args.seed)

    print(f"Judge: {config.JUDGE_MODEL} via {config.JUDGE_URL}   Run: {folder}", flush=True)
    start = time.perf_counter()
    try:
        asyncio.run(score(samples, build_metrics(), folder / "scores.jsonl"))
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved; continue with --resume.")
    print(f"Scoring time: {time.perf_counter() - start:.0f}s")
    print_summary(write_outputs(folder, run, samples), folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
