"""Score the RAG pipeline with RAGAS: context relevance, faithfulness and answer correctness.

A judge LLM (config.JUDGE_MODEL, running locally in Ollama) grades each answer. Each run is saved
in eval_runs/<time>/ and can be continued if it is stopped.

python ragas_eval.py                          new run on every question in evaluation_dataset.json
python ragas_eval.py --limit 3                new run on the first 3 questions
python ragas_eval.py --metrics faithfulness   score only some metrics (comma-separated)
python ragas_eval.py --resume eval_runs/X     continue a run that was stopped
python ragas_eval.py --samples FILE           new run that re-scores answers saved in an earlier run"""

import argparse
import asyncio
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import config

METRICS = ["context_relevance", "faithfulness", "answer_correctness"]
INPUTS = {"context_relevance": ("user_input", "retrieved_contexts"),
          "faithfulness": ("user_input", "response", "retrieved_contexts"),
          "answer_correctness": ("user_input", "response", "reference")}


# ---------- judge ----------

def check_judge() -> None:
    """Fail early if Ollama isn't running or the judge model isn't downloaded."""
    from openai import APIConnectionError, OpenAI
    try:
        client = OpenAI(base_url=config.JUDGE_URL, api_key="ollama", timeout=30)
        available = {m.id for m in client.models.list().data}
    except APIConnectionError:
        sys.exit("Can't reach Ollama. Start the Ollama app and try again.")
    if config.JUDGE_MODEL not in available:
        sys.exit(f"Judge model not found. Run: ollama pull {config.JUDGE_MODEL}")


def build_metrics(names: list[str]) -> dict:
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerCorrectness, ContextRelevance, Faithfulness

    # Ollama speaks the OpenAI protocol; it ignores the key, but the client needs one.
    client = AsyncOpenAI(base_url=config.JUDGE_URL, api_key="ollama",
                         timeout=config.EVAL_TIMEOUT, max_retries=config.EVAL_RETRIES)
    llm = llm_factory(config.JUDGE_MODEL, client=client, temperature=config.JUDGE_TEMPERATURE,
                      reasoning_effort=config.JUDGE_REASONING)
    makers = {"context_relevance": lambda: ContextRelevance(llm=llm),
              "faithfulness": lambda: Faithfulness(llm=llm),
              "answer_correctness": lambda: AnswerCorrectness(
                  llm=llm, embeddings=HuggingFaceEmbeddings(model=config.EVAL_EMBED_MODEL))}
    return {name: makers[name]() for name in names}


# ---------- data ----------

def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def collect_samples(dataset: list[dict], path: Path) -> list[dict]:
    """Run retrieval and generation for each question and save the results in RAGAS format."""
    from generator import OllamaProblem, answer, warm_up
    from ingest import build_index
    from retriever import Retriever

    retriever = Retriever(build_index(config.DEFAULT_PDF.read_bytes()))
    samples = []
    try:
        warm_up()
        with path.open("w", encoding="utf-8") as file:
            for n, item in enumerate(dataset, 1):
                start = time.perf_counter()
                chunks, _ = retriever.search(item["question"])
                response = "".join(answer(item["question"], chunks)).strip()
                sample = {"question_id": item["question_id"],
                          "user_input": item["question"],
                          "retrieved_contexts": [c["context"] for c in chunks],
                          "response": response,
                          "reference": item["reference_answer"],
                          "retrieved_chunk_ids": [c["id"] for c in chunks],
                          "retrieved_pages": [c["page"] for c in chunks],
                          "relevant_chunk_ids": item["relevant_chunk_ids"],
                          "answer_seconds": round(time.perf_counter() - start, 1)}
                file.write(json.dumps(sample, ensure_ascii=False) + "\n")
                file.flush()
                samples.append(sample)
                print(f"[{n}/{len(dataset)}] {sample['question_id']} answered "
                      f"in {sample['answer_seconds']}s")
    except OllamaProblem as problem:
        sys.exit(f"Generating answers failed: {problem}")
    return samples


def reuse_samples(dataset: list[dict], path: Path) -> list[dict]:
    """Answers from an earlier run, with reference answers taken from the current dataset."""
    current = {item["question_id"]: item for item in dataset}
    samples = []
    for sample in read_jsonl(path):
        item = current.get(sample["question_id"])
        if item:
            samples.append({**sample, "reference": item["reference_answer"],
                            "relevant_chunk_ids": item["relevant_chunk_ids"]})
    if not samples:
        sys.exit(f"No samples in {path} match evaluation_dataset.json")
    return samples


# ---------- scoring ----------

def load_scores(path: Path) -> tuple[dict, dict]:
    """Successful scores and last errors, keyed by (question_id, metric)."""
    done, errors = {}, {}
    for row in read_jsonl(path):
        key = (row["question_id"], row["metric"])
        if row["value"] is None:
            errors[key] = row["error"]
        else:
            done[key] = row["value"]
            errors.pop(key, None)
    return done, errors


async def score(samples: list[dict], metrics: dict, done: dict, errors: dict, path: Path) -> None:
    """Score every (question, metric) pair that has no score yet, saving each as it finishes."""
    gate = asyncio.Semaphore(config.EVAL_MAX_WORKERS)
    todo = [(s, name) for s in samples for name in metrics if (s["question_id"], name) not in done]
    print(f"\nScoring {len(todo)} question-metric pairs "
          f"({len(samples) * len(metrics) - len(todo)} already done)")

    with path.open("a", encoding="utf-8") as file:
        async def one(sample: dict, name: str) -> None:
            key = (sample["question_id"], name)
            async with gate:
                start = time.perf_counter()
                try:
                    result = await metrics[name].ascore(**{k: sample[k] for k in INPUTS[name]})
                    value = None if result.value is None else float(result.value)
                    error = None if value is not None and not math.isnan(value) else "judge gave no score"
                    if error:
                        value = None
                except Exception as problem:  # one failed metric must not end the run
                    value, error = None, f"{type(problem).__name__}: {problem}"[:500]
                file.write(json.dumps({"question_id": key[0], "metric": name, "value": value,
                                       "error": error}, ensure_ascii=False) + "\n")
                file.flush()
                if value is None:
                    errors[key] = error
                else:
                    done[key] = value
                    errors.pop(key, None)
                shown = f"{value:.3f}" if value is not None else f"FAILED ({error[:80]})"
                print(f"  {key[0]:<4} {name:<19} {shown}  {time.perf_counter() - start:.1f}s")

        await asyncio.gather(*(one(s, name) for s, name in todo))


# ---------- results ----------

def summarize(samples: list[dict], names: list[str], done: dict) -> dict:
    """Mean and median per metric, with questions the PDF can't answer reported separately."""
    groups = {"all": samples,
              "answerable": [s for s in samples if s["relevant_chunk_ids"]],
              "unanswerable": [s for s in samples if not s["relevant_chunk_ids"]]}
    summary = {}
    for group, items in groups.items():
        summary[group] = {"questions": len(items)}
        for name in names:
            values = [done[(s["question_id"], name)] for s in items if (s["question_id"], name) in done]
            summary[group][name] = {
                "mean": round(statistics.mean(values), 3) if values else None,
                "median": round(statistics.median(values), 3) if values else None,
                "scored": len(values),
                "missing": [s["question_id"] for s in items if (s["question_id"], name) not in done]}
    return summary


def save_results(run_dir: Path, run: dict, samples: list[dict], done: dict, errors: dict) -> dict:
    names = run["metrics"]
    with (run_dir / "scores.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["question_id", "question", "response", "reference", "retrieved_pages",
                         "answer_seconds", *names, "errors"])
        for s in samples:
            keys = [(s["question_id"], name) for name in names]
            writer.writerow([s["question_id"], s["user_input"], s["response"], s["reference"],
                             " ".join(map(str, s["retrieved_pages"])), s["answer_seconds"],
                             *[round(done[k], 4) if k in done else "" for k in keys],
                             " | ".join(f"{k[1]}: {errors[k]}" for k in keys if k in errors)])
    summary = {"run": run, "updated": datetime.now().isoformat(timespec="seconds"),
               "complete": all((s["question_id"], n) in done for s in samples for n in names),
               "scores": summarize(samples, names, done)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    return summary


def print_report(summary: dict, run_dir: Path) -> None:
    names = summary["run"]["metrics"]
    print(f"\n{'group':<14}" + "".join(f"{n:>22}" for n in names))
    for group, data in summary["scores"].items():
        cells = []
        for name in names:
            m = data[name]
            cells.append("-" if m["mean"] is None else f"{m['mean']:.3f} ({m['scored']}/{data['questions']})")
        print(f"{group:<14}" + "".join(f"{c:>22}" for c in cells))
    print("(mean score, questions scored / questions)")
    missing = sorted({q for n in names for q in summary["scores"]["all"][n]["missing"]})
    if missing:
        print(f"\nNot scored: {', '.join(missing)}")
        print(f"Try again with:  python ragas_eval.py --resume {run_dir.relative_to(config.ROOT)}")
    print(f"\nSaved in {run_dir}")


# ---------- main ----------

def new_run(args) -> tuple[Path, dict, list[dict]]:
    dataset = json.loads((config.ROOT / "evaluation_dataset.json").read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[:args.limit]
    check_judge()
    run_dir = config.EVAL_RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    run = {"judge_model": config.JUDGE_MODEL, "judge_reasoning": config.JUDGE_REASONING,
           "generator_model": config.LLM_MODEL, "embedding_model": config.EMBED_MODEL,
           "eval_embedding_model": config.EVAL_EMBED_MODEL, "top_k": config.TOP_K,
           "index_version": config.INDEX_VERSION, "ragas_version": version("ragas"),
           "metrics": args.metrics or METRICS, "created": datetime.now().isoformat(timespec="seconds"),
           "samples_from": str(args.samples) if args.samples else "generated"}
    (run_dir / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    if args.samples:
        samples = reuse_samples(dataset, args.samples)
        write_jsonl(run_dir / "samples.jsonl", samples)
    else:
        samples = collect_samples(dataset, run_dir / "samples.jsonl")
    return run_dir, run, samples


def resumed_run(args) -> tuple[Path, dict, list[dict]]:
    run_dir = args.resume.resolve()
    if not (run_dir / "run.json").exists():
        sys.exit(f"{run_dir} is not an evaluation run folder.")
    if args.limit or args.metrics or args.samples:
        sys.exit("--resume continues a run as it was started; don't combine it with other options.")
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    if run.get("judge_model") != config.JUDGE_MODEL:
        sys.exit(f"This run was graded by {run.get('judge_model')}, but the judge is now "
                 f"{config.JUDGE_MODEL}. Scores from two judges can't be mixed; start a new run.")
    samples = read_jsonl(run_dir / "samples.jsonl")
    if not samples:
        sys.exit(f"{run_dir} has no saved answers; start a new run instead.")
    check_judge()
    return run_dir, run, samples


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--metrics", type=lambda s: [m.strip() for m in s.split(",")],
                        help=f"comma-separated subset of: {', '.join(METRICS)}")
    parser.add_argument("--samples", type=Path, help="samples.jsonl from an earlier run to re-score")
    parser.add_argument("--resume", type=Path, help="run folder to continue")
    args = parser.parse_args()
    if args.metrics and set(args.metrics) - set(METRICS):
        parser.error(f"unknown metric; choose from {', '.join(METRICS)}")

    run_dir, run, samples = resumed_run(args) if args.resume else new_run(args)
    print(f"Judge: {run['judge_model']} (Ollama)   Run: {run_dir}")

    done, errors = load_scores(run_dir / "scores.jsonl")
    metrics = build_metrics(run["metrics"])
    start = time.perf_counter()
    try:
        asyncio.run(score(samples, metrics, done, errors, run_dir / "scores.jsonl"))
    except KeyboardInterrupt:
        print("\nStopped. Progress is saved.")
    print(f"Scoring time: {time.perf_counter() - start:.0f}s")
    print_report(save_results(run_dir, run, samples, done, errors), run_dir)


if __name__ == "__main__":
    main()
