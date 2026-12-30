"""Retrieval evaluation against the ground-truth dataset (no LLM, no RAGAS).

python -m evaluation.run_retrieval                         baseline (the production pipeline)
python -m evaluation.run_retrieval --experiment bm25_rerank
python -m evaluation.run_retrieval --threshold 0.8         stricter passage-to-chunk matching

Each run is saved in evaluation/results/<experiment>/<timestamp>/:
  run.json            experiment ID, timestamp, configuration, dataset version, metrics, latency
  per_question.csv    one row per question: metrics, counts, latency
  per_question.json   the same plus every retrieved chunk (page, hash, coverage, relevance)
and one summary row is appended to evaluation/results/experiments.csv.
"""
import argparse
import csv
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import config
from evaluation import dataset, metrics, retrievers
from evaluation.relevance import THRESHOLD, RelevanceJudge, chunk_hash
from ingest import build_index
from retriever import reranker

RESULTS_DIR = config.ROOT / "evaluation" / "results"
RETRIEVE_K = max(metrics.KS)       # rank this many chunks; production sends the top config.TOP_K to the LLM
JUDGED_FIELD = "context"           # the text the LLM receives for a chunk

EXPERIMENTS = {
    "baseline": {"variant": "production",
                 "description": "Production pipeline as the app runs it (Retriever.search)"},
    "bm25_rerank": {"variant": "bm25_rerank",
                    "description": "BM25 candidates only, then the production cross-encoder re-ranker"},
}


def dataset_version(path) -> dict:
    data = path.read_bytes()
    records = json.loads(data)
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest()[:12], "records": len(records),
            "answerable": sum(r["answerable"] for r in records)}


def configuration(experiment: str, retriever, folder, judge) -> dict:
    variant = retrievers.VARIANTS[EXPERIMENTS[experiment]["variant"]]
    contexts = {c[JUDGED_FIELD] for c in retriever.chunks}
    return {
        "chunking": {"method": "structure-aware (ingest.make_chunks): sections, paragraphs, table rows",
                     "chunk_tokens": config.CHUNK_TOKENS, "overlap_tokens": config.OVERLAP_TOKENS,
                     "overlap_unit": "whole trailing paragraphs, prose only",
                     "token_counter": f"{config.EMBED_MODEL} tokenizer", "index_version": config.INDEX_VERSION,
                     "index_folder": folder.name, "chunks": len(retriever.chunks),
                     "distinct_contexts": len(contexts)},
        "retrieval": {"variant": EXPERIMENTS[experiment]["variant"], "first_stage": variant["first_stage"],
                      "embedding_model": config.EMBED_MODEL if variant["uses_embeddings"] else None,
                      "search_k": config.SEARCH_K, "rerank_candidates": config.RERANK_K,
                      "rrf_constant": config.RRF_CONSTANT if variant["uses_embeddings"] else None,
                      "reranker": config.RERANK_MODEL if variant["reranker"] else None,
                      "dedup": "by context", "llm_top_k": config.TOP_K},
        "evaluation": {"k_values": list(metrics.KS), "retrieved_per_question": RETRIEVE_K,
                       "judged_text": f"chunk['{JUDGED_FIELD}']", "relevance": judge.settings()},
    }


def evaluate_question(record: dict, retriever, judge: RelevanceJudge, contexts: list[str]) -> dict:
    n_groups = len(record["evidence_groups"]) if record["answerable"] else 0
    # Distinct relevant chunks in the whole index, and which groups the index can support at all.
    in_index = [judge.judge(record, text) for text in contexts] if n_groups else []
    n_relevant = sum(j.relevant for j in in_index)
    reachable = set().union(*(j.covers for j in in_index)) if in_index else set()

    start = time.perf_counter()
    chunks, timing = retriever.search(record["question"], top_k=RETRIEVE_K)
    total = time.perf_counter() - start

    judged = [judge.judge(record, c[JUDGED_FIELD]) if n_groups else None for c in chunks]
    relevant = [bool(j and j.relevant) for j in judged]
    covers = [j.covers if j else set() for j in judged]
    row = {"question_id": record["question_id"], "question": record["question"],
           "answerable": record["answerable"], "evidence_groups": n_groups,
           **metrics.all_metrics(relevant, covers, n_groups, n_relevant),
           "retrieved": len(chunks), "relevant_in_index": n_relevant if n_groups else None,
           "groups_reachable": len(reachable) if n_groups else None,
           **{f"relevant_retrieved@{k}": sum(relevant[:k]) if n_groups else None for k in metrics.KS},
           "top_rerank_score": round(chunks[0]["score"], 3) if chunks else None,
           "search_ms": round(timing["search"] * 1000, 1), "rerank_ms": round(timing["rerank"] * 1000, 1),
           "total_ms": round(total * 1000, 1),
           "retrieved_pages": " ".join(str(c["page"]) for c in chunks)}
    detail = [{"rank": r, "chunk_id": c["id"], "page": c["page"], "kind": c["kind"],
               "chunk_hash": chunk_hash(c[JUDGED_FIELD]), "score": round(c["score"], 3),
               **({"relevant": j.relevant, "groups": sorted(j.covers), "coverage": j.coverage,
                   "judged_by": j.source} if j else {})}
              for r, (c, j) in enumerate(zip(chunks, judged), start=1)]
    return row, detail


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def latency_stats(values: list[float]) -> dict:
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    return {"mean": round(statistics.mean(values), 1), "median": round(statistics.median(values), 1),
            "p95": round(p95, 1), "max": round(max(values), 1)}


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    groups = {"all answerable": answerable,
              "single-fact (1 group)": [r for r in answerable if r["evidence_groups"] == 1],
              "multi-fact (2+ groups)": [r for r in answerable if r["evidence_groups"] > 1]}
    names = [f"{m}@{k}" for k in metrics.KS for m in ("precision", "recall", "mrr", "ndcg")]
    summary = {"metrics": {g: {"questions": len(items), **{n: mean(r[n] for r in items) for n in names}}
                           for g, items in groups.items()}}
    summary["counts"] = {
        "questions": len(rows), "answerable": len(answerable), "unanswerable": len(rows) - len(answerable),
        "mean_retrieved": mean(r["retrieved"] for r in rows),
        **{f"mean_relevant_retrieved@{k}": mean(r[f"relevant_retrieved@{k}"] for r in answerable)
           for k in metrics.KS},
        "mean_relevant_in_index": mean(r["relevant_in_index"] for r in answerable),
        "answerable_with_no_relevant_chunk": [r["question_id"] for r in answerable if not r["relevant_in_index"]],
        "answerable_with_unreachable_groups": [r["question_id"] for r in answerable
                                                if r["groups_reachable"] < r["evidence_groups"]],
        "questions_retrieving_fewer_than_k": [r["question_id"] for r in rows if r["retrieved"] < RETRIEVE_K]}
    summary["latency_ms"] = {name: latency_stats([r[f"{name}_ms"] for r in rows])
                             for name in ("search", "rerank", "total")}
    unanswerable = [r for r in rows if not r["answerable"]]
    summary["unanswerable"] = {
        "note": "Retrieval always returns chunks; no score threshold rejects unanswerable questions.",
        "mean_top_rerank_score": mean(r["top_rerank_score"] for r in unanswerable),
        "mean_top_rerank_score_answerable": mean(r["top_rerank_score"] for r in answerable)}
    return summary


def save(run: dict, rows: list[dict], details: dict, base=RESULTS_DIR) -> object:
    folder = base / run["experiment_id"] / run["timestamp"].replace(":", "").replace("-", "")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    with (folder / "per_question.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / "per_question.json").write_text(json.dumps(
        [{**r, "chunks": details[r["question_id"]]} for r in rows], indent=1, ensure_ascii=False),
        encoding="utf-8")

    m, lat = run["summary"]["metrics"]["all answerable"], run["summary"]["latency_ms"]
    line = {"experiment_id": run["experiment_id"], "timestamp": run["timestamp"],
            "dataset_sha256": run["dataset_version"]["sha256"], "variant": run["configuration"]["retrieval"]["variant"],
            "chunk_tokens": run["configuration"]["chunking"]["chunk_tokens"],
            "overlap_tokens": run["configuration"]["chunking"]["overlap_tokens"],
            "threshold": run["configuration"]["evaluation"]["relevance"]["threshold"],
            **{k: v for k, v in m.items() if k != "questions"},
            "search_ms_mean": lat["search"]["mean"], "rerank_ms_mean": lat["rerank"]["mean"],
            "total_ms_mean": lat["total"]["mean"], "results": str(folder.relative_to(config.ROOT))}
    index = RESULTS_DIR / "experiments.csv"
    new = not index.exists()
    with index.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(line))
        if new:
            writer.writeheader()
        writer.writerow(line)
    return folder


def print_report(run: dict, folder) -> None:
    s, c = run["summary"], run["configuration"]
    print(f"\n{run['experiment_id']}: {run['description']}")
    print(f"first stage: {c['retrieval']['first_stage']}; re-ranker: {c['retrieval']['reranker']}")
    print(f"dataset {run['dataset_version']['file']} ({run['dataset_version']['sha256']}), "
          f"{s['counts']['answerable']} answerable questions scored, {s['counts']['unanswerable']} unanswerable "
          f"reported separately; relevance threshold {c['evaluation']['relevance']['threshold']}")
    for group, m in s["metrics"].items():
        print(f"\n{group} ({m['questions']} questions)")
        print(f"{'K':>4}{'Precision':>12}{'Recall':>10}{'MRR':>8}{'nDCG':>8}")
        for k in metrics.KS:
            cells = [m[f"{n}@{k}"] for n in ("precision", "recall", "mrr", "ndcg")]
            print(f"{k:>4}" + "".join(f"{v:>{w}.3f}" for v, w in zip(cells, (12, 10, 8, 8))))
    n = s["counts"]
    print(f"\nchunks retrieved per question: {n['mean_retrieved']}  |  relevant chunks in index per question: "
          f"{n['mean_relevant_in_index']}  |  relevant retrieved @3: {n['mean_relevant_retrieved@3']}, "
          f"@10: {n['mean_relevant_retrieved@10']}")
    print(f"answerable with no relevant chunk in the index: {n['answerable_with_no_relevant_chunk'] or 'none'}")
    print("latency ms (mean / median / p95):  " + "  ".join(
        f"{k} {v['mean']}/{v['median']}/{v['p95']}" for k, v in s["latency_ms"].items()))
    u = s["unanswerable"]
    print(f"top re-rank score: unanswerable {u['mean_top_rerank_score']}, answerable {u['mean_top_rerank_score_answerable']}")
    print(f"\nSaved in {folder}")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="baseline")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="span coverage needed (0-1]")
    parser.add_argument("--dataset", default=str(dataset.DATASET))
    args = parser.parse_args()

    records = dataset.load(args.dataset)
    folder = build_index(config.DEFAULT_PDF.read_bytes())       # the production index, as the app uses it
    retriever = retrievers.make(EXPERIMENTS[args.experiment]["variant"], folder)
    judge = RelevanceJudge(threshold=args.threshold)
    embedding_check = retrievers.check_embeddings(retriever)
    reranker()
    retriever.search("warm up")                                 # load models before timing

    contexts = list(dict.fromkeys(c[JUDGED_FIELD] for c in retriever.chunks))
    rows, details = [], {}
    for n, record in enumerate(records, 1):
        row, detail = evaluate_question(record, retriever, judge, contexts)
        rows.append(row)
        details[record["question_id"]] = detail
        print(f"\r{n}/{len(records)} questions", end="", flush=True)

    run = {"experiment_id": args.experiment, "description": EXPERIMENTS[args.experiment]["description"],
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "configuration": configuration(args.experiment, retriever, folder, judge),
           "embedding_check": embedding_check,
           "dataset_version": dataset_version(Path(args.dataset)),
           "summary": summarize(rows)}
    print_report(run, save(run, rows, details))
    return 0


if __name__ == "__main__":
    sys.exit(main())
