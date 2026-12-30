"""Chunk size and overlap experiments (retrieval only; the production config is never changed).

python -m evaluation.run_chunking              all configurations
python -m evaluation.run_chunking --only C2    one configuration (plus nothing else)

Only chunk size and overlap change. Fixed: the PDF and its extracted text (cached), the dataset,
the BGE tokenizer and embedder, the BM25 implementation, the re-ranker, SEARCH_K / RERANK_K,
10 chunks ranked per question, top 3 sent to the LLM, and the relevance threshold.

For every configuration: chunk -> embed into a fresh FAISS index -> fresh BM25 (built when the
retriever loads) -> map ground-truth spans to the new chunks -> retrieve -> re-rank -> metrics.
Each configuration is run with the production retriever (hybrid) and with BM25 + re-ranker.

Output in evaluation/results/chunking/<time>/:
  chunking_results.csv   one row per configuration and retriever
  comparison.md          tables, paired comparison, recommendation and trade-offs
  quality.png, cost.png  metric comparison charts
  recommendation.json    the selected configuration (also copied to results/chunking/recommendation.json)
  <experiment>/<time>/   full per-question results, as written by run_retrieval
"""
import argparse
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime

import config
from evaluation import chunking, dataset, metrics, retrievers
from evaluation.relevance import THRESHOLD, RelevanceJudge
from evaluation.run_retrieval import JUDGED_FIELD, RESULTS_DIR, dataset_version, evaluate_question, save, summarize
from ingest import count_tokens
from retriever import reranker

CONFIGS = [  # id, chunker, chunk tokens, overlap tokens, note
    ("P1", "production", 350, 50, "production chunker as deployed (header not counted; reference only)"),
    ("C1", "strict", 350, 50, "baseline size, limit enforced"),
    ("C2", "strict", 250, 50, "smaller chunks"),
    ("C3", "strict", 500, 50, "larger chunks"),
    ("C4", "strict", 500, 100, "larger chunks, more overlap"),
]
RETRIEVERS = {"hybrid": "production", "bm25": "bm25_rerank"}
PRIMARY = "hybrid"                              # the recommendation is for the pipeline the app runs
DECISION_METRICS = ["recall@3", "mrr@10", "ndcg@3"]   # recall@3: facts that reach the LLM (TOP_K = 3)
SIGNIFICANCE, MIN_DIFF = 0.05, 0.02


def sign_test(a: list[float], b: list[float]) -> dict:
    """Paired two-sided exact sign test: questions where a beats b vs b beats a (ties dropped)."""
    wins = sum(x > y for x, y in zip(a, b))
    losses = sum(x < y for x, y in zip(a, b))
    n = wins + losses
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n)
    return {"wins": wins, "losses": losses, "ties": len(a) - n, "p": round(p, 4)}


def run_config(cid, chunker, size, overlap, note, els, records, judge, stamp, session) -> list[dict]:
    start = time.perf_counter()
    chunks = chunking.CHUNKERS[chunker](els, size, overlap)
    chunk_seconds = time.perf_counter() - start
    stats = chunking.chunk_stats(chunks, size)
    folder, index_times = chunking.build_index(f"{cid}-{chunker}-{size}-{overlap}", chunks)
    print(f"\n{cid} ({chunker} {size}/{overlap}): {stats['chunks']} chunks, embedded in "
          f"{index_times['embedding_seconds']}s, over limit: {stats['over_limit']['context']}")

    out = []
    for label, variant in RETRIEVERS.items():
        start = time.perf_counter()
        retriever = retrievers.make(variant, folder)          # loads FAISS and builds a fresh BM25
        load_seconds = time.perf_counter() - start
        retriever.search("warm up")
        contexts = list(dict.fromkeys(c[JUDGED_FIELD] for c in retriever.chunks))
        rows, details = [], {}
        for n, record in enumerate(records, 1):
            row, detail = evaluate_question(record, retriever, judge, contexts)
            row["llm_context_tokens"] = sum(count_tokens(retriever.chunks[d["chunk_id"]]["context"])
                                            for d in detail[:config.TOP_K])
            rows.append(row)
            details[record["question_id"]] = detail
            print(f"\r  {label}: {n}/{len(records)}", end="", flush=True)
        indexing = {"chunking_seconds": round(chunk_seconds, 2), **index_times,
                    "load_and_bm25_seconds": round(load_seconds, 2),
                    "total_seconds": round(chunk_seconds + index_times["embedding_seconds"]
                                           + index_times["faiss_seconds"] + load_seconds, 2)}
        run = {"experiment_id": f"{cid}_{label}", "description": f"{note}; retriever: {variant}",
               "timestamp": datetime.now().isoformat(timespec="seconds"),
               "configuration": {
                   "chunking": {"chunker": chunker, "chunk_tokens": size, "overlap_tokens": overlap,
                                "token_counter": f"{config.EMBED_MODEL} tokenizer", "index_folder": folder.name},
                   "retrieval": {"variant": variant, "first_stage": retrievers.VARIANTS[variant]["first_stage"],
                                 "search_k": config.SEARCH_K, "rerank_candidates": config.RERANK_K,
                                 "reranker": config.RERANK_MODEL, "llm_top_k": config.TOP_K},
                   "evaluation": {"k_values": list(metrics.KS), "relevance": judge.settings()}},
               "dataset_version": dataset_version(dataset.DATASET),
               "chunk_stats": stats, "indexing": indexing, "summary": summarize(rows)}
        run["summary"]["mean_llm_context_tokens"] = round(statistics.mean(r["llm_context_tokens"] for r in rows), 1)
        saved = save(run, rows, details, base=session)
        out.append({"id": cid, "retriever": label, "run": run, "rows": rows, "folder": saved})
        print()
    return out


def result_row(r: dict) -> dict:
    run, s = r["run"], r["run"]["summary"]
    m, st, lat = s["metrics"]["all answerable"], run["chunk_stats"], s["latency_ms"]
    return {"experiment": r["id"], "retriever": r["retriever"],
            "chunker": run["configuration"]["chunking"]["chunker"],
            "chunk_tokens": run["configuration"]["chunking"]["chunk_tokens"],
            "overlap_tokens": run["configuration"]["chunking"]["overlap_tokens"],
            **{k: v for k, v in m.items() if k != "questions"},
            "chunks": st["chunks"], "distinct_contexts": st["distinct_contexts"],
            "context_tokens_mean": st["context_tokens"]["mean"], "context_tokens_min": st["context_tokens"]["min"],
            "context_tokens_max": st["context_tokens"]["max"],
            "search_text_tokens_mean": st["search_text_tokens"]["mean"],
            "search_text_tokens_max": st["search_text_tokens"]["max"],
            "context_chars_mean": st["context_chars"]["mean"], "chunks_over_limit": st["over_limit"]["context"],
            "overlap_share": st["overlap"]["share_with_overlap"],
            "overlap_tokens_mean": st["overlap"]["mean_overlap_tokens_when_present"],
            "llm_context_tokens_mean": s["mean_llm_context_tokens"],
            "indexing_seconds": run["indexing"]["total_seconds"],
            "embedding_seconds": run["indexing"]["embedding_seconds"],
            "search_ms_mean": lat["search"]["mean"], "rerank_ms_mean": lat["rerank"]["mean"],
            "total_ms_mean": lat["total"]["mean"], "total_ms_p95": lat["total"]["p95"],
            "results": str(r["folder"].relative_to(config.ROOT))}


def recommend(results: list[dict]) -> dict:
    """Rule fixed before running:
    1. Candidates: strict configurations (limit enforced), primary retriever.
    2. Best = highest mean of DECISION_METRICS.
    3. Equivalent to the best: on every decision metric, mean difference < MIN_DIFF or a paired
       sign test p >= SIGNIFICANCE (a difference this dataset can't confirm).
    4. If the current size (C1, 350/50) is equivalent, keep it: changing needs evidence.
       Otherwise pick the equivalent configuration that sends the fewest tokens to the LLM.
    """
    cand = {r["id"]: r for r in results if r["retriever"] == PRIMARY and r["run"]["configuration"]["chunking"]["chunker"] == "strict"}

    def score(r):
        m = r["run"]["summary"]["metrics"]["all answerable"]
        return statistics.mean(m[k] for k in DECISION_METRICS)

    def per_q(r, k):
        return [x[k] for x in r["rows"] if x["answerable"]]

    best = max(cand.values(), key=score)
    comparisons, equivalent = {}, []
    for cid, r in cand.items():
        tests = {}
        for k in DECISION_METRICS:
            diff = statistics.mean(per_q(r, k)) - statistics.mean(per_q(best, k))
            tests[k] = {"diff_vs_best": round(diff, 4), **sign_test(per_q(r, k), per_q(best, k))}
        comparisons[cid] = tests
        if all(abs(t["diff_vs_best"]) < MIN_DIFF or t["p"] >= SIGNIFICANCE for t in tests.values()):
            equivalent.append(cid)
    if "C1" in equivalent:
        chosen, reason = "C1", "C1 is statistically equivalent to the best configuration, so the current size is kept."
    else:
        chosen = min(equivalent, key=lambda c: cand[c]["run"]["summary"]["mean_llm_context_tokens"])
        reason = (f"C1 is measurably worse than the best; {chosen} is the equivalent-to-best configuration "
                  "that sends the fewest tokens to the LLM.")
    pick = cand[chosen]["run"]["configuration"]["chunking"]
    return {"selected": chosen, "chunk_tokens": pick["chunk_tokens"], "overlap_tokens": pick["overlap_tokens"],
            "chunker": "strict (limit includes the section header)", "best_by_score": best["id"],
            "equivalent_to_best": sorted(equivalent), "reason": reason,
            "scores": {c: round(score(r), 4) for c, r in cand.items()},
            "paired_tests_vs_best": comparisons, "rule": recommend.__doc__.strip(),
            "status": "evaluation recommendation only; config.py is unchanged",
            "caveat": "Based on retrieval metrics only. Confirm with an end-to-end (RAGAS) evaluation before "
                      "changing production; this also needs INDEX_VERSION to be increased."}


# ---------- output ----------

def charts(rows: list[dict], folder) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface = "#191919", "#666666", "#e6e6e6", "#ffffff"
    series = {"hybrid": ("#257de0", "Production retriever (BGE + BM25, re-ranked)"),
              "bm25": ("#f47230", "BM25 + re-ranker")}
    ids = list(dict.fromkeys(r["experiment"] for r in rows))
    labels = {r["experiment"]: f"{r['experiment']}  {r['chunk_tokens']}/{r['overlap_tokens']}"
              + ("  (prod.)" if r["chunker"] == "production" else "") for r in rows}
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink, "axes.edgecolor": grid})

    def panels(metrics_, title, file, which, fmt, ncols=3):
        nrows = math.ceil(len(metrics_) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 0.45 * len(ids) * len(which) * nrows + 1.2),
                                 facecolor=surface, squeeze=False)
        height = 0.8 / len(which)
        for ax, (key, name, limit) in zip(axes.flat, metrics_):
            for s, label in enumerate(which):
                data = {r["experiment"]: r[key] for r in rows if r["retriever"] == label}
                ys = [i + (s - (len(which) - 1) / 2) * height for i in range(len(ids))]
                vals = [data[c] for c in ids]
                ax.barh(ys, vals, height=height - 0.06, color=series[label][0], zorder=2)
                for y, v in zip(ys, vals):
                    ax.text(v, y, " " + fmt(v), va="center", ha="left", fontsize=8, color=ink)
            ax.set_yticks(range(len(ids)), [labels[c] for c in ids])
            ax.invert_yaxis()
            ax.set_xlim(0, limit or max(r[key] for r in rows) * 1.25)
            ax.set_title(name, loc="left", fontsize=10, color=ink)
            ax.grid(axis="x", color=grid, zorder=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
        for ax in list(axes.flat)[len(metrics_):]:
            ax.axis("off")
        if len(which) > 1:
            handles = [plt.Rectangle((0, 0), 1, 1, color=series[w][0]) for w in which]
            fig.legend(handles, [series[w][1] for w in which], loc="upper right", ncol=len(which), frameon=False)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=ink)
        fig.tight_layout(rect=(0, 0, 1, 0.95 if len(which) == 1 else 0.96))
        fig.savefig(folder / file, dpi=150, facecolor=surface)
        plt.close(fig)

    three = lambda v: f"{v:.3f}"  # noqa: E731
    panels([("recall@1", "Recall@1", 1.15), ("recall@3", "Recall@3 (facts reaching the LLM)", 1.15),
            ("mrr@10", "MRR@10", 1.15), ("ndcg@3", "nDCG@3", 1.15), ("ndcg@10", "nDCG@10", 1.15),
            ("precision@1", "Precision@1", 1.15)],
           "Retrieval quality by chunk size / overlap (64 answerable questions)", "quality.png",
           list(RETRIEVERS), three)
    panels([("chunks", "Chunks in the index", None),
            ("llm_context_tokens_mean", "Tokens sent to the LLM (top 3, mean)", None),
            ("rerank_ms_mean", "Re-ranking latency, ms (mean)", None),
            ("indexing_seconds", "Indexing time, s", None)],
           "Cost by chunk size / overlap (production retriever)", "cost.png", [PRIMARY],
           lambda v: f"{v:,.0f}" if v >= 10 else f"{v:.1f}", ncols=2)


def markdown(rows: list[dict], rec: dict, primary_runs: dict) -> str:
    def table(header, body):
        lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in body])

    def f3(v):
        return f"{v:.3f}"

    q = [r for r in rows if r["retriever"] == PRIMARY]
    b = [r for r in rows if r["retriever"] == "bm25"]
    out = ["# Chunking experiments", "",
           "Retrieval only, 64 answerable questions (6 unanswerable excluded). Only chunk size and overlap "
           "change; tokenizer, embedder, BM25, re-ranker, candidate depth and Top-K are fixed.", "",
           "## Retrieval quality, production retriever (BGE + BM25, re-ranked)", "",
           table(["Exp", "Size/overlap", "P@1", "R@1", "R@3", "R@10", "MRR@10", "nDCG@3", "nDCG@10"],
                 [[r["experiment"], f"{r['chunk_tokens']}/{r['overlap_tokens']}", f3(r["precision@1"]),
                   f3(r["recall@1"]), f3(r["recall@3"]), f3(r["recall@10"]), f3(r["mrr@10"]), f3(r["ndcg@3"]),
                   f3(r["ndcg@10"])] for r in q]), "",
           "## Retrieval quality, BM25 + re-ranker", "",
           table(["Exp", "Size/overlap", "P@1", "R@1", "R@3", "MRR@10", "nDCG@3"],
                 [[r["experiment"], f"{r['chunk_tokens']}/{r['overlap_tokens']}", f3(r["precision@1"]),
                   f3(r["recall@1"]), f3(r["recall@3"]), f3(r["mrr@10"]), f3(r["ndcg@3"])] for r in b]), "",
           "## Chunks and cost (production retriever)", "",
           table(["Exp", "Chunks", "Context tokens mean (min-max)", "Over limit", "Prose boundaries with overlap",
                  "LLM tokens (top 3)", "Indexing s", "Re-rank ms", "Total ms (p95)"],
                 [[r["experiment"], r["chunks"], f"{r['context_tokens_mean']} ({r['context_tokens_min']}-{r['context_tokens_max']})",
                   r["chunks_over_limit"], f"{r['overlap_share']:.0%} (~{r['overlap_tokens_mean']} tok)",
                   r["llm_context_tokens_mean"], r["indexing_seconds"], r["rerank_ms_mean"],
                   f"{r['total_ms_mean']} ({r['total_ms_p95']})"] for r in q]), "",
           "## Paired comparison with the best configuration", "",
           f"Best by mean of {', '.join(DECISION_METRICS)}: **{rec['best_by_score']}**. Per question, "
           "wins/losses against it (ties omitted) and an exact sign test.", "",
           table(["Exp"] + [f"{k}: diff, W/L, p" for k in DECISION_METRICS],
                 [[c] + [f"{t['diff_vs_best']:+.3f}, {t['wins']}/{t['losses']}, {t['p']}" for t in tests.values()]
                  for c, tests in rec["paired_tests_vs_best"].items()]), "",
           "## Recommendation", "",
           f"**{rec['selected']}: {rec['chunk_tokens']} tokens, overlap {rec['overlap_tokens']}** "
           f"({rec['chunker']}). {rec['reason']}", "",
           f"Equivalent to the best: {', '.join(rec['equivalent_to_best'])}.", "",
           f"Rule: {rec['rule']}", "", f"Caveat: {rec['caveat']}", ""]
    return "\n".join(out)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated experiment IDs")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    args = parser.parse_args()
    chosen = [c for c in CONFIGS if not args.only or c[0] in args.only.split(",")]

    saved = (config.CHUNK_TOKENS, config.OVERLAP_TOKENS)
    records = dataset.load()
    judge = RelevanceJudge(threshold=args.threshold)
    els, extraction = chunking.elements()
    reranker()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    session = RESULTS_DIR / "chunking" / stamp
    session.mkdir(parents=True)

    results = []
    for cfg in chosen:
        results += run_config(*cfg, els, records, judge, stamp, session)
    assert (config.CHUNK_TOKENS, config.OVERLAP_TOKENS) == saved, "production config was changed"

    rows = [result_row(r) for r in results]
    with (session / "chunking_results.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    charts(rows, session)
    if len(chosen) == len(CONFIGS):
        rec = {"timestamp": datetime.now().isoformat(timespec="seconds"), **recommend(results),
               "extraction": extraction, "dataset_version": dataset_version(dataset.DATASET),
               "results": str(session.relative_to(config.ROOT))}
        (session / "recommendation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        (RESULTS_DIR / "chunking" / "recommendation.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        (session / "comparison.md").write_text(markdown(rows, rec, {}), encoding="utf-8")
        print(f"\nRecommendation: {rec['selected']} ({rec['chunk_tokens']}/{rec['overlap_tokens']}). {rec['reason']}")
    print(f"Saved in {session}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
