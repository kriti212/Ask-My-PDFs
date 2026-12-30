"""Does the cross-encoder re-ranker earn its cost? (retrieval only; production config unchanged)

python -m evaluation.run_reranker [--pool 20] [--repeats 3]

Fixed: the selected chunking (results/chunking/recommendation.json), the selected retrieval method
(hybrid RRF, results/retrieval_methods/recommendation.json), the dataset and the relevance threshold.

For each question one candidate pool is built: the top --pool chunks of the hybrid ranking. Both
configurations use exactly that pool:
  R1  no re-ranker: the pool in hybrid (RRF) order
  R2  the pool re-scored by config.RERANK_MODEL (same inputs as Retriever.search: question and
      chunk search_text), sorted by score
Both are de-duplicated by context, as the app does, and cut to the top 5.

Because the cross-encoder scores each (question, chunk) pair on its own, re-ranking only the first
10 or 15 candidates of the pool (production re-ranks 15) is read from the same scores; those
depths are timed separately. Re-ranking time is the median of --repeats runs per question.

Output in evaluation/results/reranker/<time>/: comparison.csv, per_question.csv, query_types.csv,
run.json, comparison.md, metrics.png, query_types.png, latency.png, recommendation.json (also copied
to results/reranker/recommendation.json).
"""
import argparse
import csv
import glob
import json
import statistics
import sys
import time
from datetime import datetime

import config
from evaluation import chunking, dataset, metrics, retrieval_methods as RM
from evaluation.relevance import THRESHOLD, RelevanceJudge
from evaluation.run_chunking import sign_test
from evaluation.run_retrieval import RESULTS_DIR, dataset_version, latency_stats
from evaluation.run_retrieval_methods import query_features
from retriever import Retriever, reranker

OUT_DIR = RESULTS_DIR / "reranker"
TOP = 5
KS = (1, 3, 5)
DEPTHS = (10, 15)                      # extra re-rank depths read from the same scores
METRICS = ["recall@5", "precision@5", "mrr@5", "ndcg@5", "recall@3", "precision@1"]
GAIN_METRICS = ["mrr@5", "ndcg@5", "precision@5", "recall@3"]
SIGNIFICANCE = 0.05


def rerank_order(pool: list[int], scores) -> list[int]:
    """Pool ids sorted by cross-encoder score, highest first (stable for ties, like Retriever.search)."""
    return [i for i, _ in sorted(zip(pool, scores), key=lambda x: -x[1])]


def evaluate(records, retriever, judge, pool_size, repeats):
    contexts = list(dict.fromkeys(c["context"] for c in retriever.chunks))
    model = reranker()
    rows = []
    for n, record in enumerate(records, 1):
        q = record["question"]
        ranked, t = retriever.ranking(q)
        pool = ranked[:pool_size]
        pairs = [(q, retriever.chunks[i]["search_text"]) for i in pool]
        times, scores = [], None
        for _ in range(repeats):
            start = time.perf_counter()
            scores = model.predict(pairs, show_progress_bar=False)
            times.append((time.perf_counter() - start) * 1000)
        depth_ms = {}
        for d in DEPTHS:
            start = time.perf_counter()
            model.predict(pairs[:d], show_progress_bar=False)
            depth_ms[d] = (time.perf_counter() - start) * 1000

        orders = {"R1": pool, "R2": rerank_order(pool, scores)}
        for d in DEPTHS:          # re-rank the first d candidates, keep the rest in RRF order after them
            orders[f"R2_top{d}"] = rerank_order(pool[:d], scores[:d]) + pool[d:]
        row = {"question_id": record["question_id"], "answerable": record["answerable"],
               "pool_chunks": len(pool), "pool_distinct_contexts": len(RM.dedup_contexts(retriever.chunks, pool)),
               "first_stage_ms": round(t["first_stage_ms"], 2), "rerank_ms": round(statistics.median(times), 1),
               **{f"rerank_top{d}_ms": round(v, 1) for d, v in depth_ms.items()},
               "top_score": round(float(max(scores)), 3) if len(pool) else None}
        if record["answerable"]:
            n_groups = len(record["evidence_groups"])
            n_rel = sum(judge.judge(record, c).relevant for c in contexts)
            pool_judged = [judge.judge(record, retriever.chunks[i]["context"])
                           for i in RM.dedup_contexts(retriever.chunks, pool)]
            row["candidate_recall@20"] = len(set().union(*[j.covers for j in pool_judged]) & set(range(n_groups))) / n_groups
            for name, order in orders.items():
                top = RM.dedup_contexts(retriever.chunks, order)[:TOP]
                judged = [judge.judge(record, retriever.chunks[i]["context"]) for i in top]
                m = metrics.all_metrics([j.relevant for j in judged], [j.covers for j in judged], n_groups, n_rel, KS)
                row.update({f"{name}_{k}": v for k, v in m.items()})
                row[f"{name}_first_relevant_rank"] = next((r for r, j in enumerate(judged, 1) if j.relevant), None)
                row[f"{name}_ids"] = " ".join(map(str, top))
        rows.append(row)
        print(f"\r{n}/{len(records)} questions", end="", flush=True)
    print()
    return rows


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def recommend(rows, summary, answer_seconds) -> dict:
    """Rule fixed before running:
    - Keep the re-ranker if, against R1 on the same pools, it improves at least one of MRR@5,
      nDCG@5, Precision@5 or Recall@3 (the top 3 go to the LLM) with a paired sign test
      p < SIGNIFICANCE, and does not reduce Recall@5 with p < SIGNIFICANCE.
    - Otherwise disable it: without a confirmed gain its latency is pure cost.
    Latency is reported against the measured time to answer a question, not used as a threshold.
    """
    ans = [r for r in rows if r["answerable"]]
    tests = {k: sign_test([r[f"R2_{k}"] for r in ans], [r[f"R1_{k}"] for r in ans]) for k in METRICS}
    gains = [k for k in GAIN_METRICS if tests[k]["p"] < SIGNIFICANCE and tests[k]["wins"] > tests[k]["losses"]]
    recall_loss = tests["recall@5"]["p"] < SIGNIFICANCE and tests["recall@5"]["losses"] > tests["recall@5"]["wins"]
    keep = bool(gains) and not recall_loss
    rerank_s = summary["R2"]["rerank_ms_mean"] / 1000
    return {"keep_reranker": keep, "significant_gains": gains, "significant_recall@5_loss": recall_loss,
            "paired_tests_R2_vs_R1": tests,
            "rerank_seconds_mean": round(rerank_s, 2),
            "answer_seconds_median_previous_run": answer_seconds,
            "rerank_share_of_answer_time": round(rerank_s / answer_seconds, 3) if answer_seconds else None,
            "rule": recommend.__doc__.strip(), "status": "evaluation recommendation only; config.py is unchanged"}


def answer_time() -> float | None:
    """Median seconds per answer (retrieval + generation) in the largest previous RAGAS run."""
    runs = [[json.loads(l)["answer_seconds"] for l in open(f, encoding="utf-8") if l.strip()]
            for f in glob.glob(str(config.ROOT / "eval_runs" / "*" / "samples.jsonl"))]
    runs = [r for r in runs if r]
    return round(statistics.median(max(runs, key=len)), 2) if runs else None


def charts(summary, groups, rows, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"R1": "#f47230", "R2": "#257de0"}
    names = {"R1": "R1 no re-ranker", "R2": "R2 re-ranker (top 20)"}
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink, "axes.edgecolor": grid})

    def style(ax):
        ax.grid(axis="x", color=grid, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    # metrics: one row per metric, two bars
    labels = METRICS
    fig, ax = plt.subplots(figsize=(8, 4.6))
    h = 0.38
    for s, c in enumerate(("R1", "R2")):
        vals = [summary[c][k] for k in labels]
        ys = [i + (s - 0.5) * h for i in range(len(labels))]
        ax.barh(ys, vals, height=h - 0.04, color=colors[c], zorder=2, label=names[c])
        for y, v in zip(ys, vals):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(labels)), [k.replace("precision", "Precision").replace("recall", "Recall")
                                       .replace("mrr", "MRR").replace("ndcg", "nDCG") for k in labels])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    style(ax)
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=2, frameon=False)
    fig.suptitle(f"Same candidate pools, with and without re-ranking ({summary['R1']['questions']} answerable questions)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(folder / "metrics.png", dpi=150)
    plt.close(fig)

    # query types: MRR@5 per group
    glabels = list(dict.fromkeys(g["group"] for g in groups))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(glabels) + 1.4))
    for s, c in enumerate(("R1", "R2")):
        vals = [next(g for g in groups if g["group"] == lab)[f"{c}_mrr@5"] for lab in glabels]
        ys = [i + (s - 0.5) * h for i in range(len(glabels))]
        ax.barh(ys, vals, height=h - 0.04, color=colors[c], zorder=2, label=names[c])
        for y, v in zip(ys, vals):
            ax.text(v, y, f" {v:.2f}", va="center", fontsize=8)
    ax.set_yticks(range(len(glabels)), glabels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    style(ax)
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=2, frameon=False)
    fig.suptitle("MRR@5 by question type", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(folder / "query_types.png", dpi=150)
    plt.close(fig)

    # latency
    items = [("Hybrid retrieval only (R1)", summary["R1"]["latency_ms_mean"]),
             ("Re-rank top 10", summary["R2_top10"]["rerank_ms_mean"]),
             ("Re-rank top 15 (production)", summary["R2_top15"]["rerank_ms_mean"]),
             ("Re-rank top 20 (R2)", summary["R2"]["rerank_ms_mean"]),
             ("Retrieval + re-rank top 20", summary["R2"]["latency_ms_mean"])]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh(range(len(items)), [v for _, v in items], color="#257de0", height=0.6, zorder=2)
    for y, (_, v) in enumerate(items):
        ax.text(v, y, f" {v:,.0f} ms", va="center", fontsize=8)
    ax.set_yticks(range(len(items)), [n for n, _ in items])
    ax.invert_yaxis()
    ax.set_xlim(0, max(v for _, v in items) * 1.25)
    style(ax)
    fig.suptitle("Latency per question, ms (mean)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(folder / "latency.png", dpi=150)
    plt.close(fig)


def markdown(run) -> str:
    s, rec, lat = run["summary"], run["recommendation"], run["latency_ms"]
    f = lambda v: "-" if v is None else f"{v:.3f}"
    lines = [f"# Re-ranker evaluation ({run['timestamp']})", "",
             f"Fixed: chunking {run['fixed']['chunking']}, retrieval {run['fixed']['retrieval']} "
             f"(RRF k={run['fixed']['rrf_k']}), pool {run['fixed']['pool']}, top {run['fixed']['final_top']}, "
             f"re-ranker {run['fixed']['reranker']}. Harness check (top-15 re-rank = production): {run['harness_check']}.", "",
             "| Config | " + " | ".join(METRICS) + " | cand. R@20 | rerank ms | end-to-end ms |",
             "|---" * (len(METRICS) + 4) + "|"]
    for c, row in s.items():
        lines.append(f"| {c} | " + " | ".join(f(row[k]) for k in METRICS)
                     + f" | {f(row['candidate_recall@20'])} | {row['rerank_ms_mean']:,.0f} | {row['latency_ms_mean']:,.0f} |")
    lines += ["", "## Paired sign tests, R2 vs R1", "", "| Metric | diff | wins | losses | p |", "|---|---|---|---|---|"]
    for k, t in rec["paired_tests_R2_vs_R1"].items():
        lines.append(f"| {k} | {s['R2'][k] - s['R1'][k]:+.4f} | {t['wins']} | {t['losses']} | {t['p']:.3f} |")
    lines += ["", "## By question type (MRR@5)", "", "| Group | R1 | R2 | gain | improved | worsened |", "|---|---|---|---|---|---|"]
    for g in run["query_types"]:
        lines.append(f"| {g['group']} | {f(g['R1_mrr@5'])} | {f(g['R2_mrr@5'])} | {g['mrr@5_gain']:+.3f} | {g['improved']} | {g['worsened']} |")
    ch = run["question_changes"]
    lines += ["", "## Questions that moved", ""] + [f"- {k}: {', '.join(v) or 'none'}" for k, v in ch.items()]
    lines += ["", "## Latency", "", f"- Re-rank top 20: median {lat['rerank_top20']['median']:,.0f} ms, "
              f"p95 {lat['rerank_top20']['p95']:,.0f} ms",
              f"- Answer time in the earlier RAGAS run (median): {rec['answer_seconds_median_previous_run']} s; "
              f"re-ranking is {rec['rerank_share_of_answer_time']:.0%} of it" if rec["rerank_share_of_answer_time"] else "",
              "", "## Recommendation", "", f"**Keep re-ranker: {rec['keep_reranker']}** "
              f"(significant gains: {', '.join(rec['significant_gains']) or 'none'}; "
              f"significant Recall@5 loss: {rec['significant_recall@5_loss']})", "", rec["rule"]]
    return "\n".join(lines) + "\n"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pool", type=int, default=20, help="candidate chunks per question")
    parser.add_argument("--repeats", type=int, default=3, help="timed re-ranking runs per question")
    parser.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    parser.add_argument("--out", help="output folder (default: a new timestamped one)")
    args = parser.parse_args()

    chunk_rec = json.loads((RESULTS_DIR / "chunking" / "recommendation.json").read_text(encoding="utf-8"))
    method_rec = json.loads((RESULTS_DIR / "retrieval_methods" / "recommendation.json").read_text(encoding="utf-8"))
    method = method_rec["selected"]
    records = dataset.load()
    records = records[:args.limit] if args.limit else records
    judge = RelevanceJudge(threshold=THRESHOLD)
    els, _ = chunking.elements()
    chunks = chunking.strict_chunks(els, chunk_rec["chunk_tokens"], chunk_rec["overlap_tokens"])
    folder, index_meta = RM.cached_index(chunks)
    retriever = RM.MethodRetriever(folder, method)
    reranker()
    retriever.search("warm up")

    # Harness check: re-ranking the first RERANK_K candidates must reproduce production's ranking.
    prod = Retriever(folder)
    check_qs = [r["question"] for r in records[:20]]
    same = 0
    for q in check_qs:
        ranked, _ = retriever.ranking(q)
        pool = ranked[:config.RERANK_K]
        scores = reranker().predict([(q, retriever.chunks[i]["search_text"]) for i in pool], show_progress_bar=False)
        mine = RM.dedup_contexts(retriever.chunks, rerank_order(pool, scores))[:TOP]
        same += [retriever.chunks[i]["context"] for i in mine] == [c["context"] for c in prod.search(q, top_k=TOP)[0]]
    print(f"harness check: re-ranking top {config.RERANK_K} reproduces Retriever.search on {same}/{len(check_qs)} questions")

    rows = evaluate(records, retriever, judge, args.pool, args.repeats)
    ans = [r for r in rows if r["answerable"]]
    configs = ["R1", "R2"] + [f"R2_top{d}" for d in DEPTHS]
    summary = {}
    for c in configs:
        rerank = (0 if c == "R1" else mean(r["rerank_ms"] for r in rows) if c == "R2"
                  else mean(r[f"rerank_{c.split('_')[1]}_ms"] for r in rows))
        first = mean(r["first_stage_ms"] for r in rows)
        summary[c] = {"config": c, "questions": len(ans), **{k: mean(r[f"{c}_{k}"] for r in ans) for k in METRICS + ["recall@1", "ndcg@3"]},
                      "candidate_recall@20": mean(r["candidate_recall@20"] for r in ans),
                      "first_stage_ms_mean": first, "rerank_ms_mean": rerank,
                      "latency_ms_mean": round(first + rerank, 1)}
    lat = {"first_stage": latency_stats([r["first_stage_ms"] for r in rows]),
           "rerank_top20": latency_stats([r["rerank_ms"] for r in rows]),
           "end_to_end_R1": latency_stats([r["first_stage_ms"] for r in rows]),
           "end_to_end_R2": latency_stats([r["first_stage_ms"] + r["rerank_ms"] for r in rows])}

    features = {r["question_id"]: query_features(r) for r in records if r["answerable"]}
    cuts = sorted(f["lexical_overlap"] for f in features.values())
    lo, hi = cuts[len(cuts) // 3], cuts[2 * len(cuts) // 3]
    defs = {f"Word overlap low (<{lo:.2f})": lambda f: f["lexical_overlap"] < lo,
            "Word overlap medium": lambda f: lo <= f["lexical_overlap"] < hi,
            f"Word overlap high (>={hi:.2f})": lambda f: f["lexical_overlap"] >= hi,
            "Has code or number": lambda f: f["has_code_or_number"],
            "No code or number": lambda f: not f["has_code_or_number"],
            "Multi-fact": lambda f: f["multi_fact"], "Single-fact": lambda f: not f["multi_fact"]}
    groups = []
    for label, test in defs.items():
        g = [r for r in ans if test(features[r["question_id"]])]
        if not g:
            continue
        entry = {"group": f"{label} (n={len(g)})", "questions": len(g)}
        for c in ("R1", "R2"):
            entry.update({f"{c}_{k}": mean(r[f"{c}_{k}"] for r in g) for k in ("mrr@5", "ndcg@5", "precision@5", "recall@5")})
        entry["mrr@5_gain"] = round(entry["R2_mrr@5"] - entry["R1_mrr@5"], 4)
        entry["improved"] = sum(r["R2_mrr@5"] > r["R1_mrr@5"] for r in g)
        entry["worsened"] = sum(r["R2_mrr@5"] < r["R1_mrr@5"] for r in g)
        groups.append(entry)

    rec = recommend(rows, summary, answer_time())
    moved = {"improved_mrr@5": [r["question_id"] for r in ans if r["R2_mrr@5"] > r["R1_mrr@5"]],
             "worsened_mrr@5": [r["question_id"] for r in ans if r["R2_mrr@5"] < r["R1_mrr@5"]],
             "lost_recall@5": [r["question_id"] for r in ans if r["R2_recall@5"] < r["R1_recall@5"]],
             "gained_recall@5": [r["question_id"] for r in ans if r["R2_recall@5"] > r["R1_recall@5"]]}

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = config.ROOT / args.out if args.out else OUT_DIR / stamp
    out.mkdir(parents=True)
    run = {"timestamp": datetime.now().isoformat(timespec="seconds"), "dataset_version": dataset_version(dataset.DATASET),
           "fixed": {"chunking": f"{chunk_rec['selected']} strict {chunk_rec['chunk_tokens']}/{chunk_rec['overlap_tokens']}",
                     "retrieval": method, "rrf_k": config.RRF_CONSTANT, "pool": args.pool, "final_top": TOP,
                     "reranker": config.RERANK_MODEL, "relevance": judge.settings(), "timing_repeats": args.repeats},
           "harness_check": f"{same}/{len(check_qs)}", "index": index_meta, "summary": summary, "latency_ms": lat,
           "query_types": groups, "question_changes": moved, "recommendation": rec}
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    for file, data in (("comparison.csv", list(summary.values())), ("query_types.csv", groups), ("per_question.csv", rows)):
        with (out / file).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            w.writeheader()
            w.writerows(data)
    full = {"timestamp": run["timestamp"], **rec, "results": str(out.relative_to(config.ROOT) if out.is_relative_to(config.ROOT) else out)}
    (out / "recommendation.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    if not args.limit:
        (OUT_DIR / "recommendation.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    (out / "comparison.md").write_text(markdown(run), encoding="utf-8")
    charts(summary, groups, rows, out)
    print(f"keep re-ranker: {rec['keep_reranker']} (significant gains: {rec['significant_gains'] or 'none'})\nSaved in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
