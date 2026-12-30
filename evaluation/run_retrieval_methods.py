"""Compare BM25, dense and hybrid retrieval, before and after re-ranking (production config unchanged).

python -m evaluation.run_retrieval_methods [--rrf-k 60] [--rebuild] [--no-ablations]

Fixed: the chunking selected by the chunking experiment (results/chunking/recommendation.json), the
dataset and its labels, SEARCH_K (candidates per retriever), RERANK_K (candidates re-ranked), the
re-ranker, and the relevance threshold.

Two stages are scored separately:
  candidates  the first-stage ranking, before re-ranking: up to SEARCH_K chunks per retriever (hybrid
              fuses two such lists), de-duplicated by context, scored at K = 1, 3, 5, 10, 20
  final       Retriever.search(): the top RERANK_K candidates re-ranked by the cross-encoder and
              de-duplicated, scored at K = 1, 3, 5, 10 (Recall@20 does not exist: only 15 are re-ranked)

Side runs (ablations): dense without the BGE query prefix, and RRF k = 10, 30, 100.

Output in evaluation/results/retrieval_methods/<time>/: comparison.csv, per_question.csv,
query_types.csv, run.json, candidates.png, final.png, query_types.png, cost.png,
recommendation.json (also copied to results/retrieval_methods/recommendation.json).
"""
import argparse
import csv
import json
import re
import statistics
import sys
import time
from datetime import datetime

import config
from evaluation import chunking, dataset, metrics, retrieval_methods as RM
from evaluation.relevance import THRESHOLD, RelevanceJudge
from evaluation.run_chunking import sign_test
from evaluation.run_retrieval import RESULTS_DIR, dataset_version, latency_stats
from retriever import reranker, tokenize

OUT_DIR = RESULTS_DIR / "retrieval_methods"
CAND_KS, FINAL_KS = (1, 3, 5, 10, 20), (1, 3, 5, 10)
REPORT = ["recall@5", "recall@10", "recall@20", "precision@5", "mrr@5", "ndcg@5"]
DECISION = ["recall@5", "mrr@5", "ndcg@5"]
SIGNIFICANCE, MIN_DIFF = 0.05, 0.02
CODE = re.compile(r"\b[A-Z]{2}\d?\b|\b\d+(?:\.\d+)?\b")   # paper codes (DA, XE5) and numbers


def query_features(record: dict) -> dict:
    q = set(tokenize(record["question"]))
    s = set(tokenize(" ".join(record["relevant_spans"])))
    numbers = [m for m in CODE.findall(record["question"]) if m not in ("2027",)]
    return {"lexical_overlap": round(len(q & s) / len(q), 3) if q else 0.0,
            "has_code_or_number": bool(numbers), "multi_fact": len(record["evidence_groups"]) > 1}


def score(record, ids, retriever, judge, n_relevant, ks):
    n_groups = len(record["evidence_groups"])
    judged = [judge.judge(record, retriever.chunks[i]["context"]) for i in ids]
    out = metrics.all_metrics([j.relevant for j in judged], [j.covers for j in judged], n_groups, n_relevant, ks)
    first = next((r for r, j in enumerate(judged, 1) if j.relevant), None)
    return out, first


def run_method(name, method, folder, records, judge, contexts_rel, rrf_k=config.RRF_CONSTANT,
               prefix=config.QUERY_PREFIX):
    retriever = RM.MethodRetriever(folder, method, rrf_k=rrf_k, query_prefix=prefix)
    retriever.search("warm up")
    rows = []
    for n, record in enumerate(records, 1):
        ids, t = retriever.ranking(record["question"])
        cand = RM.dedup_contexts(retriever.chunks, ids)[:max(CAND_KS)]
        row = {"method": name, "question_id": record["question_id"], "answerable": record["answerable"],
               "candidates_raw": len(ids), "candidates_distinct": len(cand),
               "first_stage_ms": round(t["first_stage_ms"], 2),
               "query_embedding_ms": round(t.get("query_embedding_ms", 0), 2),
               "faiss_ms": round(t.get("faiss_ms", 0), 3), "bm25_ms": round(t.get("bm25_ms", 0), 3)}
        start = time.perf_counter()
        final, timing = retriever.search(record["question"], top_k=config.RERANK_K)
        row["final_total_ms"] = round((time.perf_counter() - start) * 1000, 1)
        row["rerank_ms"] = round(timing["rerank"] * 1000, 1)
        if record["answerable"]:
            n_rel = contexts_rel[record["question_id"]]
            c, c_first = score(record, cand, retriever, judge, n_rel, CAND_KS)
            f, f_first = score(record, [x["id"] for x in final], retriever, judge, n_rel, FINAL_KS)
            row.update({f"cand_{k}": v for k, v in c.items()})
            row.update({f"final_{k}": v for k, v in f.items()})
            row.update({"cand_first_relevant_rank": c_first, "final_first_relevant_rank": f_first})
        rows.append(row)
        print(f"\r  {name}: {n}/{len(records)}", end="", flush=True)
    print()
    return rows, retriever


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def summary_row(name, rows, stage):
    ans = [r for r in rows if r["answerable"]]
    ks = CAND_KS if stage == "candidates" else FINAL_KS
    prefix = "cand_" if stage == "candidates" else "final_"
    names = [f"{m}@{k}" for k in ks for m in ("precision", "recall", "mrr", "ndcg")]
    out = {"method": name, "stage": stage, "questions": len(ans),
           **{n: mean(r[prefix + n] for r in ans) for n in names}}
    if stage == "candidates":
        lat = latency_stats([r["first_stage_ms"] for r in rows])
        out.update({"latency_ms_mean": lat["mean"], "latency_ms_p95": lat["p95"],
                    "query_embedding_ms_mean": mean(r["query_embedding_ms"] for r in rows),
                    "distinct_candidates_mean": mean(r["candidates_distinct"] for r in rows)})
    else:
        lat = latency_stats([r["final_total_ms"] for r in rows])
        out.update({"latency_ms_mean": lat["mean"], "latency_ms_p95": lat["p95"],
                    "rerank_ms_mean": mean(r["rerank_ms"] for r in rows)})
    return out


def per_q(rows, key):
    return [r[key] for r in rows if r["answerable"]]


def recommend(main: dict) -> dict:
    """Rule fixed before running:
    1. Judge the final stage (after re-ranking), because the app always re-ranks.
    2. Best = highest mean of final recall@5, mrr@5, ndcg@5.
    3. Equivalent to the best: on each of those metrics, |difference| < MIN_DIFF or paired sign test
       p >= SIGNIFICANCE.
    4. Among equivalent methods, prefer the one whose candidate stage has the highest recall@20
       (what the re-ranker gets to see; protects against misses the dataset under-samples), unless
       it is within MIN_DIFF of a faster method, then prefer the fastest.
    """
    def final_score(name):
        return statistics.mean(mean(per_q(main[name], f"final_{k}")) for k in DECISION)

    best = max(main, key=final_score)
    tests, equivalent = {}, []
    for name, rows in main.items():
        t = {}
        for k in DECISION:
            a, b = per_q(rows, f"final_{k}"), per_q(main[best], f"final_{k}")
            t[k] = {"diff_vs_best": round(statistics.mean(a) - statistics.mean(b), 4), **sign_test(a, b)}
        tests[name] = t
        if all(abs(x["diff_vs_best"]) < MIN_DIFF or x["p"] >= SIGNIFICANCE for x in t.values()):
            equivalent.append(name)
    recall20 = {n: mean(per_q(main[n], "cand_recall@20")) for n in equivalent}
    latency = {n: mean(r["final_total_ms"] for r in main[n]) for n in equivalent}
    top = max(recall20.values())
    close = [n for n in equivalent if top - recall20[n] < MIN_DIFF]
    chosen = min(close, key=latency.get)
    return {"selected": chosen, "best_final_score": best, "equivalent_final_stage": equivalent,
            "candidate_recall@20": recall20, "final_latency_ms_mean": latency,
            "final_scores": {n: round(final_score(n), 4) for n in main},
            "paired_tests_vs_best": tests, "rule": recommend.__doc__.strip(),
            "status": "evaluation recommendation only; config.py is unchanged"}


# ---------- charts ----------

def charts(summary: list[dict], groups: list[dict], folder, main_names: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    colors = dict(zip(main_names, ["#f47230", "#257de0", "#00b894"]))   # validated slots, fixed per method
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink, "axes.edgecolor": grid})

    def bars(panels, rows_for, title, file, ncols=3, label_fmt=lambda v: f"{v:.3f}", xmax=1.15):
        nrows = -(-len(panels) // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.0 * nrows + 1.0), squeeze=False)
        for ax, (key, name) in zip(axes.flat, panels):
            vals = [rows_for(m)[key] for m in main_names]
            ax.barh(range(len(main_names)), vals, color=[colors[m] for m in main_names], height=0.62, zorder=2)
            for y, v in enumerate(vals):
                ax.text(v, y, " " + label_fmt(v), va="center", fontsize=8, color=ink)
            ax.set_yticks(range(len(main_names)), [RM.METHODS[m] for m in main_names])
            ax.invert_yaxis()
            ax.set_xlim(0, xmax if xmax else max(vals) * 1.3)
            ax.set_title(name, loc="left", fontsize=10)
            ax.grid(axis="x", color=grid, zorder=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
        for ax in list(axes.flat)[len(panels):]:
            ax.axis("off")
        fig.suptitle(title, x=0.01, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(folder / file, dpi=150)
        plt.close(fig)

    def pick(stage):
        return lambda m: next(r for r in summary if r["method"] == m and r["stage"] == stage)

    bars([(k, k.replace("@", "@")) for k in REPORT], pick("candidates"),
         "Candidate retrieval, before re-ranking (64 answerable questions)", "candidates.png")
    bars([(k, k) for k in ["recall@5", "recall@10", "precision@5", "mrr@5", "ndcg@5", "recall@1"]], pick("final"),
         "Final retrieval, after cross-encoder re-ranking of the top 15", "final.png")
    cost = {m: {"first": pick("candidates")(m)["latency_ms_mean"], "embed": pick("candidates")(m)["query_embedding_ms_mean"],
                "final": pick("final")(m)["latency_ms_mean"]} for m in main_names}
    bars([("first", "First-stage latency, ms (mean)"), ("embed", "Query embedding, ms (mean)"),
          ("final", "Total with re-ranking, ms (mean)")], lambda m: cost[m],
         "Latency per question", "cost.png", label_fmt=lambda v: f"{v:,.1f}", xmax=None)

    # query types: candidate-stage MRR@5 per group, one row per group, one bar per method
    labels = list(dict.fromkeys(g["group"] for g in groups if g["mrr@5"] is not None))   # skip empty groups
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.42 * len(labels) * len(main_names) / 2 + 1.4), sharey=True)
    for ax, (stage, title) in zip(axes, [("candidates", "Before re-ranking: MRR@5"), ("final", "After re-ranking: MRR@5")]):
        h = 0.8 / len(main_names)
        for s, m in enumerate(main_names):
            vals = [next(g for g in groups if g["group"] == lab and g["method"] == m and g["stage"] == stage)["mrr@5"]
                    for lab in labels]
            ys = [i + (s - 1) * h for i in range(len(labels))]
            ax.barh(ys, vals, height=h - 0.05, color=colors[m], zorder=2, label=RM.METHODS[m])
            for y, v in zip(ys, vals):
                ax.text(v, y, f" {v:.2f}", va="center", fontsize=7.5, color=ink)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlim(0, 1.15)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", color=grid, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()                      # shared y-axis: invert once
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Which questions each method handles (n per group in labels)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(folder / "query_types.png", dpi=150)
    plt.close(fig)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rrf-k", type=float, default=config.RRF_CONSTANT)
    parser.add_argument("--rebuild", action="store_true", help="rebuild the cached embeddings and FAISS index")
    parser.add_argument("--no-ablations", action="store_true")
    parser.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    parser.add_argument("--out", default=None, help="output folder (default: a new timestamped one)")
    args = parser.parse_args()

    selected = json.loads((RESULTS_DIR / "chunking" / "recommendation.json").read_text(encoding="utf-8"))
    records = dataset.load()[:args.limit] if args.limit else dataset.load()
    judge = RelevanceJudge(threshold=THRESHOLD)
    els, extraction = chunking.elements()
    start = time.perf_counter()
    chunks = chunking.strict_chunks(els, selected["chunk_tokens"], selected["overlap_tokens"])
    chunk_seconds = round(time.perf_counter() - start, 2)
    folder, index_meta = RM.cached_index(chunks, rebuild=args.rebuild)
    reranker()

    contexts = list(dict.fromkeys(c["context"] for c in chunks))
    contexts_rel = {r["question_id"]: sum(judge.judge(r, t).relevant for t in contexts)
                    for r in records if r["answerable"]}

    runs = {"bm25": ("bm25", {}), "dense": ("dense", {}), "hybrid": ("hybrid", {"rrf_k": args.rrf_k})}
    if not args.no_ablations:
        runs["dense_no_prefix"] = ("dense", {"prefix": ""})
        for k in (10, 30, 100):
            if k != args.rrf_k:
                runs[f"hybrid_k{k}"] = ("hybrid", {"rrf_k": k})
    all_rows, retriever = {}, None
    for name, (method, kwargs) in runs.items():
        all_rows[name], r = run_method(name, method, folder, records, judge, contexts_rel, **kwargs)
        retriever = retriever or r
    main_names = ["bm25", "dense", "hybrid"]
    main_rows = {n: all_rows[n] for n in main_names}

    summary = [summary_row(n, rows, stage) for n, rows in all_rows.items() for stage in ("candidates", "final")]
    features = {r["question_id"]: query_features(r) for r in records if r["answerable"]}
    cuts = sorted(f["lexical_overlap"] for f in features.values())
    lo, hi = cuts[len(cuts) // 3], cuts[2 * len(cuts) // 3]

    def bucket(f):
        return "low" if f["lexical_overlap"] < lo else "high" if f["lexical_overlap"] >= hi else "medium"

    group_defs = {
        f"Word overlap low (<{lo:.2f})": lambda f: bucket(f) == "low",
        f"Word overlap medium": lambda f: bucket(f) == "medium",
        f"Word overlap high (>={hi:.2f})": lambda f: bucket(f) == "high",
        "Has code or number": lambda f: f["has_code_or_number"],
        "No code or number": lambda f: not f["has_code_or_number"],
        "Multi-fact": lambda f: f["multi_fact"], "Single-fact": lambda f: not f["multi_fact"]}
    groups = []
    for label, test in group_defs.items():
        ids = {q for q, f in features.items() if test(f)}
        for n in main_names:
            for stage, prefix in (("candidates", "cand_"), ("final", "final_")):
                rows = [r for r in main_rows[n] if r["question_id"] in ids]
                groups.append({"group": f"{label} (n={len(ids)})", "method": n, "stage": stage, "questions": len(ids),
                               **{k: mean(r[prefix + k] for r in rows) for k in ("recall@5", "mrr@5", "ndcg@5")}})

    rec = recommend(main_rows)
    paired = {}
    for a, b in (("hybrid", "bm25"), ("hybrid", "dense"), ("bm25", "dense")):
        for stage in ("cand", "final"):
            for k in ("recall@5", "mrr@5"):
                paired[f"{a} vs {b}, {stage} {k}"] = sign_test(per_q(main_rows[a], f"{stage}_{k}"),
                                                               per_q(main_rows[b], f"{stage}_{k}"))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = OUT_DIR / stamp if not args.out else config.ROOT / args.out
    out.mkdir(parents=True)
    run = {"timestamp": datetime.now().isoformat(timespec="seconds"), "dataset_version": dataset_version(dataset.DATASET),
           "chunking": {"selected": selected["selected"], "chunk_tokens": selected["chunk_tokens"],
                        "overlap_tokens": selected["overlap_tokens"], "chunker": "strict", "chunks": len(chunks),
                        "chunking_seconds": chunk_seconds, **extraction},
           "fixed": {"search_k": config.SEARCH_K, "rerank_candidates": config.RERANK_K, "reranker": config.RERANK_MODEL,
                     "embedding_model": config.EMBED_MODEL, "rrf_k": args.rrf_k, "relevance": judge.settings()},
           "indexing": {**index_meta, "chunking_seconds": chunk_seconds},
           "bge_verification": RM.verify_bge(retriever), "memory": RM.memory(retriever),
           "lexical_overlap_terciles": [lo, hi], "summary": summary, "query_types": groups,
           "paired_sign_tests": paired, "recommendation": rec}
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    for file, rows in (("comparison.csv", summary), ("query_types.csv", groups),
                       ("per_question.csv", [r for rows in all_rows.values() for r in rows])):
        with (out / file).open("w", encoding="utf-8-sig", newline="") as f:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    rec_full = {"timestamp": run["timestamp"], **rec, "results": str(out.relative_to(config.ROOT))}
    (out / "recommendation.json").write_text(json.dumps(rec_full, indent=2), encoding="utf-8")
    if not args.limit:
        (OUT_DIR / "recommendation.json").write_text(json.dumps(rec_full, indent=2), encoding="utf-8")
    charts(summary, groups, out, main_names)
    print(f"\nRecommendation: {rec['selected']} (best final score: {rec['best_final_score']}; "
          f"equivalent: {rec['equivalent_final_stage']})\nSaved in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
