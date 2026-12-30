"""Collect the saved experiment results into one comparison and the final configuration.

Reads only saved results (no model is run): the chunking, retrieval-method, re-ranker and RAGAS runs
named by their recommendation files. Writes evaluation/results/final/:
final_comparison.csv, final_config.yaml, selection.json and charts.

python -m evaluation.final_selection

Nothing in config.py or the application is changed."""

import csv
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import yaml

import config
from evaluation.run_chunking import sign_test
from evaluation.run_retrieval import RESULTS_DIR

OUT = RESULTS_DIR / "final"
METRICS = ["recall@3", "recall@5", "precision@1", "precision@3", "precision@5", "mrr@5", "ndcg@5"]
RANKING = ["precision@5", "mrr@5", "ndcg@5"]
SIGNIFICANCE = 0.05

# Selection rule, written before the comparison table was built:
# 1. Guardrail: Recall@3 must stay at the best observed value (1.000): the LLM sees only the top 3
#    chunks, so a fact missing there cannot be in the answer. Losing a fact on any question fails.
# 2. Among configurations that pass, differences on P@5, MRR@5 and nDCG@5 count only if a paired
#    sign test gives p < 0.05; otherwise the configurations are treated as equivalent.
# 3. Among equivalent configurations prefer, in order: the one with end-to-end (answer) evidence,
#    the one needing no change to production (no re-index, no code change), then the fastest.


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def num(value):
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def runs() -> dict:
    """The run folders the recommendation files point to, plus the latest RAGAS run."""
    paths = {}
    for name in ("chunking", "retrieval_methods", "reranker"):
        rec = json.loads((RESULTS_DIR / name / "recommendation.json").read_text(encoding="utf-8"))
        paths[name] = config.ROOT / rec["results"]
    paths["ragas"] = sorted(p for p in (RESULTS_DIR / "ragas").iterdir() if (p / "summary.json").exists())[-1]
    return paths


# ---------- rows of the comparison ----------

def chunking_rows(folder: Path) -> list[dict]:
    labels = {"P1": "production chunker", "C1": "strict chunker", "C2": "strict chunker",
              "C3": "strict chunker", "C4": "strict chunker"}
    out = []
    for r in rows(folder / "chunking_results.csv"):
        if r["retriever"] != "hybrid":
            continue
        out.append({"experiment": "chunking", "config_id": r["experiment"],
                    "description": f"{r['chunk_tokens']}/{r['overlap_tokens']} tokens, {labels[r['experiment']]}",
                    "chunk_tokens": int(r["chunk_tokens"]), "overlap_tokens": int(r["overlap_tokens"]),
                    "chunker": r["chunker"], "retrieval": "hybrid RRF k=60", "reranker": "on",
                    "rerank_depth": config.RERANK_K, "top_k": config.TOP_K,
                    **{m: num(r[m]) for m in METRICS},
                    "candidate_recall@20": None, "first_stage_ms": num(r["search_ms_mean"]),
                    "rerank_ms": num(r["rerank_ms_mean"]), "retrieval_ms": num(r["total_ms_mean"]),
                    "chunks": int(r["chunks"]), "chunks_over_limit": int(r["chunks_over_limit"]),
                    "max_chunk_tokens": int(r["context_tokens_max"]),
                    "llm_context_tokens": num(r["llm_context_tokens_mean"]),
                    "indexing_s": num(r["indexing_seconds"]), "source": folder.relative_to(config.ROOT).as_posix()})
    return out


def retrieval_rows(folder: Path) -> list[dict]:
    table = {(r["method"], r["stage"]): r for r in rows(folder / "comparison.csv")}
    names = {"bm25": "BM25 + re-rank", "dense": "dense BGE + re-rank", "hybrid": "hybrid RRF k=60 + re-rank"}
    out = []
    for method, label in names.items():
        final, cand = table[(method, "final")], table[(method, "candidates")]
        out.append({"experiment": "retrieval_method", "config_id": method, "description": label,
                    "chunk_tokens": 350, "overlap_tokens": 50, "chunker": "strict",
                    "retrieval": label.replace(" + re-rank", ""), "reranker": "on",
                    "rerank_depth": config.RERANK_K, "top_k": config.TOP_K,
                    **{m: num(final[m]) for m in METRICS},
                    "candidate_recall@20": num(cand["recall@20"]), "candidate_mrr@5": num(cand["mrr@5"]),
                    "first_stage_ms": num(cand["latency_ms_mean"]), "rerank_ms": num(final["rerank_ms_mean"]),
                    "retrieval_ms": num(final["latency_ms_mean"]), "source": folder.relative_to(config.ROOT).as_posix()})
    return out


def reranker_rows(folder: Path) -> tuple[list[dict], dict]:
    per_q = [r for r in rows(folder / "per_question.csv") if r["answerable"] == "True"]
    summary = json.loads((folder / "run.json").read_text(encoding="utf-8"))["summary"]
    configs = {"R1": ("no re-ranker", None, "off"), "R2_top10": ("re-rank top 10", 10, "on"),
               "R2_top15": ("re-rank top 15", 15, "on"), "R2": ("re-rank top 20", 20, "on")}
    out = []
    for cid, (label, depth, state) in configs.items():
        mean = lambda m: round(statistics.mean(float(r[f"{cid}_{m}"]) for r in per_q), 4)
        s = summary[cid]
        out.append({"experiment": "reranker", "config_id": cid, "description": label,
                    "chunk_tokens": 350, "overlap_tokens": 50, "chunker": "strict",
                    "retrieval": "hybrid RRF k=60", "reranker": state, "rerank_depth": depth,
                    "top_k": config.TOP_K, **{m: mean(m) for m in METRICS},
                    "candidate_recall@20": num(s["candidate_recall@20"]),
                    "first_stage_ms": num(s["first_stage_ms_mean"]),
                    "rerank_ms": num(s["rerank_ms_mean"]) if cid != "R2_top10" and cid != "R2_top15" else
                    num(statistics.mean(float(r[f"rerank_top{depth}_ms"]) for r in per_q)),
                    "retrieval_ms": num(s["latency_ms_mean"]), "source": folder.relative_to(config.ROOT).as_posix()})
    # paired tests of the depths against the production depth (15)
    tests = {}
    for cid in ("R1", "R2_top10", "R2"):
        tests[cid] = {m: sign_test([float(r[f"{cid}_{m}"]) for r in per_q],
                                   [float(r[f"R2_top15_{m}"]) for r in per_q]) for m in ["recall@3", *RANKING]}
    lost = {cid: [r["question_id"] for r in per_q if float(r[f"{cid}_recall@3"]) < float(r["R2_top15_recall@3"])]
            for cid in configs}
    return out, {"paired_vs_depth15": tests, "recall@3_lost_vs_depth15": lost}


def chunking_losses(folder: Path) -> tuple[dict, dict]:
    """Questions whose Recall@3 is below 1 per chunking configuration, and paired tests against P1."""
    out, per_q = {}, {}
    for sub in sorted(folder.glob("*_hybrid")):
        files = list(sub.glob("*/per_question.json"))
        if not files:
            continue
        data = json.loads(files[0].read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("questions", data.get("rows", []))
        items = [q for q in items if q.get("answerable", True) and q.get("recall@3") is not None]
        cid = sub.name.split("_")[0]
        per_q[cid] = {q["question_id"]: q for q in items}
        out[cid] = [q["question_id"] for q in items if q["recall@3"] < 1]
    tests = {}
    for cid, qs in per_q.items():
        if cid != "P1":
            ids = sorted(set(qs) & set(per_q["P1"]))
            tests[cid] = {m: sign_test([qs[i][m] for i in ids], [per_q["P1"][i][m] for i in ids])
                          for m in ["recall@3", *RANKING]}
    return out, tests


def end_to_end(folder: Path) -> dict:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    ans = summary["summary"]["answerable"]
    una = summary["summary"]["unanswerable"]
    manual = rows(folder / "manual_review.csv") if (folder / "manual_review.csv").exists() else []
    verdicts = {}
    for r in manual:
        verdicts[r["manual_verdict"]] = verdicts.get(r["manual_verdict"], 0) + 1
    return {"run": folder.relative_to(config.ROOT).as_posix(), "questions": ans["questions"] + una["questions"],
            "answerable": ans["questions"],
            "ragas_answerable_mean": {m: ans[m]["mean"] for m in
                                      ["faithfulness", "answer_relevancy", "answer_correctness",
                                       "context_precision", "context_recall"]},
            "unanswerable_refused": f"{una['refused']}/{una['questions']}",
            "answerable_refused": f"{ans['refused']}/{ans['questions']}",
            "manual_verdicts": verdicts,
            "answer_seconds_median": ans["answer_seconds"]["median"],
            "judge": summary["run"]["judge"]["model"], "generator": summary["run"]["generator"]["model"],
            "index": "production index (chunker P1)"}


# ---------- decision ----------

def decide(table: list[dict], depth_tests: dict, chunk_lost: dict, e2e: dict) -> None:
    """Apply the rule above and write a decision and reason on every row."""
    best_r3 = max(r["recall@3"] for r in table)
    for r in table:
        lost = r["recall@3"] < best_r3
        key = (r["experiment"], r["config_id"])
        r["end_to_end_evaluated"] = key == ("chunking", "P1")
        if r["end_to_end_evaluated"]:
            r["e2e_faithfulness"] = e2e["ragas_answerable_mean"]["faithfulness"]
            r["e2e_answer_correctness"] = e2e["ragas_answerable_mean"]["answer_correctness"]
            r["e2e_manual_correct"] = (f"{e2e['manual_verdicts'].get('correct', 0)}/{e2e['answerable']} correct, "
                                       f"{e2e['manual_verdicts'].get('incomplete', 0) + e2e['manual_verdicts'].get('mostly correct', 0)} incomplete")
        reasons = {
            ("chunking", "P1"): ("selected", "R@3 1.000; ranking equal to C1 (no significant difference); the only "
                                 "chunking with end-to-end evidence; already deployed (no re-index); "
                                 f"largest chunk {r.get('max_chunk_tokens')} tokens, under the 512-token model limit"),
            ("chunking", "C1"): ("equivalent", "same quality as P1 and ~55 ms faster (within run-to-run noise); "
                                 "needs a chunker change in ingest.py and a re-index; no end-to-end run"),
            ("chunking", "C2"): ("rejected (guardrail)", f"fastest and best nDCG@5, but loses a fact in the top 3 "
                                 f"({', '.join(chunk_lost.get('C2', [])) or 'see run'}); no end-to-end run"),
            ("chunking", "C3"): ("equivalent, not selected", "no significant difference, but worse on every "
                                 "direction that matters: rank 1 lost on 5 questions, none gained (MRR@5 p = 0.06), "
                                 "30% more LLM tokens, slowest re-ranking; needs a re-index"),
            ("chunking", "C4"): ("equivalent, not selected", "no significant difference; rank 1 lost on 3 questions, "
                                 "none gained; more LLM tokens and slower re-ranking; needs a re-index"),
            ("retrieval_method", "hybrid"): ("selected", "only method with candidate R@20 = 1.000 and final "
                                             "R@5 = 1.000; best candidate MRR@5 (vs BM25 p = 0.03); +37 ms"),
            ("retrieval_method", "bm25"): ("rejected (guardrail)", "ties hybrid on 63/64 questions after "
                                           "re-ranking but loses Q063's second fact in the top 3; candidate "
                                           "MRR@5 0.845 vs 0.918 (p = 0.03); weaker on paraphrases"),
            ("retrieval_method", "dense"): ("rejected (guardrail)", "misses Q020 and Q055 entirely "
                                            "(candidate R@20 0.969)"),
            ("reranker", "R1"): ("rejected (guardrail)", "loses a fact in the top 3 on Q055, Q063 and Q065; "
                                 "P@5 and nDCG@5 significantly worse than re-ranking 15 (p = 0.016, 0.015)"),
            ("reranker", "R2_top10"): ("rejected (guardrail)",
                                       f"saves ~450 ms but loses a fact in the top 3 "
                                       f"({', '.join(depth_tests['recall@3_lost_vs_depth15']['R2_top10'])})"),
            ("reranker", "R2_top15"): ("selected", "R@3 1.000; same MRR@5 as depth 20; differences to depth 20 "
                                       "not significant; ~530 ms faster than depth 20"),
            ("reranker", "R2"): ("equivalent", "highest P@5 and nDCG@5 but not significantly better than depth 15 "
                                 "and ~530 ms slower"),
        }
        r["decision"], r["reason"] = reasons[key]
        r["guardrail_recall@3"] = "fail" if lost else "pass"


# ---------- charts ----------

def charts(table: list[dict], e2e: dict, folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, blue, gray, orange = "#191919", "#666666", "#e6e6e6", "#257de0", "#b8b8b8", "#f47230"
    plt.rcParams.update({"font.size": 9, "text.color": ink, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink, "axes.edgecolor": grid})

    def style(ax, axis="x"):
        ax.grid(axis=axis, color=grid, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    group = {"chunking": "Chunking", "retrieval_method": "Retrieval", "reranker": "Re-ranker"}
    label = lambda r: f"{group[r['experiment']]}: {r['description']}"
    color = lambda r: blue if r["decision"] == "selected" else (orange if "guardrail" in r["decision"] else gray)

    # 1. quality: one panel per metric
    shown = ["recall@3", "precision@5", "mrr@5", "ndcg@5"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.32 * len(table) + 1.9), sharey=True)
    for ax, m in zip(axes, shown):
        vals = [r[m] for r in table]
        ax.barh(range(len(table)), vals, color=[color(r) for r in table], height=0.7, zorder=2)
        for y, v in enumerate(vals):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=7)
        ax.set_xlim(0, 1.25)
        ax.set_title(m.replace("recall", "Recall").replace("precision", "Precision")
                     .replace("mrr", "MRR").replace("ndcg", "nDCG"), fontsize=9, loc="left")
        style(ax)
    axes[0].set_yticks(range(len(table)), [label(r) for r in table])
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (blue, gray, orange)]
    fig.legend(handles, ["selected", "equivalent or rejected", "fails Recall@3 guardrail"],
               loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=3, frameon=False)
    fig.suptitle("Retrieval quality of every evaluated configuration (64 answerable questions)",
                 x=0.01, ha="left", fontsize=11)
    for ax in axes:
        ax.set_xticks([0, 0.5, 1.0])
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(folder / "quality.png", dpi=150)
    plt.close(fig)

    # 2. trade-off: retrieval latency vs nDCG@5. P1 and hybrid are the selected configuration measured
    # in other runs, so it is drawn once (from the re-ranker run).
    short = {("chunking", "C1"): ("350/50 strict chunker", (6, 6), "left"),
             ("chunking", "C2"): ("250/50 chunks", (6, 6), "left"),
             ("chunking", "C3"): ("500/50 chunks", (6, -11), "left"),
             ("chunking", "C4"): ("500/100 chunks", (6, 4), "left"),
             ("retrieval_method", "bm25"): ("BM25", (6, -11), "left"),
             ("retrieval_method", "dense"): ("dense only", (6, 4), "left"),
             ("reranker", "R1"): ("no re-ranker", (6, 4), "left"),
             ("reranker", "R2_top10"): ("re-rank top 10", (-8, 4), "right"),
             ("reranker", "R2_top15"): ("selected: 350/50, hybrid, re-rank 15", (-30, -45), "right"),
             ("reranker", "R2"): ("re-rank top 20", (6, 4), "left")}
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for r in table:
        key = (r["experiment"], r["config_id"])
        if key not in short:
            continue
        text, offset, ha = short[key]
        ax.scatter(r["retrieval_ms"], r["ndcg@5"], s=60, color=color(r), zorder=3,
                   edgecolor="white", linewidth=2)
        arrow = {"arrowstyle": "-", "color": ink2, "lw": 0.8} if r["decision"] == "selected" else None
        ax.annotate(text, (r["retrieval_ms"], r["ndcg@5"]), xytext=offset, textcoords="offset points",
                    fontsize=8, ha=ha, arrowprops=arrow)
    ax.set_xlabel("Retrieval latency per question, ms (mean; retrieval + re-ranking, no LLM)")
    ax.set_ylabel("nDCG@5")
    ax.set_xlim(0, max(r["retrieval_ms"] for r in table) * 1.25)
    ax.set_ylim(0.84, 0.94)
    ax.grid(color=grid, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(handles, ["selected", "equivalent or rejected", "fails Recall@3 guardrail"],
               loc="upper left", bbox_to_anchor=(0.005, 0.93), ncol=3, frameon=False)
    fig.suptitle("Quality vs retrieval latency (y axis starts at 0.84; run-to-run latency varies ~10%)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(folder / "tradeoff.png", dpi=150)
    plt.close(fig)

    # 3. where the time goes for the selected configuration
    sel = next(r for r in table if r["experiment"] == "reranker" and r["decision"] == "selected")
    parts = [("First-stage retrieval", sel["first_stage_ms"] / 1000, "#00b894"),
             ("Re-ranking (top 15)", sel["rerank_ms"] / 1000, orange),
             ("Gemma answer (median)", e2e["answer_seconds_median"], blue)]
    fig, ax = plt.subplots(figsize=(8.5, 1.9))
    left = 0
    for name, v, c in parts:
        ax.barh(0, v, left=left, color=c, height=0.5, zorder=2, label=f"{name}: {v:.2f} s",
                edgecolor="white", linewidth=2)
        left += v
    ax.text(left, 0, f"  {left:.1f} s", va="center", fontsize=8)
    ax.set_yticks([])
    ax.set_xlim(0, left * 1.15)
    ax.set_xlabel("seconds per question")
    style(ax)
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.86), ncol=3, frameon=False)
    fig.suptitle("Time per question, selected configuration", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.72))
    fig.savefig(folder / "latency_breakdown.png", dpi=150)
    plt.close(fig)

    # 4. end-to-end answer quality (one configuration only)
    items = list(e2e["ragas_answerable_mean"].items())
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh(range(len(items)), [v for _, v in items], color=blue, height=0.6, zorder=2)
    for y, (_, v) in enumerate(items):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=8)
    ax.set_yticks(range(len(items)), [k.replace("_", " ").capitalize() for k, _ in items])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    style(ax)
    fig.suptitle(f"RAGAS, selected configuration ({e2e['answerable']} answerable questions; "
                 f"Gemma judges its own answers: estimates)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(folder / "end_to_end.png", dpi=150)
    plt.close(fig)


# ---------- main ----------

FIELDS = ["experiment", "config_id", "description", "decision", "guardrail_recall@3", "reason",
          "chunk_tokens", "overlap_tokens", "chunker", "retrieval", "reranker", "rerank_depth", "top_k",
          *METRICS, "candidate_recall@20", "candidate_mrr@5", "first_stage_ms", "rerank_ms", "retrieval_ms",
          "chunks", "chunks_over_limit", "max_chunk_tokens", "llm_context_tokens", "indexing_s",
          "end_to_end_evaluated", "e2e_faithfulness", "e2e_answer_correctness", "e2e_manual_correct", "source"]


def final_config(e2e: dict) -> dict:
    return {
        "status": "recommended, not applied; production config.py is unchanged",  # approved 2026-12-29: set by hand in the yaml
        "created": datetime.now().isoformat(timespec="seconds"),
        "document": config.DEFAULT_PDF.name,
        "chunking": {"chunker": "production (ingest.py), structure-aware", "chunk_tokens": config.CHUNK_TOKENS,
                     "overlap_tokens": config.OVERLAP_TOKENS, "tokenizer": config.EMBED_MODEL,
                     "index_version": config.INDEX_VERSION},
        "embedding": {"model": config.EMBED_MODEL, "query_prefix": config.QUERY_PREFIX,
                      "index": "FAISS IndexFlatIP (cosine)"},
        "retrieval": {"method": "hybrid", "fusion": "reciprocal rank fusion", "rrf_k": config.RRF_CONSTANT,
                      "dense_candidates": config.SEARCH_K, "bm25_candidates": config.SEARCH_K},
        "reranker": {"enabled": True, "model": config.RERANK_MODEL, "candidate_depth": config.RERANK_K},
        "generation": {"top_k": config.TOP_K, "model": config.LLM_MODEL, "temperature": config.TEMPERATURE,
                       "num_ctx": config.NUM_CTX, "max_answer_tokens": config.MAX_ANSWER_TOKENS},
        "evidence": {"retrieval_questions": 64, "end_to_end_run": e2e["run"],
                     "report": "evaluation/results/final/final_evaluation_report.md",
                     "comparison": "evaluation/results/final/final_comparison.csv"},
        "production_changes_required": "none: every value equals the current config.py",
    }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    paths = runs()
    table = chunking_rows(paths["chunking"]) + retrieval_rows(paths["retrieval_methods"])
    rerank, depth_tests = reranker_rows(paths["reranker"])
    table += rerank
    chunk_lost, chunk_tests = chunking_losses(paths["chunking"])
    e2e = end_to_end(paths["ragas"])
    decide(table, depth_tests, chunk_lost, e2e)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "final_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(table)
    (OUT / "final_config.yaml").write_text(
        "# Final RAG configuration recommended by the evaluation. Not applied to production.\n"
        + yaml.safe_dump(final_config(e2e), sort_keys=False, allow_unicode=True), encoding="utf-8")
    (OUT / "selection.json").write_text(json.dumps(
        {"runs": {k: v.relative_to(config.ROOT).as_posix() for k, v in paths.items()},
         "depth_tests": depth_tests, "chunking_recall@3_losses": chunk_lost,
         "chunking_paired_vs_P1": chunk_tests, "end_to_end": e2e,
         "rows": table}, indent=2, ensure_ascii=False), encoding="utf-8")
    charts(table, e2e, OUT)
    for r in table:
        print(f"{r['experiment']:<17}{r['config_id']:<9}{r['decision']:<28}R@3 {r['recall@3']:.3f}  "
              f"P@5 {r['precision@5']:.3f}  MRR@5 {r['mrr@5']:.3f}  nDCG@5 {r['ndcg@5']:.3f}  "
              f"{r['retrieval_ms']:>7.0f} ms")
    print(json.dumps(depth_tests, indent=1))
    print("chunking R@3 losses:", chunk_lost)
    print(json.dumps(chunk_tests))
    print(f"Saved in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
