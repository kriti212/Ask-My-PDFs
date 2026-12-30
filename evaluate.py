"""Check retrieval, answers and speed on known questions.

python evaluate.py              full test
python evaluate.py --search     retrieval only (fast, no LLM)
"""
import json
import re
import sys
import time

import config
from generator import answer, warm_up
from ingest import build_index
from retriever import Retriever, reranker

sys.stdout.reconfigure(encoding="utf-8")
search_only = "--search" in sys.argv
questions = json.loads((config.ROOT / "eval_questions.json").read_text(encoding="utf-8"))
retriever = Retriever(build_index(config.DEFAULT_PDF.read_bytes()))
reranker()
retriever.search("warm up")
if not search_only:
    start = time.perf_counter()
    warm_up()
    print(f"LLM load: {time.perf_counter() - start:.1f}s")

found = candidates = answerable = correct = 0
times = []
for item in questions:
    chunks, timing = retriever.search(item["q"])
    pages = [c["page"] for c in chunks]
    print(f"\nQ: {item['q']}\n   pages {pages}  scores {[round(c['score'], 1) for c in chunks]}")
    if item["pages"]:
        answerable += 1
        hit = bool(set(pages) & set(item["pages"]))
        found += hit
        candidates += bool(set(timing["candidate_pages"]) & set(item["pages"]))
        if not hit:
            print(f"   MISSED, expected {item['pages']}; candidates {timing['candidate_pages']}")
    if search_only:
        times.append((timing["search"], timing["rerank"]))
        continue
    start, first, text = time.perf_counter(), None, ""
    for part in answer(item["q"], chunks):
        first = first or time.perf_counter() - start
        text += part
    total = time.perf_counter() - start
    ok = all(re.search(p, text, re.I) for p in item["expect"])
    correct += ok
    times.append((timing["search"], timing["rerank"], first or total, total))
    print(f"   {'PASS' if ok else 'FAIL'}: {text.strip()}\n   first word {first or total:.1f}s, done {total:.1f}s")

print(f"\nRight page among candidates: {candidates}/{answerable}")
print(f"Right page in top {config.TOP_K}: {found}/{answerable}")
if not search_only:
    print(f"Answers correct: {correct}/{len(questions)}")
names = ["search", "re-rank", "first word", "full answer"]
print("Average seconds: " + ", ".join(f"{n} {sum(t) / len(t):.2f}" for n, t in zip(names, zip(*times))))
