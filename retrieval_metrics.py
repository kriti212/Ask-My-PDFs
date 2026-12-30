"""Average Precision@K and Recall@K of the retriever over evaluation_dataset.json.

python retrieval_metrics.py
"""
import json
import sys

import config
from ingest import build_index
from retriever import Retriever


def precision_at_k(
    retrieved_ids,
    relevant_ids
):
    retrieved = set(retrieved_ids)
    relevant = set(relevant_ids)

    if not retrieved:
        return 0.0

    return len(
        retrieved & relevant
    ) / len(retrieved)


def recall_at_k(
    retrieved_ids,
    relevant_ids
):
    retrieved = set(retrieved_ids)
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    return len(
        retrieved & relevant
    ) / len(relevant)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dataset = json.loads((config.ROOT / "evaluation_dataset.json").read_text(encoding="utf-8"))
    retriever = Retriever(build_index(config.DEFAULT_PDF.read_bytes()))

    precisions, recalls = [], []
    for item in dataset:
        relevant = item["relevant_chunk_ids"]
        # Questions the PDF cannot answer have no relevant chunks, so they are not scored.
        if not relevant:
            print(f"{item['question_id']:<4} skipped (no relevant chunks)")
            continue

        chunks, _ = retriever.search(item["question"], top_k=config.TOP_K)
        retrieved = [c["id"] for c in chunks]
        precisions.append(precision_at_k(retrieved, relevant))
        recalls.append(recall_at_k(retrieved, relevant))
        print(f"{item['question_id']:<4} precision {precisions[-1]:.2f}  recall {recalls[-1]:.2f}  "
              f"retrieved {retrieved}  relevant {relevant}")

    k = config.TOP_K
    print(f"\nQuestions scored: {len(precisions)} of {len(dataset)}")
    print(f"Average Precision@{k}: {sum(precisions) / len(precisions):.3f}")
    print(f"Average Recall@{k}:    {sum(recalls) / len(recalls):.3f}")


if __name__ == "__main__":
    main()
