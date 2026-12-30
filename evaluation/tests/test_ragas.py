"""Tests for the parts of run_ragas that need no model."""
from evaluation import run_ragas as R


def sample(qid="Q001", answerable=True, response="x", refused=False, span=1.0):
    return {"question_id": qid, "question_type": R.type_of(qid), "answerable": answerable,
            "response": response, "refused": refused, "span_recall": span, "answer_seconds": 1.0}


def test_refusal_detection():
    assert R.refused("I couldn't find that in the brochure.")
    assert R.refused("I couldn\u2019t find that in the brochure.")
    assert not R.refused("The fee is ₹1000 (page 18).")
    assert not R.refused(None)


def test_metrics_per_question():
    assert R.todo_metrics(sample()) == R.METRICS
    assert R.todo_metrics(sample("Q047", answerable=False)) == R.UNANSWERABLE_METRICS
    assert R.todo_metrics(sample(response=None)) == []


def test_selection_covers_all_types():
    kinds = set(R.SELECTION.values())
    assert kinds == {"factual", "conceptual", "multi_hop", "unanswerable"}
    assert 15 <= len(R.SELECTION) <= 20


def test_summary_counts_failures_and_refusals():
    samples = [sample("Q001"), sample("Q007", response=None),
               sample("Q047", answerable=False, refused=True, span=None)]
    scores = {("Q001", m): {"value": 1.0} for m in R.METRICS}
    s = R.summarize(samples, scores)
    assert s["answerable"]["faithfulness"] == {"mean": 1.0, "median": 1.0, "n": 1, "failed": 1}
    assert s["answerable"]["generation_failed"] == 1
    assert s["unanswerable"]["refused"] == 1
    assert s["unanswerable"]["context_recall"] is None


def test_flags():
    samples = [sample("Q047", answerable=False, response="JAM is by IIT Kharagpur", span=None),
               sample("Q001", span=1.0)]
    scores = {("Q001", "context_recall"): {"value": 0.0}, ("Q001", "faithfulness"): {"value": 0.2}}
    issues = [f["issue"] for f in R.flags(samples, scores)]
    assert any("unanswerable question was answered" in i for i in issues)
    assert any("low faithfulness" in i for i in issues)
    assert any("disagree" in i for i in issues)
