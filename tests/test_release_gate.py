"""Local test of the evaluation-based registration gate (no AWS needed).

The same evaluate_gate() function runs inside the SageMaker evaluation step.
"""
import json
import os

import evaluate
import train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "ml", "config", "release_criteria.json")) as fh:
    CRITERIA = {k: v for k, v in json.load(fh).items() if k != "rationale"}


def metrics_for(model, test_df):
    labels = list(model.classes_)
    return evaluate.compute_metrics(test_df["label"].tolist(), list(model.predict(test_df["text"])), labels)


def test_good_model_is_registered(trained_model, dataset_parts):
    metrics = metrics_for(trained_model, dataset_parts["test"])
    gate = evaluate.evaluate_gate(metrics, CRITERIA)
    assert gate["passed"] == 1 and gate["decision"] == "REGISTER"


def test_degraded_model_is_rejected(dataset_parts):
    bad = train.train(dataset_parts["train"], simulate_degraded=True)
    metrics = metrics_for(bad, dataset_parts["test"])
    gate = evaluate.evaluate_gate(metrics, CRITERIA)
    assert gate["passed"] == 0 and gate["decision"] == "REJECT"
    assert "macro_f1" in gate["failed_checks"]


def test_low_urgent_recall_is_rejected_even_if_macro_f1_is_high():
    metrics = {"urgent_recall": 0.90, "macro_f1": 0.97, "test_rows": 400}
    gate = evaluate.evaluate_gate(metrics, CRITERIA)
    assert gate["failed_checks"] == ["urgent_recall"]


def test_regression_against_approved_model_is_rejected():
    baseline = {"urgent_recall": 1.0, "macro_f1": 0.97}
    candidate = {"urgent_recall": 0.96, "macro_f1": 0.96, "test_rows": 400}  # passes absolute thresholds
    gate = evaluate.evaluate_gate(candidate, CRITERIA, baseline=baseline)
    assert gate["passed"] == 0
    assert "no_regression_urgent_recall" in gate["failed_checks"]


def test_baseline_lookup_failure_fails_closed():
    candidate = {"urgent_recall": 1.0, "macro_f1": 0.99, "test_rows": 400}
    gate = evaluate.evaluate_gate(candidate, CRITERIA, baseline_error="AccessDenied")
    assert gate["passed"] == 0 and gate["failed_checks"] == ["no_regression_vs_approved"]


def test_too_small_test_set_is_rejected():
    gate = evaluate.evaluate_gate({"urgent_recall": 1.0, "macro_f1": 1.0, "test_rows": 50}, CRITERIA)
    assert gate["failed_checks"] == ["test_rows"]
