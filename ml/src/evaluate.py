"""SageMaker Processing step 3: evaluate the candidate model and apply the release gate.

Writes <output-dir>/evaluation.json. The pipeline's ConditionStep reads
release_gate.passed from that file and only registers the model if it is 1.

Release criteria (ml/config/release_criteria.json, passed as arguments):
  * urgent_recall      >= min_urgent_recall   (missing an urgent message is the costliest error)
  * macro_f1           >= min_macro_f1        (all queues must work, not just the big ones)
  * test_rows          >= min_test_rows       (metrics must be computed on enough data)
  * no regression vs the currently Approved model of more than max_regression
    on urgent_recall and macro_f1 (fail closed if the baseline cannot be read)
"""
import argparse
import json
import os
import tarfile

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

URGENT = "URGENT_CLINICAL"


def compute_metrics(y_true, y_pred, labels):
    per_class_recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    urgent_idx = labels.index(URGENT)
    return {
        "test_rows": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "urgent_recall": round(float(per_class_recall[urgent_idx]), 4),
        "urgent_precision": round(float(per_class_precision[urgent_idx]), 4),
        "per_class_recall": {l: round(float(r), 4) for l, r in zip(labels, per_class_recall)},
        "labels": list(labels),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def evaluate_gate(metrics, criteria, baseline=None, baseline_error=None):
    """Pure function: decide whether a candidate may be registered.

    baseline: metrics dict of the currently Approved model, or None if there is none.
    baseline_error: set when the registry could not be read; the gate then fails closed.
    """
    checks = [
        {"name": "urgent_recall", "value": metrics["urgent_recall"],
         "threshold": criteria["min_urgent_recall"], "operator": ">=",
         "passed": metrics["urgent_recall"] >= criteria["min_urgent_recall"]},
        {"name": "macro_f1", "value": metrics["macro_f1"],
         "threshold": criteria["min_macro_f1"], "operator": ">=",
         "passed": metrics["macro_f1"] >= criteria["min_macro_f1"]},
        {"name": "test_rows", "value": metrics["test_rows"],
         "threshold": criteria["min_test_rows"], "operator": ">=",
         "passed": metrics["test_rows"] >= criteria["min_test_rows"]},
    ]

    tolerance = criteria["max_regression"]
    if baseline_error:
        checks.append({"name": "no_regression_vs_approved", "passed": False,
                       "detail": "Baseline lookup failed (fail closed): {}".format(baseline_error)})
    elif baseline is None:
        checks.append({"name": "no_regression_vs_approved", "passed": True,
                       "detail": "No approved model yet; first candidate"})
    else:
        for metric in ("urgent_recall", "macro_f1"):
            floor = round(baseline[metric] - tolerance, 4)
            checks.append({"name": "no_regression_" + metric, "value": metrics[metric],
                           "threshold": floor, "operator": ">=", "baseline": baseline[metric],
                           "passed": metrics[metric] >= floor})

    passed = all(c["passed"] for c in checks)
    return {"passed": 1 if passed else 0, "decision": "REGISTER" if passed else "REJECT",
            "failed_checks": [c["name"] for c in checks if not c["passed"]], "checks": checks}


def load_model(model_dir):
    tar_path = os.path.join(model_dir, "model.tar.gz")
    if os.path.exists(tar_path):
        with tarfile.open(tar_path) as tar:
            tar.extractall(path=model_dir)
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def fetch_approved_baseline(model_package_group, region=None):
    """Return (baseline_metrics_or_None, error_or_None) for the latest Approved model."""
    if not model_package_group:
        return None, None
    try:
        import boto3

        sm = boto3.client("sagemaker", region_name=region)
        s3 = boto3.client("s3", region_name=region)
        packages = sm.list_model_packages(
            ModelPackageGroupName=model_package_group, ModelApprovalStatus="Approved",
            SortBy="CreationTime", SortOrder="Descending", MaxResults=1,
        )["ModelPackageSummaryList"]
        if not packages:
            return None, None
        desc = sm.describe_model_package(ModelPackageName=packages[0]["ModelPackageArn"])
        uri = desc["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"]
        bucket, key = uri.replace("s3://", "", 1).split("/", 1)
        report = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        return report["metrics"], None
    except Exception as exc:  # noqa: BLE001 - any failure must fail the gate closed
        return None, "{}: {}".format(type(exc).__name__, exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/opt/ml/processing/model")
    parser.add_argument("--test-dir", default="/opt/ml/processing/test")
    parser.add_argument("--output-dir", default="/opt/ml/processing/evaluation")
    parser.add_argument("--min-urgent-recall", type=float, default=0.95)
    parser.add_argument("--min-macro-f1", type=float, default=0.85)
    parser.add_argument("--min-test-rows", type=int, default=200)
    parser.add_argument("--max-regression", type=float, default=0.02)
    parser.add_argument("--model-package-group", default="")
    parser.add_argument("--region", default=os.environ.get("AWS_REGION"))
    args = parser.parse_args()

    model = load_model(args.model_dir)
    test_df = pd.read_csv(os.path.join(args.test_dir, "data.csv"))
    labels = list(model.classes_)
    if URGENT not in labels:
        raise ValueError("Model does not predict the {} class".format(URGENT))

    y_pred = model.predict(test_df["text"].astype(str))
    metrics = compute_metrics(test_df["label"].astype(str).tolist(), list(y_pred), labels)
    criteria = {"min_urgent_recall": args.min_urgent_recall, "min_macro_f1": args.min_macro_f1,
                "min_test_rows": args.min_test_rows, "max_regression": args.max_regression}
    baseline, baseline_error = fetch_approved_baseline(args.model_package_group, args.region)
    gate = evaluate_gate(metrics, criteria, baseline, baseline_error)

    report = {
        "metrics": metrics,
        "criteria": criteria,
        "baseline_metrics": baseline,
        "release_gate": gate,
        # Shape understood by SageMaker Model Registry "Model quality" view.
        "multiclass_classification_metrics": {
            "accuracy": {"value": metrics["accuracy"]},
            "weighted_f1": {"value": metrics["macro_f1"]},
            "urgent_recall": {"value": metrics["urgent_recall"]},
        },
    }
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "evaluation.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({"message": "Evaluation complete", "metrics": {k: metrics[k] for k in
                      ("accuracy", "macro_f1", "urgent_recall", "urgent_precision")},
                      "gate": gate["decision"], "failed_checks": gate["failed_checks"]}))


if __name__ == "__main__":
    main()
