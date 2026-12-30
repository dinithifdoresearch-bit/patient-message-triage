"""Run the same preprocess -> train -> evaluate -> gate steps locally, without AWS.

Used to demonstrate the release gate rejecting a model that fails the criteria:

    python ml/local_pipeline.py                         # good model  -> REGISTER
    python ml/local_pipeline.py --simulate-bad-model    # weak model  -> REJECT (exit code 1)
    python ml/local_pipeline.py --baseline-from ml/.local_run/good/evaluation.json --simulate-bad-model

Exit code is 0 when the gate passes and 1 when it rejects, mirroring the pipeline's FailStep.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "ml", "src")
sys.path.insert(0, SRC)

import pandas as pd  # noqa: E402

import evaluate  # noqa: E402
import preprocess  # noqa: E402
import train as train_mod  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join(ROOT, "data", "synthetic", "patient_messages.csv"))
    parser.add_argument("--simulate-bad-model", action="store_true")
    parser.add_argument("--baseline-from", help="evaluation.json of a previously approved model")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out = args.out or os.path.join(ROOT, "ml", ".local_run", "bad" if args.simulate_bad_model else "good")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(ROOT, "ml", "config", "release_criteria.json")) as fh:
        criteria = {k: v for k, v in json.load(fh).items() if k != "rationale"}

    print("[1/4] preprocess: redact PII and split")
    parts = preprocess.split(preprocess.prepare(pd.read_csv(args.data)), seed=42)
    print("      rows:", {k: len(v) for k, v in parts.items()})

    print("[2/4] train" + (" (SIMULATED DEGRADED MODEL)" if args.simulate_bad_model else ""))
    model = train_mod.train(parts["train"], simulate_degraded=args.simulate_bad_model)

    print("[3/4] evaluate on held-out test split")
    labels = list(model.classes_)
    y_pred = model.predict(parts["test"]["text"])
    metrics = evaluate.compute_metrics(parts["test"]["label"].tolist(), list(y_pred), labels)
    print("      urgent_recall={urgent_recall} macro_f1={macro_f1} accuracy={accuracy}".format(**metrics))

    baseline = None
    if args.baseline_from:
        with open(args.baseline_from) as fh:
            baseline = json.load(fh)["metrics"]

    print("[4/4] release gate")
    gate = evaluate.evaluate_gate(metrics, criteria, baseline)
    for check in gate["checks"]:
        mark = "PASS" if check["passed"] else "FAIL"
        detail = check.get("detail") or "{} {} {}".format(check.get("value"), check.get("operator"), check.get("threshold"))
        print("      [{}] {:<32} {}".format(mark, check["name"], detail))

    with open(os.path.join(out, "evaluation.json"), "w") as fh:
        json.dump({"metrics": metrics, "criteria": criteria, "release_gate": gate}, fh, indent=2)

    if gate["passed"]:
        print("\nDECISION: REGISTER -> model would be registered as PendingManualApproval")
        return 0
    print("\nDECISION: REJECT -> pipeline stops at FailStep; model is NOT registered. Failed: "
          + ", ".join(gate["failed_checks"]))
    return 1


if __name__ == "__main__":
    sys.exit(main())
