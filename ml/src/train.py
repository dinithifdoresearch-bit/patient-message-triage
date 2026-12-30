"""SageMaker Training step + inference handlers for the triage classifier.

Training : TF-IDF (word 1-2 grams) + class-balanced logistic regression.
Inference: model_fn / input_fn / predict_fn / output_fn are used by the
           SageMaker scikit-learn serving container.

Request : {"instances": ["redacted message text", ...]}
Response: {"modelVersion": "...", "predictions": [{"label", "confidence", "probabilities"}]}
"""
import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MODEL_FILE = "model.joblib"
MAX_INSTANCES = 16
MAX_TEXT_CHARS = 4000


# ----------------------------------------------------------------- training
def build_model(max_features=20000, c_value=4.0, ngram_max=2):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, ngram_max), max_features=max_features,
                                  sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(C=c_value, class_weight="balanced", max_iter=2000)),
    ])


def train(train_df, max_features=20000, c_value=4.0, ngram_max=2, simulate_degraded=False, seed=42):
    if simulate_degraded:
        # Deliberately weak model used to demonstrate the release gate rejecting it:
        # very little data, a tiny vocabulary and heavy regularisation.
        train_df = train_df.sample(frac=0.04, random_state=seed)
        max_features, c_value, ngram_max = 30, 0.05, 1
    model = build_model(max_features=max_features, c_value=c_value, ngram_max=ngram_max)
    model.fit(train_df["text"].astype(str), train_df["label"].astype(str))
    return model


def _str2bool(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--c-value", type=float, default=4.0)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--simulate-degraded-model", default="false")
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    args = parser.parse_args()

    train_df = pd.read_csv(os.path.join(args.train, "data.csv"))
    degraded = _str2bool(args.simulate_degraded_model)
    model = train(train_df, args.max_features, args.c_value, args.ngram_max, simulate_degraded=degraded)

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, MODEL_FILE))
    with open(os.path.join(args.model_dir, "model_metadata.json"), "w") as fh:
        json.dump({
            "algorithm": "tfidf+logistic_regression",
            "labels": list(model.classes_),
            "hyperparameters": {"max_features": args.max_features, "c_value": args.c_value,
                                "ngram_max": args.ngram_max, "simulate_degraded_model": degraded},
            "trainRows": int(len(train_df)),
        }, fh, indent=2)
    print(json.dumps({"message": "Training complete", "labels": list(model.classes_), "degraded": degraded}))


# ---------------------------------------------------------------- inference
def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, MODEL_FILE))


def input_fn(request_body, content_type="application/json"):
    if content_type != "application/json":
        raise ValueError("Unsupported content type: {}".format(content_type))
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")
    payload = json.loads(request_body)
    instances = payload.get("instances") if isinstance(payload, dict) else None
    if not isinstance(instances, list) or not instances:
        raise ValueError("'instances' must be a non-empty list of strings")
    if len(instances) > MAX_INSTANCES:
        raise ValueError("At most {} instances per request".format(MAX_INSTANCES))
    for item in instances:
        if not isinstance(item, str) or not item.strip() or len(item) > MAX_TEXT_CHARS:
            raise ValueError("Each instance must be a non-empty string of at most {} chars".format(MAX_TEXT_CHARS))
    return instances


def predict_fn(instances, model):
    probabilities = model.predict_proba(instances)
    labels = list(model.classes_)
    predictions = []
    for row in probabilities:
        best = int(row.argmax())
        predictions.append({
            "label": labels[best],
            "confidence": round(float(row[best]), 4),
            "probabilities": {label: round(float(p), 4) for label, p in zip(labels, row)},
        })
    return predictions


def output_fn(predictions, accept="application/json"):
    body = {
        # Set on the SageMaker Model by deploy/deploy_model.py so every response
        # says which registered model version produced it.
        "modelVersion": os.environ.get("MODEL_PACKAGE_VERSION", "unknown"),
        "modelPackageArn": os.environ.get("MODEL_PACKAGE_ARN", "unknown"),
        "predictions": predictions,
    }
    return json.dumps(body), "application/json"


if __name__ == "__main__":
    main()
