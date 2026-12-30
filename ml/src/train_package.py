"""SageMaker Processing step 2: train the classifier and package it for serving.

Training runs in a Processing job (not a Training job) so the pipeline works on new
AWS accounts whose training-instance quotas start at 0. The output model.tar.gz has
the same layout SageMaker's own "repack" step produces:

    model.tar.gz
      model.joblib            trained TF-IDF + logistic regression pipeline
      model_metadata.json
      code/train.py           inference handlers (model_fn, input_fn, predict_fn, output_fn)

so it can be registered and served by the SageMaker scikit-learn container with
SAGEMAKER_PROGRAM=train.py and SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/model/code.
"""
import argparse
import json
import os
import shutil
import tarfile
import tempfile

import joblib
import pandas as pd

import train

HERE = os.path.dirname(os.path.abspath(__file__))


def build_artifact(train_df, out_dir, max_features, c_value, ngram_max, degraded):
    model = train.train(train_df, max_features, c_value, ngram_max, simulate_degraded=degraded)
    staging = tempfile.mkdtemp()
    joblib.dump(model, os.path.join(staging, train.MODEL_FILE))
    with open(os.path.join(staging, "model_metadata.json"), "w") as fh:
        json.dump({"algorithm": "tfidf+logistic_regression", "labels": list(model.classes_),
                   "hyperparameters": {"max_features": max_features, "c_value": c_value,
                                       "ngram_max": ngram_max, "simulate_degraded_model": degraded},
                   "trainRows": int(len(train_df))}, fh, indent=2)
    os.makedirs(os.path.join(staging, "code"))
    shutil.copy(os.path.join(HERE, "train.py"), os.path.join(staging, "code", "train.py"))

    os.makedirs(out_dir, exist_ok=True)
    tar_path = os.path.join(out_dir, "model.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        for name in os.listdir(staging):
            tar.add(os.path.join(staging, name), arcname=name)
    shutil.rmtree(staging)
    return model, tar_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default="/opt/ml/processing/train")
    parser.add_argument("--output-dir", default="/opt/ml/processing/model")
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--c-value", type=float, default=4.0)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--simulate-degraded-model", default="false")
    args = parser.parse_args()

    degraded = str(args.simulate_degraded_model).strip().lower() in {"1", "true", "yes", "on"}
    train_df = pd.read_csv(os.path.join(args.train_dir, "data.csv"))
    model, tar_path = build_artifact(train_df, args.output_dir, args.max_features, args.c_value,
                                     args.ngram_max, degraded)
    print(json.dumps({"message": "Training complete", "artifact": tar_path,
                      "labels": list(model.classes_), "degraded": degraded}))


if __name__ == "__main__":
    main()
