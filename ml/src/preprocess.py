"""SageMaker Processing step 1: redact PII and split the dataset.

Runs inside the SageMaker scikit-learn container (also runnable locally).
Input : <input-dir>/patient_messages.csv  (message_id, channel, message, label)
Output: <output-dir>/{train,validation,test}/data.csv  (text, label)
"""
import argparse
import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from redaction import redact

LABELS = ["URGENT_CLINICAL", "CLINICAL_ROUTINE", "PRESCRIPTION", "APPOINTMENT", "BILLING_ADMIN"]


def prepare(df):
    required = {"message", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Input data is missing columns: {}".format(sorted(missing)))

    df = df.dropna(subset=["message", "label"]).copy()
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError("Unknown labels in input data: {}".format(sorted(unknown)))

    # Train on redacted text: the API redacts before calling the model, so the
    # model must learn from the same representation it will see in production.
    df["text"] = df["message"].astype(str).map(lambda m: redact(m)[0])
    df = df.drop_duplicates(subset=["text", "label"])
    return df[["text", "label"]]


def split(df, seed):
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    validation, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    return {"train": train, "validation": validation, "test": test}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="/opt/ml/processing/input")
    parser.add_argument("--output-dir", default="/opt/ml/processing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    csv_files = [f for f in os.listdir(args.input_dir) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("No CSV file found in {}".format(args.input_dir))
    df = pd.concat([pd.read_csv(os.path.join(args.input_dir, f)) for f in csv_files], ignore_index=True)

    prepared = prepare(df)
    parts = split(prepared, args.seed)
    summary = {}
    for name, part in parts.items():
        out_dir = os.path.join(args.output_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        part.to_csv(os.path.join(out_dir, "data.csv"), index=False)
        summary[name] = {"rows": int(len(part)), "labels": part["label"].value_counts().to_dict()}

    print(json.dumps({"message": "Preprocessing complete", "splits": summary}))


if __name__ == "__main__":
    main()
