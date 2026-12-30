"""Call the deployed SageMaker triage model, with a fail-safe fallback.

If the endpoint is slow, throttled or down, the request does not fail: the
message goes to NEEDS_HUMAN_TRIAGE (or URGENT_CLINICAL if a red flag matched)
and is marked for human review.
"""
import json
import os
import time

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

import clinical_rules

_client = None


def _runtime():
    global _client
    if _client is None:
        import boto3

        _client = boto3.client("sagemaker-runtime", config=Config(
            connect_timeout=3, read_timeout=12, retries={"max_attempts": 2, "mode": "standard"}))
    return _client


class SimulatedDependencyError(Exception):
    """Raised by fault injection to imitate an unavailable dependency."""


def invoke_model(text, endpoint_name, fault=None):
    if fault == "ml_unavailable":
        raise SimulatedDependencyError("Injected fault: SageMaker endpoint unavailable")
    response = _runtime().invoke_endpoint(
        EndpointName=endpoint_name, ContentType="application/json", Accept="application/json",
        Body=json.dumps({"instances": [text]}))
    body = json.loads(response["Body"].read())
    prediction = body["predictions"][0]
    if prediction["label"] not in clinical_rules.QUEUES:
        raise ValueError("Model returned unknown label {}".format(prediction["label"]))
    return prediction, body.get("modelVersion", "unknown")


def classify(redacted_text, fault=None, log=print):
    endpoint = os.environ.get("SAGEMAKER_ENDPOINT_NAME", "patient-triage-endpoint")
    review_threshold = float(os.environ.get("REVIEW_CONFIDENCE_THRESHOLD", "0.60"))
    flags = clinical_rules.red_flags(redacted_text)
    started = time.time()

    try:
        prediction, model_version = invoke_model(redacted_text, endpoint, fault)
        label, confidence = prediction["label"], float(prediction["confidence"])
        result = {
            "queue": label, "modelLabel": label, "confidence": round(confidence, 4),
            "modelVersion": model_version, "source": "ml_model", "mlStatus": "OK",
            "redFlags": flags, "needsHumanReview": confidence < review_threshold,
        }
        if flags and label != "URGENT_CLINICAL":
            result.update({"queue": "URGENT_CLINICAL", "source": "ml_model+red_flag_override",
                           "needsHumanReview": True})
    except (ClientError, BotoCoreError, SimulatedDependencyError, ValueError, KeyError) as exc:
        log({"level": "ERROR", "message": "ML endpoint call failed; using fail-safe fallback",
             "errorType": type(exc).__name__, "error": str(exc)[:300]})
        result = {
            "queue": "URGENT_CLINICAL" if flags else clinical_rules.FALLBACK_QUEUE,
            "modelLabel": None, "confidence": None, "modelVersion": None,
            "source": "rule_fallback", "mlStatus": "UNAVAILABLE", "redFlags": flags,
            "needsHumanReview": True,
        }

    result["latencyMs"] = int((time.time() - started) * 1000)
    return result
