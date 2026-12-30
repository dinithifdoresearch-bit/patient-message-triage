"""POST /triage  -  authenticated (IAM SigV4) patient-message triage API.

Flow: validate input -> redact PII -> ML triage (SageMaker) -> clinical red-flag rules
      -> foundation-model assistant (Bedrock + Guardrails) -> output validation/safety
      -> response for staff. A failure of the ML model or the FM never blocks routing:
      the message is still queued (fail-safe) and flagged for human review.

The raw message is never logged, stored or sent to Bedrock; only the redacted text is.
"""
import json
import os
import uuid
from datetime import datetime, timezone

import clinical_rules
import fm_adapter
import ml_client
from redaction import redact

MAX_MESSAGE_CHARS = 2000
CHANNELS = {"portal", "app", "email", "sms"}
FAULTS = {"ml_unavailable", "fm_unavailable", "fm_invalid_output", "fm_unsafe_output"}


def log(entry):
    print(json.dumps(entry, default=str))


def respond(status, body):
    return {"statusCode": status, "headers": {"Content-Type": "application/json"}, "body": json.dumps(body)}


def parse_request(event):
    raw = event.get("body")
    if raw is None:
        raise ValueError("Request body is required")
    if event.get("isBase64Encoded"):
        import base64

        raw = base64.b64decode(raw).decode("utf-8")
    try:
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        raise ValueError("Request body must be valid JSON")
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("'message' is required and must be a non-empty string")
    if len(message) > MAX_MESSAGE_CHARS:
        raise ValueError("'message' must be at most {} characters".format(MAX_MESSAGE_CHARS))
    channel = payload.get("channel", "portal")
    if channel not in CHANNELS:
        raise ValueError("'channel' must be one of {}".format(sorted(CHANNELS)))
    return message.strip(), channel


def requested_fault(event):
    if os.environ.get("ALLOW_FAULT_INJECTION", "false").lower() != "true":
        return None
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}
    fault = headers.get("x-fault-injection")
    return fault if fault in FAULTS else None


def lambda_handler(event, context):
    request_id = (event.get("requestContext") or {}).get("requestId") or str(uuid.uuid4())
    caller = ((event.get("requestContext") or {}).get("identity") or {}).get("userArn")

    try:
        message, channel = parse_request(event)
    except ValueError as exc:
        log({"level": "WARNING", "message": "Invalid request", "requestId": request_id, "error": str(exc)})
        return respond(400, {"error": str(exc), "requestId": request_id})

    fault = requested_fault(event)
    redacted, entity_counts = redact(message)
    triage = ml_client.classify(redacted, fault=fault, log=log)

    remaining = context.get_remaining_time_in_millis() if context else None
    assistant = fm_adapter.assist(redacted, triage, remaining_ms=remaining, fault=fault, log=log)
    if assistant["status"] != "OK":
        # Deterministic fallback so staff always have a safe holding reply to review.
        assistant.update({"summary": None, "keySymptoms": [],
                          "patientReplyDraft": clinical_rules.safe_reply(triage["queue"], triage.get("redFlags")),
                          "suggestedNextStep": clinical_rules.NEXT_STEP_FOR_QUEUE[triage["queue"]],
                          "note": "Automatic summary unavailable; review the original message."})
        triage["needsHumanReview"] = True

    degraded = triage["mlStatus"] != "OK" or assistant["status"] != "OK"
    body = {
        "requestId": request_id,
        "processedAt": datetime.now(timezone.utc).isoformat(),
        "channel": channel,
        "degraded": degraded,
        "triage": triage,
        "privacy": {"redactionApplied": True, "entitiesRedacted": entity_counts},
        "assistant": assistant,
        # Patient replies are drafts: a staff member must approve before anything is sent.
        "humanApprovalRequired": True,
    }
    if fault:
        body["faultInjected"] = fault

    log({"level": "INFO", "message": "Triage completed", "requestId": request_id, "caller": caller,
         "channel": channel, "queue": triage["queue"], "source": triage["source"],
         "confidence": triage["confidence"], "modelVersion": triage["modelVersion"],
         "redFlags": triage["redFlags"], "mlStatus": triage["mlStatus"], "fmStatus": assistant["status"],
         "safetyActions": assistant.get("safetyActions"), "entitiesRedacted": entity_counts,
         "degraded": degraded, "faultInjected": fault})
    return respond(200, body)
