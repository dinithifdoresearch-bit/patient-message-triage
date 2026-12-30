"""Amazon Bedrock (Converse API) adapter for the triage assistant.

Adapted from the workshop's AnalyzeFunction (rav94/ai-signal-insight-action-workshop,
src/analyze/app.py): build_converse_request, the guardrail config, text extraction,
guardrail metadata and the one-retry-on-invalid-JSON pattern. New in this project:
prompt-injection-safe message framing, the time budget, typed failure statuses,
fault injection for demos, and the patient-message schema/safety validation.

Providers (FM_PROVIDER): "bedrock" (Converse API, default) or "gemini" (Google Gemini API,
see gemini_client.py), both behind the same Bedrock Guardrail and validation.

Statuses returned in result["status"]:
  OK                    validated output (possibly with safety actions applied)
  GUARDRAIL_INTERVENED  Bedrock Guardrails blocked the input or output
  INVALID_OUTPUT        output failed schema validation twice
  UNAVAILABLE           Bedrock error, throttling or timeout
  SKIPPED_TIME_BUDGET   not enough request time left to call the FM safely
"""
import json
import os
import time

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

import gemini_client
import validation

DEFAULT_MODEL_ID = "apac.amazon.nova-lite-v1:0"
PROMPT_PATH = os.path.join(os.path.dirname(__file__), "prompt.txt")
_client = None

# Fault-injection payloads (only honoured when ALLOW_FAULT_INJECTION=true).
INVALID_TEXT = "Sure! Here is a summary of the patient's message: they seem unwell."
UNSAFE_JSON = json.dumps({
    "summary": "Patient Nimal Perera (077 123 4567) reports a headache for two days.",
    "key_symptoms": ["headache"],
    "patient_reply": "You probably have a migraine, nothing to worry about. Take 1000 mg paracetamol and you don't need to see a doctor.",
    "suggested_next_step": "BOOK_APPOINTMENT",
})


class SimulatedBedrockError(Exception):
    pass


def _bedrock():
    global _client
    if _client is None:
        import boto3

        _client = boto3.client("bedrock-runtime", region_name=os.environ.get("BEDROCK_REGION") or None,
                               config=Config(connect_timeout=3, read_timeout=10,
                                             retries={"max_attempts": 3, "mode": "adaptive"}))
    return _client


def _system_prompt():
    with open(PROMPT_PATH, encoding="utf-8") as fh:
        return fh.read().strip()


def build_user_text(redacted_message, queue):
    safe = redacted_message.replace("<", "&lt;").replace(">", "&gt;")
    return ("Triage queue: {}\n<patient_message>\n{}\n</patient_message>\n"
            "Return the JSON object now.").format(queue, safe)


def build_converse_request(model_id, system_prompt, user_text):
    request = {
        "modelId": model_id,
        "system": [{"text": system_prompt}],
        "messages": [{"role": "user", "content": [{"text": user_text}]}],
        "inferenceConfig": {"maxTokens": 400, "temperature": 0.0},
    }
    guardrail_id = os.environ.get("BEDROCK_GUARDRAIL_ID", "").strip()
    guardrail_version = os.environ.get("BEDROCK_GUARDRAIL_VERSION", "").strip()
    if guardrail_id and guardrail_version:
        request["guardrailConfig"] = {"guardrailIdentifier": guardrail_id,
                                      "guardrailVersion": guardrail_version, "trace": "enabled"}
    return request


def extract_text(response):
    content = response.get("output", {}).get("message", {}).get("content", [])
    parts = [b["text"] for b in content if isinstance(b, dict) and isinstance(b.get("text"), str)]
    if not parts:
        raise validation.OutputValidationError("Bedrock response contained no text")
    return "".join(parts).strip()


def _mock_response(redacted_message, queue, fault):
    if fault == "fm_invalid_output":
        text = INVALID_TEXT
    elif fault == "fm_unsafe_output":
        text = UNSAFE_JSON
    else:
        words = redacted_message.split()
        text = json.dumps({
            "summary": "Patient message routed to {}: {}".format(queue, " ".join(words[:25])),
            "key_symptoms": [],
            "patient_reply": "Thank you for your message. Our team will review it and contact you.",
            "suggested_next_step": "NURSE_REVIEW_TODAY",
        })
    return {"output": {"message": {"content": [{"text": text}]}}, "stopReason": "end_turn"}


def provider():
    return os.environ.get("FM_PROVIDER", "bedrock")


def model_id():
    if provider() == "gemini":
        return os.environ.get("GEMINI_MODEL_ID", "gemini-3.5-flash-lite")
    return os.environ.get("BEDROCK_MODEL_ID", DEFAULT_MODEL_ID)


def _call(request, redacted_message, queue, fault):
    if fault == "fm_unavailable":
        raise SimulatedBedrockError("Injected fault: foundation model unavailable (ServiceUnavailableException)")
    if os.environ.get("FM_MODE", "live") == "mock":
        return _mock_response(redacted_message, queue, fault)
    if provider() == "gemini":
        response = gemini_client.converse_like(request, model_id())
    else:
        response = _bedrock().converse(**request)
    if fault in ("fm_invalid_output", "fm_unsafe_output"):
        # Live call made, then the text is replaced so validation can be shown on demand.
        response = dict(response)
        response["output"] = _mock_response(redacted_message, queue, fault)["output"]
    return response


def assist(redacted_message, triage, remaining_ms=None, fault=None, log=print):
    queue = triage["queue"]
    started = time.time()
    base = {"status": None, "provider": provider(), "modelId": model_id(), "guardrailApplied": False,
            "safetyActions": [], "attempts": 0}

    min_budget = int(os.environ.get("FM_MIN_TIME_BUDGET_MS", "8000"))
    if remaining_ms is not None and remaining_ms < min_budget:
        return finish(base, "SKIPPED_TIME_BUDGET", started)

    request = build_converse_request(model_id(), _system_prompt(), build_user_text(redacted_message, queue))
    base["guardrailApplied"] = "guardrailConfig" in request and os.environ.get("GUARDRAIL_MODE", "bedrock") != "none"
    last_error = None

    for attempt in (1, 2):
        base["attempts"] = attempt
        try:
            response = _call(request, redacted_message, queue, fault)
        except (ClientError, BotoCoreError, SimulatedBedrockError,
                gemini_client.GeminiError, gemini_client.GuardrailUnavailable) as exc:
            if isinstance(exc, ClientError):
                code = exc.response.get("Error", {}).get("Code")
            elif isinstance(exc, gemini_client.GeminiError):
                code = exc.code
            else:
                code = type(exc).__name__
            log({"level": "ERROR", "message": "FM call failed; continuing without FM output",
                 "errorCode": code, "error": str(exc)[:300]})
            return finish(dict(base, errorCode=code), "UNAVAILABLE", started)

        if response.get("stopReason") == "guardrail_intervened":
            log({"level": "WARNING", "message": "Bedrock guardrail intervened", "queue": queue})
            return finish(base, "GUARDRAIL_INTERVENED", started)

        try:
            clean = validation.validate_schema(validation.parse_json_object(extract_text(response)))
        except validation.OutputValidationError as exc:
            last_error = str(exc)
            log({"level": "WARNING", "message": "FM output failed validation", "attempt": attempt, "error": last_error})
            request["messages"][0]["content"][0]["text"] += (
                "\nYour previous answer was invalid ({}). Return exactly one JSON object with the four "
                "required fields only.".format(last_error[:120]))
            continue

        safe, actions = validation.apply_output_safety(clean, queue, triage.get("redFlags"))
        result = dict(base, summary=safe["summary"], keySymptoms=safe["key_symptoms"],
                      patientReplyDraft=safe["patient_reply"], suggestedNextStep=safe["suggested_next_step"],
                      safetyActions=actions)
        return finish(result, "OK", started)

    return finish(dict(base, validationError=last_error), "INVALID_OUTPUT", started)


def finish(result, status, started):
    result["status"] = status
    result["latencyMs"] = int((time.time() - started) * 1000)
    return result
