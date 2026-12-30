"""Gemini provider path: Bedrock Guardrail applied standalone around a Gemini call."""
import io
import json
import urllib.error

import pytest

import fm_adapter
import gemini_client

TRIAGE = {"queue": "CLINICAL_ROUTINE", "redFlags": []}
GOOD = json.dumps({"summary": "Mild dry cough for a week, no fever.", "key_symptoms": ["dry cough"],
                   "patient_reply": "Thank you, a nurse will review your message within one working day.",
                   "suggested_next_step": "NURSE_REVIEW_TODAY"})


@pytest.fixture
def gemini_env(monkeypatch):
    monkeypatch.setenv("FM_PROVIDER", "gemini")
    monkeypatch.setenv("FM_MODE", "live")
    monkeypatch.setenv("GUARDRAIL_MODE", "bedrock")
    monkeypatch.setenv("BEDROCK_GUARDRAIL_ID", "gr-123")
    monkeypatch.setenv("BEDROCK_GUARDRAIL_VERSION", "1")
    calls = {"guardrail": [], "gemini": []}

    def fake_guardrail(text, source):
        calls["guardrail"].append(source)
        return calls.get("block_" + source, False), text.replace("Kamala", "{NAME}")

    def fake_generate(system, user, model, timeout=10):
        calls["gemini"].append(user)
        if "gemini_error" in calls:
            raise calls["gemini_error"]
        return calls.get("gemini_text", GOOD), calls.get("gemini_status", "ok")

    monkeypatch.setattr(gemini_client, "apply_guardrail", fake_guardrail)
    monkeypatch.setattr(gemini_client, "generate", fake_generate)
    return calls


def test_gemini_happy_path_with_guardrail_both_ways(gemini_env):
    out = fm_adapter.assist("mild dry cough for a week, Kamala here", TRIAGE)
    assert out["status"] == "OK" and out["provider"] == "gemini"
    assert gemini_env["guardrail"] == ["INPUT", "OUTPUT"]
    assert "Kamala" not in gemini_env["gemini"][0]  # guardrail-masked text is what Gemini receives


def test_input_blocked_by_guardrail_never_reaches_gemini(gemini_env):
    gemini_env["block_INPUT"] = True
    out = fm_adapter.assist("abusive text", TRIAGE)
    assert out["status"] == "GUARDRAIL_INTERVENED" and gemini_env["gemini"] == []


def test_output_blocked_by_guardrail(gemini_env):
    gemini_env["block_OUTPUT"] = True
    assert fm_adapter.assist("headache", TRIAGE)["status"] == "GUARDRAIL_INTERVENED"


def test_gemini_safety_block(gemini_env):
    gemini_env["gemini_text"], gemini_env["gemini_status"] = None, "safety_blocked"
    assert fm_adapter.assist("headache", TRIAGE)["status"] == "GUARDRAIL_INTERVENED"


def test_guardrail_unavailable_fails_closed(gemini_env, monkeypatch):
    def broken(text, source):
        raise gemini_client.GuardrailUnavailable("ThrottlingException")
    monkeypatch.setattr(gemini_client, "apply_guardrail", broken)
    out = fm_adapter.assist("headache", TRIAGE)
    assert out["status"] == "UNAVAILABLE" and gemini_env["gemini"] == []


def test_gemini_rate_limit_is_safe_failure(gemini_env):
    gemini_env["gemini_error"] = gemini_client.GeminiError("HTTP_429", "RESOURCE_EXHAUSTED")
    out = fm_adapter.assist("headache", TRIAGE)
    assert out["status"] == "UNAVAILABLE" and out["errorCode"] == "HTTP_429"


def test_has_block_detects_nested_blocked_action():
    assert gemini_client._has_block({"topicPolicy": {"topics": [{"name": "Diagnosis", "action": "BLOCKED"}]}})
    assert not gemini_client._has_block({"sensitiveInformationPolicy": {"piiEntities": [{"action": "ANONYMIZED"}]}})


def test_generate_parses_response_and_http_errors(monkeypatch):
    monkeypatch.setattr(gemini_client, "_key", lambda: "test-key")
    payload = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": GOOD}]}}]}
    monkeypatch.setattr(gemini_client.urllib.request, "urlopen",
                        lambda req, timeout: io.BytesIO(json.dumps(payload).encode()))
    text, status = gemini_client.generate("sys", "user", "gemini-test")
    assert status == "ok" and json.loads(text)["suggested_next_step"] == "NURSE_REVIEW_TODAY"

    def raise_429(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {}, io.BytesIO(b"quota"))
    monkeypatch.setattr(gemini_client.urllib.request, "urlopen", raise_429)
    with pytest.raises(gemini_client.GeminiError) as err:
        gemini_client.generate("sys", "user", "gemini-test")
    assert err.value.code == "HTTP_429"
