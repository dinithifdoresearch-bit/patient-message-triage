"""Google Gemini API provider, protected by the same Amazon Bedrock Guardrail.

Why this exists: on new AWS accounts Bedrock on-demand token quotas can start at
0 and cannot be raised by the account owner. FM_PROVIDER=gemini keeps the
architecture the same (managed FM behind validation and guardrails) while
calling Gemini's managed API instead.

Safety layers on this path:
  * the Bedrock Guardrail is applied *standalone* (ApplyGuardrail API) to the
    redacted input before it leaves AWS and to the model output before it is used;
    if the guardrail cannot be evaluated the call fails closed (no FM output);
  * Gemini's own safety settings block harmful content at MEDIUM and above;
  * the usual schema validation and output-safety checks in validation.py.

The API key is read from SSM Parameter Store (SecureString), never from code or env.
Only synthetic, already-redacted text is ever sent.
"""
import json
import os
import urllib.error
import urllib.request

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_api_key = None
_bedrock = None


class GeminiError(Exception):
    def __init__(self, code, message):
        self.code = code
        super().__init__("{}: {}".format(code, message))


class GuardrailUnavailable(Exception):
    pass


# ------------------------------------------------------------------ secrets
def _key():
    global _api_key
    if _api_key is None:
        import boto3

        name = os.environ.get("GEMINI_API_KEY_PARAMETER", "/patient-triage/gemini-api-key")
        _api_key = boto3.client("ssm").get_parameter(Name=name, WithDecryption=True)["Parameter"]["Value"]
    return _api_key


# ---------------------------------------------------------------- guardrail
def _bedrock_runtime():
    global _bedrock
    if _bedrock is None:
        import boto3
        from botocore.config import Config

        _bedrock = boto3.client("bedrock-runtime", config=Config(
            connect_timeout=3, read_timeout=8, retries={"max_attempts": 2, "mode": "standard"}))
    return _bedrock


def _has_block(node):
    if isinstance(node, dict):
        if node.get("action") == "BLOCKED":
            return True
        return any(_has_block(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_block(v) for v in node)
    return False


def apply_guardrail(text, source):
    """Return (blocked, text_to_use). Raises GuardrailUnavailable if it cannot be evaluated."""
    if os.environ.get("GUARDRAIL_MODE", "bedrock") == "none":
        return False, text
    guardrail_id = os.environ.get("BEDROCK_GUARDRAIL_ID", "")
    version = os.environ.get("BEDROCK_GUARDRAIL_VERSION", "")
    if not guardrail_id or not version:
        raise GuardrailUnavailable("Guardrail is not configured")
    try:
        resp = _bedrock_runtime().apply_guardrail(
            guardrailIdentifier=guardrail_id, guardrailVersion=version, source=source,
            content=[{"text": {"text": text}}])
    except Exception as exc:  # noqa: BLE001 - any failure means we cannot vouch for safety
        raise GuardrailUnavailable("{}: {}".format(type(exc).__name__, str(exc)[:200]))
    if resp.get("action") != "GUARDRAIL_INTERVENED":
        return False, text
    if _has_block(resp.get("assessments", [])):
        return True, None
    masked = "".join(o.get("text", "") for o in resp.get("outputs", [])) or text
    return False, masked  # anonymised only (e.g. a name was masked): safe to continue


# ------------------------------------------------------------------- gemini
def generate(system_prompt, user_text, model, timeout=10):
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        # Newer Gemini models may "think" first; thinking tokens count toward maxOutputTokens,
        # so leave headroom and drop any thought parts from the answer below.
        "generationConfig": {"temperature": 0, "maxOutputTokens": 2048, "responseMimeType": "application/json"},
        "safetySettings": [{"category": c, "threshold": "BLOCK_MEDIUM_AND_ABOVE"} for c in (
            "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")],
    }
    req = urllib.request.Request(
        API_URL.format(model=model), data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": _key()})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise GeminiError("HTTP_{}".format(exc.code), exc.read().decode("utf-8", "replace")[:200])
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise GeminiError("NETWORK", str(exc)[:200])

    if data.get("promptFeedback", {}).get("blockReason"):
        return None, "safety_blocked"
    candidates = data.get("candidates") or []
    if not candidates:
        raise GeminiError("EMPTY", "No candidates returned")
    if candidates[0].get("finishReason") in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
        return None, "safety_blocked"
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip(), "ok"


def converse_like(request, model):
    """Run guardrail(input) -> Gemini -> guardrail(output); return a Converse-shaped response."""
    system_prompt = request["system"][0]["text"]
    user_text = request["messages"][0]["content"][0]["text"]

    # Guard the patient's message (everything up to the closing tag). A retry adds our own
    # "your previous answer was invalid" instruction after it, which must not be judged as a prompt attack.
    head, sep, tail = user_text.partition("</patient_message>")
    blocked, head = apply_guardrail(head, "INPUT")
    user_text = head + sep + tail
    if blocked:
        return {"stopReason": "guardrail_intervened", "output": {"message": {"content": []}}}

    text, status = generate(system_prompt, user_text, model)
    if status == "safety_blocked":
        return {"stopReason": "guardrail_intervened", "output": {"message": {"content": []}}}

    blocked, text = apply_guardrail(text, "OUTPUT")
    if blocked:
        return {"stopReason": "guardrail_intervened", "output": {"message": {"content": []}}}
    return {"stopReason": "end_turn", "output": {"message": {"content": [{"text": text}]}}}
