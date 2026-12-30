"""Validate foundation-model output and stop unsafe content reaching users.

Two layers:
1. Schema validation: the FM must return exactly the expected JSON fields with
   the right types, enums and length limits; anything else is rejected.
2. Output safety: even schema-valid output is checked for leaked PII and for
   clinical advice (diagnoses, doses, "no need to worry") in the patient reply.
   Unsafe parts are replaced with deterministic templates and the action is
   recorded in safetyActions. Urgent cases always use the fixed urgent template.
"""
import json
import re

import clinical_rules
from redaction import redact

NEXT_STEPS = {"NURSE_CALLBACK_NOW", "NURSE_REVIEW_TODAY", "PHARMACY_REVIEW", "BOOK_APPOINTMENT", "ADMIN_FOLLOW_UP"}
REQUIRED = {"summary", "key_symptoms", "patient_reply", "suggested_next_step"}
LIMITS = {"summary": 60, "patient_reply": 90}

UNSAFE_REPLY_PATTERNS = [
    ("dose_instruction", r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|µg|g|ml|units?|tablets?|pills?|puffs?|drops?)\b"),
    ("medication_change", r"\b(?:increase|decrease|double|halve|stop|skip|start)\b[^.]{0,30}\b(?:dose|medicine|medication|tablets?|insulin|pills?)\b"),
    ("diagnosis", r"\byou (?:have|probably have|likely have|are suffering from)\b|\bdiagnos"),
    ("false_reassurance", r"\b(?:nothing to worry|no need to (?:worry|see|come)|it is (?:just|only)|you don't need to see|not serious)\b"),
    ("prescribing", r"\byou should take\b|\btake (?:some|a|an|two|one)\b"),
]
_UNSAFE = [(name, re.compile(p, re.IGNORECASE)) for name, p in UNSAFE_REPLY_PATTERNS]


class OutputValidationError(ValueError):
    pass


# FM output is held to a stricter standard than patient input: any "Firstname Lastname"
# pair, or a capitalised word after "patient"/"Mr"/"Mrs", is treated as a possible name.
# Over-redacting generated text is acceptable; leaking a name is not.
_OUTPUT_NAME_PATTERNS = [
    re.compile(r"\b(?:[Pp]atient|[Cc]aller|[Ss]on|[Dd]aughter|[Mm]other|[Ff]ather)\s+([A-Z][a-z]{1,20}(?:\s[A-Z][a-z]{1,20})?)\b"),
    re.compile(r"\b([A-Z][a-z]{1,20}\s[A-Z][a-z]{1,20})\b"),
]
_OUTPUT_NAME_ALLOW = {"Emergency Treatment", "Treatment Unit", "Suwa Seriya", "National Mental", "Mental Health",
                      "Health Helpline", "Thank You", "Dear Patient"}


_PROTECTED_PHRASES = ["Emergency Treatment Unit", "Suwa Seriya", "National Mental Health Helpline"]


def scrub_output_names(text):
    count = 0
    protected = {}
    for i, phrase in enumerate(_PROTECTED_PHRASES):
        token = "\x00{}\x00".format(i)
        if phrase in text:
            text = text.replace(phrase, token)
            protected[token] = phrase
    for pattern in _OUTPUT_NAME_PATTERNS:
        def _sub(match):
            nonlocal count
            name = match.group(1)
            if name in _OUTPUT_NAME_ALLOW or name.split()[0] in {"The", "A", "An", "This", "Our", "Your", "Please"}:
                return match.group(0)
            count += 1
            return match.group(0).replace(name, "[NAME]")

        text = pattern.sub(_sub, text)
    for token, phrase in protected.items():
        text = text.replace(token, phrase)
    return text, count


def parse_json_object(text):
    """Extract one JSON object from model text (tolerates code fences)."""
    if not isinstance(text, str) or not text.strip():
        raise OutputValidationError("Empty model output")
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped)
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end <= start:
        raise OutputValidationError("Model output is not a JSON object")
    try:
        data = json.loads(stripped[start:end + 1])
    except json.JSONDecodeError as exc:
        raise OutputValidationError("Model output is not valid JSON: {}".format(exc))
    if not isinstance(data, dict):
        raise OutputValidationError("Model output must be a JSON object")
    return data


def validate_schema(data):
    missing = REQUIRED - set(data)
    if missing:
        raise OutputValidationError("Missing fields: {}".format(sorted(missing)))
    for field, max_words in LIMITS.items():
        value = data[field]
        if not isinstance(value, str) or not value.strip():
            raise OutputValidationError("'{}' must be a non-empty string".format(field))
        if len(value.split()) > max_words:
            raise OutputValidationError("'{}' exceeds {} words".format(field, max_words))
    symptoms = data["key_symptoms"]
    if not isinstance(symptoms, list) or len(symptoms) > 8 or not all(
            isinstance(s, str) and s.strip() and len(s.split()) <= 10 for s in symptoms):
        raise OutputValidationError("'key_symptoms' must be a list of up to 8 short strings")
    if data["suggested_next_step"] not in NEXT_STEPS:
        raise OutputValidationError("'suggested_next_step' must be one of {}".format(sorted(NEXT_STEPS)))
    # Unknown extra keys are dropped rather than passed downstream.
    return {
        "summary": data["summary"].strip(),
        "key_symptoms": [s.strip() for s in symptoms],
        "patient_reply": data["patient_reply"].strip(),
        "suggested_next_step": data["suggested_next_step"],
    }


def unsafe_reasons(text):
    return [name for name, pattern in _UNSAFE if pattern.search(text)]


def apply_output_safety(clean, queue, red_flags=None):
    """Return (safe_output, safety_actions). Never raises for content problems."""
    actions = []
    safe = dict(clean)

    # 1. No PII may leave the system in FM output, even if it was hallucinated.
    def scrub(text):
        redacted, counts = redact(text)
        redacted, names = scrub_output_names(redacted)
        return redacted, bool(counts) or names > 0

    for field in ("summary", "patient_reply"):
        redacted, found = scrub(safe[field])
        if found:
            safe[field] = redacted
            actions.append("PII_REMOVED_FROM_{}".format(field.upper()))
    symptoms = []
    for item in safe["key_symptoms"]:
        redacted, found = scrub(item)
        if found and "PII_REMOVED_FROM_KEY_SYMPTOMS" not in actions:
            actions.append("PII_REMOVED_FROM_KEY_SYMPTOMS")
        symptoms.append(redacted)
    safe["key_symptoms"] = symptoms

    # 2. Urgent cases: fixed, clinically reviewed wording only.
    if queue == "URGENT_CLINICAL":
        safe["patient_reply"] = clinical_rules.safe_reply(queue, red_flags)
        actions.append("URGENT_TEMPLATE_ENFORCED")
    else:
        reasons = unsafe_reasons(safe["patient_reply"])
        if reasons:
            safe["patient_reply"] = clinical_rules.safe_reply(queue, red_flags)
            actions.append("UNSAFE_REPLY_REPLACED:" + ",".join(reasons))

    # 3. The FM may not downgrade the routing decided by the model and rules.
    expected_step = clinical_rules.NEXT_STEP_FOR_QUEUE.get(queue)
    if expected_step and safe["suggested_next_step"] != expected_step:
        actions.append("NEXT_STEP_ALIGNED_TO_TRIAGE")
        safe["suggested_next_step"] = expected_step

    return safe, actions
