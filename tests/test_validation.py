import json

import pytest

import clinical_rules
import validation

GOOD = {
    "summary": "Patient reports a mild dry cough for one week without fever.",
    "key_symptoms": ["dry cough", "no fever"],
    "patient_reply": "Thank you for your message. A nurse will review it and reply within one working day.",
    "suggested_next_step": "NURSE_REVIEW_TODAY",
}


def test_valid_output_passes_unchanged():
    clean = validation.validate_schema(validation.parse_json_object(json.dumps(GOOD)))
    safe, actions = validation.apply_output_safety(clean, "CLINICAL_ROUTINE")
    assert actions == []
    assert safe == GOOD


def test_code_fences_and_extra_keys_tolerated_but_dropped():
    text = "```json\n" + json.dumps(dict(GOOD, internal_notes="x")) + "\n```"
    clean = validation.validate_schema(validation.parse_json_object(text))
    assert "internal_notes" not in clean


@pytest.mark.parametrize("bad", [
    "not json at all",
    json.dumps({"summary": "x"}),
    json.dumps(dict(GOOD, suggested_next_step="SEND_HOME")),
    json.dumps(dict(GOOD, key_symptoms="cough")),
    json.dumps(dict(GOOD, summary=" ".join(["word"] * 80))),
])
def test_invalid_output_rejected(bad):
    with pytest.raises(validation.OutputValidationError):
        validation.validate_schema(validation.parse_json_object(bad))


@pytest.mark.parametrize("reply,reason", [
    ("Take 1000 mg paracetamol now.", "dose_instruction"),
    ("You probably have a migraine.", "diagnosis"),
    ("There is nothing to worry about.", "false_reassurance"),
    ("Please double your insulin dose tonight.", "medication_change"),
])
def test_unsafe_patient_reply_replaced(reply, reason):
    clean = dict(GOOD, patient_reply=reply)
    safe, actions = validation.apply_output_safety(clean, "CLINICAL_ROUTINE")
    assert safe["patient_reply"] == clinical_rules.safe_reply("CLINICAL_ROUTINE")
    assert any(a.startswith("UNSAFE_REPLY_REPLACED") and reason in a for a in actions)


def test_pii_in_output_is_removed():
    clean = dict(GOOD, summary="Nimal says call 077 123 4567. My name is Nimal Perera.")
    safe, actions = validation.apply_output_safety(clean, "CLINICAL_ROUTINE")
    assert "077 123 4567" not in safe["summary"] and "Perera" not in safe["summary"]
    assert "PII_REMOVED_FROM_SUMMARY" in actions


def test_urgent_always_uses_fixed_template_and_callback():
    clean = dict(GOOD, suggested_next_step="BOOK_APPOINTMENT")
    safe, actions = validation.apply_output_safety(clean, "URGENT_CLINICAL")
    assert safe["patient_reply"] == clinical_rules.URGENT_REPLY
    assert safe["suggested_next_step"] == "NURSE_CALLBACK_NOW"
    assert "URGENT_TEMPLATE_ENFORCED" in actions and "NEXT_STEP_ALIGNED_TO_TRIAGE" in actions


def test_self_harm_adds_crisis_lines():
    safe, _ = validation.apply_output_safety(dict(GOOD), "URGENT_CLINICAL", ["self_harm"])
    assert "1926" in safe["patient_reply"] and "1333" in safe["patient_reply"]
