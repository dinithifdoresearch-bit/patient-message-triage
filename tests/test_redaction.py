import pytest

from redaction import contains_pii, redact

CASES = [
    ("My name is Nimal Perera and I have a cough", "NAME", "Nimal"),
    ("my name is nimal perera. help", "NAME", "nimal"),
    ("Call me on 077 123 4567 please", "PHONE", "123 4567"),
    ("Phone +94 71 234 5678", "PHONE", "234 5678"),
    ("email kamala.silva@example.com", "EMAIL", "kamala"),
    ("NIC 851234567V", "NATIONAL_ID", "851234567V"),
    ("new NIC 198512345678", "NATIONAL_ID", "198512345678"),
    ("This is MRN-482913", "MRN", "482913"),
    ("DOB 12/03/1985", "DATE", "1985"),
    ("I live at No. 12, Galle Road", "ADDRESS", "Galle"),
    ("Dr. Fernando asked me to write", "NAME", "Fernando"),
    ("Thanks,\nAmali Jayasinghe", "NAME", "Amali"),
]


@pytest.mark.parametrize("text,entity,secret", CASES)
def test_pii_is_redacted(text, entity, secret):
    redacted, counts = redact(text)
    assert counts.get(entity, 0) >= 1
    assert secret not in redacted
    assert "[" + entity + "]" in redacted


@pytest.mark.parametrize("text", [
    "I am feeling dizzy since 2 days",
    "This is urgent, chest pain since this morning",
    "I need 3 more days of tablets",
    "my fever is 39.2 and I have a headache",
])
def test_clinical_text_is_kept(text):
    redacted, counts = redact(text)
    assert counts == {}
    assert redacted == text


def test_contains_pii():
    assert contains_pii("call 0771234567")
    assert not contains_pii("mild cough for a week")


def test_rejects_non_string():
    with pytest.raises(TypeError):
        redact(None)
