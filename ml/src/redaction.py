"""Deterministic PII redaction for patient messages.

This file is the canonical copy. ml/src/redaction.py must stay byte-identical
(enforced by tests/test_shared_files.py) so that the model is trained on text
redacted exactly the way it is redacted at inference time.

Only placeholders such as [PHONE] are kept. Redacted values are never logged
or returned. This module has no third-party dependencies so it can run inside
Lambda and inside the SageMaker scikit-learn container (Python 3.8+).
"""
import re

# Order matters: more specific patterns run first.
_PATTERNS = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    # Medical record numbers, e.g. MRN-482913, MRN 482913, MRN:482913
    ("MRN", re.compile(r"\bMRN[\s:#-]*\d{5,10}\b", re.IGNORECASE)),
    # Sri Lankan NIC: old format 9 digits + V/X, new format 12 digits
    ("NATIONAL_ID", re.compile(r"\b(?:\d{9}[VvXx]|\d{12})\b")),
    # Phone numbers: +94 77 123 4567, 0771234567, 077-123-4567, 011 2 345678
    ("PHONE", re.compile(
        r"(?:(?<=\s)|^|(?<=[(:]))(?:\+?94[\s-]?|0)\d{2}[\s-]?\d{3}[\s-]?\d{4}\b"
        r"|(?:(?<=\s)|^)\+?\d{1,3}[\s-]\d{3}[\s-]\d{3}[\s-]\d{4}\b"
    )),
    # Explicit calendar dates (DOB, appointment dates): 12/03/1985, 1985-03-12
    ("DATE", re.compile(r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")),
    # Street addresses: "No. 12, Galle Road", "45/2 Temple Lane"
    ("ADDRESS", re.compile(
        r"\b(?:No\.?\s*)?\d{1,4}(?:/\d{1,3})?,?\s+(?:[A-Za-z]+\s){1,3}"
        r"(?:Road|Rd|Street|St|Lane|Mawatha|Avenue|Ave|Place)\b",
        re.IGNORECASE,
    )),
]

_NAME_WORD = r"[A-Z][a-z]{1,20}"
_FULL_NAME = r"{w}(?:\s{w}){{0,2}}".format(w=_NAME_WORD)
# Any-case word that is not a common function word (used after "my name is").
_ANY_WORD = r"(?!(?:and|i|have|has|from|with|here|am|is|my|the|a|an|but|so|need|want)\b)[A-Za-z]{2,20}"

_NAME_PATTERNS = [
    # "my name is nimal perera" (any case: the phrase is a strong signal)
    re.compile(r"(?i:\bmy name is\s)(" + _ANY_WORD + r"(?:\s" + _ANY_WORD + r"){0,2})(?=[\s.,;!]|$)"),
    # "this is Kamala", "I am Saman Silva" (capitalised names only, to avoid "I am feeling ...")
    re.compile(r"(?i:\b(?:this is|i am|i'm)\s)(" + _FULL_NAME + r")\b"),
    # Titles: Dr. Fernando, Mrs Jayasinghe
    re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Miss|Prof)\.?\s(" + _FULL_NAME + r")\b"),
    # Relations: "my son Kasun", "my mother Sita"
    re.compile(r"(?i:\bmy\s(?:son|daughter|mother|father|wife|husband|child|baby|brother|sister)\s)(" + _NAME_WORD + r")\b"),
    # Sign-offs on their own line, any case: "Regards,\nNimal" / "thanks,\namali perera"
    re.compile(r"(?i:\b(?:regards|thanks|thank you|sincerely|best),?[ \t]*\n[ \t]*)([A-Za-z]{2,20}(?:[ \t][A-Za-z]{2,20}){0,2})[ \t]*$"),
]

# Capitalised words that the name patterns must never swallow.
_NOT_NAMES = {
    "Feeling", "Having", "Not", "Very", "Still", "So", "Worried", "Unable", "Sorry",
    "Writing", "Calling", "Asking", "Requesting", "The", "A", "An", "Doctor", "Nurse",
    "Pharmacy", "Clinic", "Hospital", "Patient", "Please", "Hi", "Hello", "Dear",
    "Urgent", "About", "Regarding", "My", "Our", "Your", "Here", "Back", "Ok", "Okay",
}


def _redact_names(text, counts):
    for pattern in _NAME_PATTERNS:
        def _sub(match):
            name = match.group(1)
            first = name.split()[0]
            if first.capitalize() in _NOT_NAMES:
                return match.group(0)
            counts["NAME"] = counts.get("NAME", 0) + 1
            start, end = match.span(1)
            rel_start = start - match.start(0)
            rel_end = end - match.start(0)
            whole = match.group(0)
            return whole[:rel_start] + "[NAME]" + whole[rel_end:]

        text = pattern.sub(_sub, text)
    return text


def redact(text):
    """Return (redacted_text, entity_counts). Never returns the original values."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    counts = {}
    redacted = text
    for entity_type, pattern in _PATTERNS:
        redacted, n = pattern.subn("[" + entity_type + "]", redacted)
        if n:
            counts[entity_type] = counts.get(entity_type, 0) + n

    redacted = _redact_names(redacted, counts)
    return redacted, counts


def contains_pii(text):
    """True if any PII pattern still matches (used to check FM output)."""
    _, counts = redact(text)
    return bool(counts)
