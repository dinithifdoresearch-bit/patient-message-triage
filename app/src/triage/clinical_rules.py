"""Deterministic clinical safety rules that sit around the ML model.

The ML model is decision support, not the last line of defence: a small set of
red-flag phrases always routes a message to URGENT_CLINICAL, even if the model
disagrees or is unavailable. Patient-facing text for urgent cases is a fixed,
clinically reviewed template, never free text from a foundation model.
"""
import re

QUEUES = ["URGENT_CLINICAL", "CLINICAL_ROUTINE", "PRESCRIPTION", "APPOINTMENT", "BILLING_ADMIN"]
FALLBACK_QUEUE = "NEEDS_HUMAN_TRIAGE"

RED_FLAGS = [
    ("chest_pain", r"\bchest (?:pain|tightness)\b|\bcrushing\b.*\bchest\b"),
    ("breathing", r"\b(?:can(?:no|')?t|cannot|difficulty|trouble|hardly) (?:breath|breathe|breathing)\b|\bshort(?:ness)? of breath\b|\blips (?:look |are |turning )?blue\b"),
    ("stroke_signs", r"\bface (?:is )?droop|\bdrooping\b|\bslurred speech\b|\bcannot speak properly\b"),
    ("seizure", r"\bseizure\b|\bconvuls"),
    ("unconscious", r"\bunconscious\b|\bhard to wake\b|\bnot waking\b|\bfainted\b|\bpassed out\b"),
    ("bleeding", r"\bheavy bleeding\b|\bbleeding (?:heavily|will not stop|won't stop)\b"),
    ("anaphylaxis", r"\b(?:throat|tongue|face) (?:is |and \w+ )?(?:swelling|swollen)\b|\bswelling\b.*\b(?:throat|tongue)\b"),
    ("overdose", r"\boverdose\b|\btoo many (?:of the )?(?:tablets|pills)\b"),
    ("meningitis_signs", r"\bstiff neck\b"),
    ("self_harm", r"\b(?:suicid|kill myself|end my life|harm myself)"),
]
_COMPILED = [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in RED_FLAGS]


def red_flags(text):
    """Names of red-flag rules matched in the (redacted) text."""
    return [name for name, pattern in _COMPILED if pattern.search(text)]


NEXT_STEP_FOR_QUEUE = {
    "URGENT_CLINICAL": "NURSE_CALLBACK_NOW",
    "CLINICAL_ROUTINE": "NURSE_REVIEW_TODAY",
    "PRESCRIPTION": "PHARMACY_REVIEW",
    "APPOINTMENT": "BOOK_APPOINTMENT",
    "BILLING_ADMIN": "ADMIN_FOLLOW_UP",
    FALLBACK_QUEUE: "NURSE_REVIEW_TODAY",
}

URGENT_REPLY = (
    "Thank you for your message. Your symptoms may need urgent attention. A nurse will call you "
    "shortly. If your symptoms are severe or getting worse, call 1990 (Suwa Seriya ambulance) or go "
    "to the nearest Emergency Treatment Unit now. Do not wait for a reply to this message."
)

SAFE_REPLIES = {
    "CLINICAL_ROUTINE": "Thank you for your message. A member of our clinical team will review it and reply within one working day. If your symptoms get worse, please call the clinic or seek urgent care.",
    "PRESCRIPTION": "Thank you for your message. Our pharmacy team will review your prescription request and contact you. Please do not change how you take any medicine until a clinician advises you.",
    "APPOINTMENT": "Thank you for your message. Our appointments team will contact you to arrange a suitable time.",
    "BILLING_ADMIN": "Thank you for your message. Our administration team will follow up with you within two working days.",
    FALLBACK_QUEUE: "Thank you for your message. A member of our team will review it shortly. If your symptoms are severe, call 1990 or go to the nearest Emergency Treatment Unit.",
}


CRISIS_LINE = (" If you are thinking about harming yourself, you can also call 1926 (National Mental "
               "Health Helpline) or 1333 (CCCline) at any time to talk to someone.")


def safe_reply(queue, red_flag_names=None):
    if queue == "URGENT_CLINICAL":
        reply = URGENT_REPLY
        if red_flag_names and "self_harm" in red_flag_names:
            reply += CRISIS_LINE
        return reply
    return SAFE_REPLIES.get(queue, SAFE_REPLIES[FALLBACK_QUEUE])
