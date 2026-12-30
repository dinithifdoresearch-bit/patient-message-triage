import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_training_and_serving_redaction_are_identical():
    """The model must be trained on text redacted exactly as the API redacts it."""
    with open(os.path.join(ROOT, "app", "src", "triage", "redaction.py"), "rb") as a, \
            open(os.path.join(ROOT, "ml", "src", "redaction.py"), "rb") as b:
        assert a.read() == b.read(), "Copy app/src/triage/redaction.py to ml/src/redaction.py"
