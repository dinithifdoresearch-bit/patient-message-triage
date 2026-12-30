import json
import os

import pytest

import train


def test_inference_handlers_round_trip(trained_model, tmp_path, monkeypatch):
    import joblib

    joblib.dump(trained_model, os.path.join(tmp_path, train.MODEL_FILE))
    model = train.model_fn(str(tmp_path))
    instances = train.input_fn(json.dumps({"instances": [
        "i have crushing chest pain spreading to my left arm and i am sweating.",
        "please check the invoice, i was charged twice for my last consultation."]}), "application/json")
    monkeypatch.setenv("MODEL_PACKAGE_VERSION", "7")
    body, content_type = train.output_fn(train.predict_fn(instances, model), "application/json")
    out = json.loads(body)
    assert content_type == "application/json"
    assert out["modelVersion"] == "7"
    assert [p["label"] for p in out["predictions"]] == ["URGENT_CLINICAL", "BILLING_ADMIN"]
    assert 0 < out["predictions"][0]["confidence"] <= 1


@pytest.mark.parametrize("body", ['{"instances": []}', '{"text": "x"}', '{"instances": [5]}',
                                  json.dumps({"instances": ["x"] * 17})])
def test_input_fn_rejects_bad_requests(body):
    with pytest.raises(ValueError):
        train.input_fn(body, "application/json")
