"""The packaged artifact must load the way the SageMaker sklearn serving container loads it."""
import importlib.util
import json
import os
import tarfile

import train_package


def test_artifact_layout_and_serving(dataset_parts, tmp_path):
    _, tar_path = train_package.build_artifact(dataset_parts["train"], str(tmp_path / "out"),
                                               20000, 4.0, 2, False)
    extract = tmp_path / "model"
    with tarfile.open(tar_path) as tar:
        names = tar.getnames()
        tar.extractall(extract)
    assert {"model.joblib", "model_metadata.json", "code/train.py"} <= set(names)

    # Load handlers from code/train.py exactly as SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/model/code would.
    spec = importlib.util.spec_from_file_location("serving_train", str(extract / "code" / "train.py"))
    serving = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serving)
    model = serving.model_fn(str(extract))
    preds = serving.predict_fn(serving.input_fn(json.dumps({"instances": [
        "i need a refill of my metformin, i have tablets for three more days."]})), model)
    assert preds[0]["label"] == "PRESCRIPTION"
