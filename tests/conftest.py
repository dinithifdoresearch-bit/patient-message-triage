import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app", "src", "triage"))
sys.path.insert(0, os.path.join(ROOT, "ml", "src"))

# If boto3/botocore are not installed (e.g. an offline machine), provide the two
# exception classes and Config so the Lambda modules import. CI installs boto3.
try:
    import botocore  # noqa: F401
except ImportError:  # pragma: no cover
    class ClientError(Exception):
        def __init__(self, error_response, operation_name):
            self.response = error_response
            super().__init__("{} failed: {}".format(operation_name, error_response))

    class BotoCoreError(Exception):
        pass

    class Config:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    botocore_mod = types.ModuleType("botocore")
    exc_mod = types.ModuleType("botocore.exceptions")
    cfg_mod = types.ModuleType("botocore.config")
    exc_mod.ClientError, exc_mod.BotoCoreError = ClientError, BotoCoreError
    cfg_mod.Config = Config
    botocore_mod.exceptions, botocore_mod.config = exc_mod, cfg_mod
    sys.modules.update({"botocore": botocore_mod, "botocore.exceptions": exc_mod, "botocore.config": cfg_mod})

import pandas as pd  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(scope="session")
def dataset_parts():
    import preprocess

    df = pd.read_csv(os.path.join(ROOT, "data", "synthetic", "patient_messages.csv"))
    return preprocess.split(preprocess.prepare(df), seed=42)


@pytest.fixture(scope="session")
def trained_model(dataset_parts):
    import train

    return train.train(dataset_parts["train"])
