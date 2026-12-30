"""Define, upsert and (optionally) start the SageMaker training pipeline.

Steps:  PreprocessData -> TrainTriageModel -> EvaluateTriageModel -> ReleaseGate
        (all three are Processing jobs: new accounts start with 0 training-job instances,
         and registering a pre-packaged model.tar.gz avoids SageMaker's extra "repack" training job)
        ReleaseGate true  -> RegisterTriageModel (PendingManualApproval)
        ReleaseGate false -> ReleaseGateFailed (FailStep, nothing registered)

Requires: pip install "sagemaker>=2.232,<3" boto3

Example:
    python ml/pipeline/pipeline.py \
        --region ap-south-1 \
        --role-arn arn:aws:iam::<acct>:role/<stack>-sagemaker-execution \
        --bucket <artifact-bucket> \
        --model-package-group patient-triage-models \
        --upload-data data/synthetic/patient_messages.csv \
        --start --wait
"""
import argparse
import json
import os
import sys

import boto3
from sagemaker import image_uris
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import FrameworkProcessor, ProcessingInput, ProcessingOutput
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionEquals, ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.execution_variables import ExecutionVariables
from sagemaker.workflow.functions import Join, JsonGet
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import ParameterFloat, ParameterInteger, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC_DIR = os.path.join(ROOT, "ml", "src")
CRITERIA_FILE = os.path.join(ROOT, "ml", "config", "release_criteria.json")
SKLEARN_VERSION = "1.2-1"
PIPELINE_NAME = "patient-triage-training-pipeline"


def build_pipeline(session, role_arn, bucket, model_package_group, git_sha="local"):
    with open(CRITERIA_FILE) as fh:
        criteria = json.load(fh)

    # ---------------------------------------------------------------- parameters
    input_data = ParameterString("InputDataUri", default_value="s3://{}/data/patient_messages.csv".format(bucket))
    approval_status = ParameterString("ModelApprovalStatus", default_value="PendingManualApproval")
    processing_instance = ParameterString("ProcessingInstanceType", default_value="ml.t3.medium")
    simulate_degraded = ParameterString("SimulateDegradedModel", default_value="false")
    min_urgent_recall = ParameterFloat("MinUrgentRecall", default_value=criteria["min_urgent_recall"])
    min_macro_f1 = ParameterFloat("MinMacroF1", default_value=criteria["min_macro_f1"])
    min_test_rows = ParameterInteger("MinTestRows", default_value=criteria["min_test_rows"])
    max_regression = ParameterFloat("MaxRegression", default_value=criteria["max_regression"])
    output_prefix = "s3://{}/pipeline".format(bucket)

    def processor(job_name):
        return FrameworkProcessor(
            estimator_cls=SKLearn, framework_version=SKLEARN_VERSION, py_version="py3",
            role=role_arn, instance_type=processing_instance, instance_count=1,
            base_job_name=job_name, sagemaker_session=session,
        )

    # --------------------------------------------------------- 1. preprocessing
    pre_args = processor("triage-preprocess").run(
        code="preprocess.py", source_dir=SRC_DIR,
        inputs=[ProcessingInput(source=input_data, destination="/opt/ml/processing/input")],
        outputs=[
            ProcessingOutput(output_name="train", source="/opt/ml/processing/train"),
            ProcessingOutput(output_name="validation", source="/opt/ml/processing/validation"),
            ProcessingOutput(output_name="test", source="/opt/ml/processing/test"),
        ],
    )
    step_pre = ProcessingStep(name="PreprocessData", step_args=pre_args)

    # ------------------------------------------------------------- 2. training
    train_args = processor("triage-train").run(
        code="train_package.py", source_dir=SRC_DIR,
        inputs=[ProcessingInput(
            source=step_pre.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri,
            destination="/opt/ml/processing/train")],
        # One folder per execution, so every registered version keeps its own artifact (needed for rollback).
        outputs=[ProcessingOutput(output_name="model", source="/opt/ml/processing/model",
                                  destination=Join(on="/", values=[output_prefix, "models",
                                                                   ExecutionVariables.PIPELINE_EXECUTION_ID]))],
        arguments=["--max-features", "20000", "--c-value", "4.0", "--ngram-max", "2",
                   "--simulate-degraded-model", simulate_degraded],
    )
    step_train = ProcessingStep(name="TrainTriageModel", step_args=train_args)
    model_data = Join(on="/", values=[
        step_train.properties.ProcessingOutputConfig.Outputs["model"].S3Output.S3Uri, "model.tar.gz"])

    # ----------------------------------------------------------- 3. evaluation
    evaluation_report = PropertyFile(name="EvaluationReport", output_name="evaluation", path="evaluation.json")
    eval_args = processor("triage-evaluate").run(
        code="evaluate.py", source_dir=SRC_DIR,
        inputs=[
            ProcessingInput(source=model_data, destination="/opt/ml/processing/model"),
            ProcessingInput(source=step_pre.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
                            destination="/opt/ml/processing/test"),
        ],
        outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
        arguments=[
            "--min-urgent-recall", min_urgent_recall.to_string(),
            "--min-macro-f1", min_macro_f1.to_string(),
            "--min-test-rows", min_test_rows.to_string(),
            "--max-regression", max_regression.to_string(),
            "--model-package-group", model_package_group,
            "--region", session.boto_region_name,
        ],
    )
    step_eval = ProcessingStep(name="EvaluateTriageModel", step_args=eval_args,
                               property_files=[evaluation_report])

    # ------------------------------------------------------------ 4. register
    evaluation_uri = Join(on="/", values=[
        step_eval.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri, "evaluation.json"])
    serving_image = image_uris.retrieve(framework="sklearn", region=session.boto_region_name,
                                        version=SKLEARN_VERSION, py_version="py3", instance_type="ml.m5.large")
    model = Model(
        image_uri=serving_image, model_data=model_data, role=role_arn, sagemaker_session=session,
        env={"SAGEMAKER_PROGRAM": "train.py", "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
             "SAGEMAKER_CONTAINER_LOG_LEVEL": "20", "SAGEMAKER_REGION": session.boto_region_name},
    )
    register_args = model.register(
        content_types=["application/json"], response_types=["application/json"],
        inference_instances=["ml.t2.medium", "ml.m5.large"], transform_instances=["ml.m5.large"],
        model_package_group_name=model_package_group, approval_status=approval_status,
        model_metrics=ModelMetrics(model_statistics=MetricsSource(s3_uri=evaluation_uri,
                                                                  content_type="application/json")),
        description="Patient message triage classifier (TF-IDF + logistic regression)",
        customer_metadata_properties={"git_sha": git_sha, "release_criteria": "ml/config/release_criteria.json"},
    )
    step_register = ModelStep(name="RegisterTriageModel", step_args=register_args)

    # ------------------------------------------------------- 5. release gate
    def metric(path):
        return JsonGet(step_name=step_eval.name, property_file=evaluation_report, json_path=path)

    step_fail = FailStep(
        name="ReleaseGateFailed",
        error_message=Join(on="", values=[
            "Release gate rejected the candidate model (not registered). urgent_recall=",
            metric("metrics.urgent_recall"), " (min ", min_urgent_recall, "), macro_f1=",
            metric("metrics.macro_f1"), " (min ", min_macro_f1, "). See evaluation.json for all checks."]),
    )
    step_gate = ConditionStep(
        name="ReleaseGate",
        conditions=[
            ConditionGreaterThanOrEqualTo(left=metric("metrics.urgent_recall"), right=min_urgent_recall),
            ConditionGreaterThanOrEqualTo(left=metric("metrics.macro_f1"), right=min_macro_f1),
            # Covers test-set size and the no-regression check against the approved model.
            ConditionEquals(left=metric("release_gate.passed"), right=1),
        ],
        if_steps=[step_register],
        else_steps=[step_fail],
    )

    return Pipeline(
        name=PIPELINE_NAME,
        parameters=[input_data, approval_status, processing_instance, simulate_degraded,
                    min_urgent_recall, min_macro_f1, min_test_rows, max_regression],
        steps=[step_pre, step_train, step_eval, step_gate],
        sagemaker_session=session,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "ap-south-1"))
    parser.add_argument("--role-arn", required=True, help="SageMaker execution role ARN")
    parser.add_argument("--bucket", required=True, help="Artifact bucket name")
    parser.add_argument("--model-package-group", default="patient-triage-models")
    parser.add_argument("--upload-data", help="Local CSV to upload to s3://<bucket>/data/ before starting")
    parser.add_argument("--simulate-degraded-model", action="store_true",
                        help="Train a deliberately weak model to show the gate rejecting it in the cloud")
    parser.add_argument("--git-sha", default=os.environ.get("GITHUB_SHA", "local"))
    parser.add_argument("--start", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--print-definition", action="store_true")
    args = parser.parse_args()

    boto_session = boto3.Session(region_name=args.region)
    session = PipelineSession(boto_session=boto_session, default_bucket=args.bucket)

    if args.upload_data:
        key = "data/patient_messages.csv"
        boto_session.client("s3").upload_file(args.upload_data, args.bucket, key)
        print("Uploaded {} to s3://{}/{}".format(args.upload_data, args.bucket, key))

    pipeline = build_pipeline(session, args.role_arn, args.bucket, args.model_package_group, args.git_sha)
    if args.print_definition:
        print(json.dumps(json.loads(pipeline.definition()), indent=2))
    pipeline.upsert(role_arn=args.role_arn, description="Patient triage: train, evaluate, gate, register")
    print("Pipeline upserted:", PIPELINE_NAME)

    if not args.start:
        return 0
    execution = pipeline.start(parameters={
        "SimulateDegradedModel": "true" if args.simulate_degraded_model else "false"})
    print("Started execution:", execution.arn)
    if not args.wait:
        return 0

    try:
        execution.wait(delay=30, max_attempts=120)
    except Exception as exc:  # WaiterError when the execution ends in Failed
        print("Execution did not succeed:", exc)
    steps = execution.list_steps()
    for step in reversed(steps):
        print("  {:<24} {:<10} {}".format(step["StepName"], step["StepStatus"], step.get("FailureReason", "")))
    status = execution.describe()["PipelineExecutionStatus"]
    print("Pipeline execution status:", status)
    gate_rejected = any(s["StepName"] == "ReleaseGateFailed" for s in steps)
    if gate_rejected:
        print("Release gate REJECTED the candidate; no model version was registered.")
    return 0 if status == "Succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
