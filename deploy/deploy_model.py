"""Deploy an APPROVED model version from the registry to a SageMaker serverless endpoint.

Used by .github/workflows/model-deploy.yml (separate from the training pipeline).

    # deploy the newest Approved version
    python deploy/deploy_model.py deploy --version latest-approved
    # deploy a specific Approved version (also how a manual rollback is done)
    python deploy/deploy_model.py deploy --version 2
    # roll back to the version that was live before the current one
    python deploy/deploy_model.py rollback
    # verify what is live: endpoint -> model -> registry version, plus a smoke test
    python deploy/deploy_model.py verify

Safety rules enforced here:
  * only versions with ModelApprovalStatus == Approved can be deployed;
  * after every deploy a smoke test runs; if it fails, the endpoint is put back
    on its previous endpoint configuration automatically and the job fails;
  * the endpoint is tagged with the live and previous model versions, and every
    inference response reports the model version that produced it.
"""
import argparse
import json
import os
import sys
import time

import boto3
from botocore.exceptions import ClientError

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE_TESTS = os.path.join(HERE, "smoke_tests.json")


class Deployer:
    def __init__(self, region, endpoint_name, group, role_arn, memory_mb, max_concurrency):
        self.sm = boto3.client("sagemaker", region_name=region)
        self.runtime = boto3.client("sagemaker-runtime", region_name=region)
        self.endpoint_name = endpoint_name
        self.group = group
        self.role_arn = role_arn
        self.memory_mb = memory_mb
        self.max_concurrency = max_concurrency

    # --------------------------------------------------------------- registry
    def resolve_package(self, version):
        kwargs = {"ModelPackageGroupName": self.group, "SortBy": "CreationTime", "SortOrder": "Descending"}
        packages = []
        for page in self.sm.get_paginator("list_model_packages").paginate(**kwargs):
            packages.extend(page["ModelPackageSummaryList"])
        if version == "latest-approved":
            approved = [p for p in packages if p["ModelApprovalStatus"] == "Approved"]
            if not approved:
                raise SystemExit("No Approved model version in group {}".format(self.group))
            chosen = approved[0]
        else:
            matches = [p for p in packages if p["ModelPackageVersion"] == int(version)]
            if not matches:
                raise SystemExit("Model version {} not found".format(version))
            chosen = matches[0]
        if chosen["ModelApprovalStatus"] != "Approved":
            raise SystemExit("Refusing to deploy version {}: status is {}".format(
                chosen["ModelPackageVersion"], chosen["ModelApprovalStatus"]))
        return self.sm.describe_model_package(ModelPackageName=chosen["ModelPackageArn"])

    # ---------------------------------------------------------------- endpoint
    def endpoint(self):
        try:
            return self.sm.describe_endpoint(EndpointName=self.endpoint_name)
        except ClientError as exc:
            if "Could not find endpoint" in str(exc):
                return None
            raise

    def tags(self):
        ep = self.endpoint()
        if not ep:
            return {}
        tags = self.sm.list_tags(ResourceArn=ep["EndpointArn"])["Tags"]
        return {t["Key"]: t["Value"] for t in tags}

    def create_config(self, package):
        version = package["ModelPackageVersion"]
        container = package["InferenceSpecification"]["Containers"][0]
        stamp = time.strftime("%Y%m%d%H%M%S")
        model_name = "patient-triage-v{}-{}".format(version, stamp)
        env = dict(container.get("Environment", {}))
        env.update({"MODEL_PACKAGE_VERSION": str(version), "MODEL_PACKAGE_ARN": package["ModelPackageArn"]})
        self.sm.create_model(
            ModelName=model_name, ExecutionRoleArn=self.role_arn,
            PrimaryContainer={"Image": container["Image"], "ModelDataUrl": container["ModelDataUrl"],
                              "Environment": env},
            Tags=[{"Key": "model-package-version", "Value": str(version)}],
        )
        config_name = model_name + "-cfg"
        self.sm.create_endpoint_config(
            EndpointConfigName=config_name,
            ProductionVariants=[{
                "VariantName": "AllTraffic", "ModelName": model_name,
                "ServerlessConfig": {"MemorySizeInMB": self.memory_mb, "MaxConcurrency": self.max_concurrency},
            }],
        )
        return config_name

    def apply_config(self, config_name):
        if self.endpoint():
            self.sm.update_endpoint(EndpointName=self.endpoint_name, EndpointConfigName=config_name)
        else:
            self.sm.create_endpoint(EndpointName=self.endpoint_name, EndpointConfigName=config_name)
        print("Waiting for endpoint {} to be InService ...".format(self.endpoint_name))
        self.sm.get_waiter("endpoint_in_service").wait(
            EndpointName=self.endpoint_name, WaiterConfig={"Delay": 20, "MaxAttempts": 60})

    def set_tags(self, live_version, previous_version, previous_config):
        arn = self.endpoint()["EndpointArn"]
        self.sm.add_tags(ResourceArn=arn, Tags=[
            {"Key": "live-model-version", "Value": str(live_version)},
            {"Key": "previous-model-version", "Value": str(previous_version or "none")},
            {"Key": "previous-endpoint-config", "Value": previous_config or "none"},
        ])

    # ------------------------------------------------------------- smoke test
    def smoke_test(self, expected_version):
        with open(SMOKE_TESTS) as fh:
            cases = json.load(fh)
        response = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint_name, ContentType="application/json", Accept="application/json",
            Body=json.dumps({"instances": [c["text"] for c in cases]}))
        body = json.loads(response["Body"].read())
        failures = []
        if str(body.get("modelVersion")) != str(expected_version):
            failures.append("endpoint reports model version {} not {}".format(body.get("modelVersion"),
                                                                              expected_version))
        for case, pred in zip(cases, body.get("predictions", [])):
            if case.get("must_be") and pred["label"] != case["must_be"]:
                failures.append("'{}' -> {} (expected {})".format(case["text"][:40], pred["label"], case["must_be"]))
        print("Smoke test:", "PASS" if not failures else "FAIL")
        for f in failures:
            print("  -", f)
        return not failures, body

    # ---------------------------------------------------------------- actions
    def deploy(self, version):
        package = self.resolve_package(version)
        new_version = package["ModelPackageVersion"]
        current = self.endpoint()
        current_tags = self.tags()
        previous_config = current["EndpointConfigName"] if current else None
        previous_version = current_tags.get("live-model-version")
        print("Deploying model version {} (currently live: {})".format(new_version, previous_version or "none"))

        config = self.create_config(package)
        self.apply_config(config)
        ok, _ = self.smoke_test(new_version)
        if not ok:
            if previous_config:
                print("Smoke test failed -> automatic rollback to", previous_config)
                self.apply_config(previous_config)
            raise SystemExit("Deployment of version {} failed its smoke test".format(new_version))

        self.set_tags(new_version, previous_version, previous_config)
        record = {"endpoint": self.endpoint_name, "liveModelVersion": new_version,
                  "modelPackageArn": package["ModelPackageArn"], "previousModelVersion": previous_version,
                  "endpointConfig": config}
        summarise(record)
        return record

    def rollback(self):
        previous = self.tags().get("previous-model-version")
        if not previous or previous == "none":
            raise SystemExit("No previous model version recorded on the endpoint; nothing to roll back to")
        print("Rolling back to previously approved model version", previous)
        return self.deploy(previous)

    def verify(self):
        ep = self.endpoint()
        if not ep:
            raise SystemExit("Endpoint {} does not exist".format(self.endpoint_name))
        cfg = self.sm.describe_endpoint_config(EndpointConfigName=ep["EndpointConfigName"])
        model_name = cfg["ProductionVariants"][0]["ModelName"]
        env = self.sm.describe_model(ModelName=model_name)["PrimaryContainer"].get("Environment", {})
        live_version = env.get("MODEL_PACKAGE_VERSION")
        status = self.sm.describe_model_package(ModelPackageName=env["MODEL_PACKAGE_ARN"])["ModelApprovalStatus"]
        ok, body = self.smoke_test(live_version)
        record = {"endpoint": self.endpoint_name, "status": ep["EndpointStatus"],
                  "endpointConfig": ep["EndpointConfigName"], "model": model_name,
                  "liveModelVersion": live_version, "registryStatus": status, "tags": self.tags(),
                  "smokeTest": "PASS" if ok else "FAIL", "sampleResponseModelVersion": body.get("modelVersion")}
        summarise(record)
        if not ok or status != "Approved":
            raise SystemExit("Verification failed")
        return record


def summarise(record):
    text = json.dumps(record, indent=2, default=str)
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write("### Model deployment record\n```json\n" + text + "\n```\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["deploy", "rollback", "verify"])
    parser.add_argument("--version", default="latest-approved")
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "ap-south-1"))
    parser.add_argument("--endpoint-name", default=os.environ.get("ENDPOINT_NAME", "patient-triage-endpoint"))
    parser.add_argument("--group", default=os.environ.get("MODEL_PACKAGE_GROUP", "patient-triage-models"))
    parser.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN"))
    parser.add_argument("--memory-mb", type=int, default=2048)
    parser.add_argument("--max-concurrency", type=int, default=2)
    args = parser.parse_args()

    if args.action == "deploy" and not args.role_arn:
        raise SystemExit("--role-arn or SAGEMAKER_ROLE_ARN is required for deploy")
    d = Deployer(args.region, args.endpoint_name, args.group, args.role_arn, args.memory_mb, args.max_concurrency)
    if args.action == "deploy":
        d.deploy(args.version)
    elif args.action == "rollback":
        if not args.role_arn:
            raise SystemExit("--role-arn or SAGEMAKER_ROLE_ARN is required for rollback")
        d.rollback()
    else:
        d.verify()
    return 0


if __name__ == "__main__":
    sys.exit(main())
