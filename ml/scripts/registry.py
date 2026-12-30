"""Model registry helper: list, inspect, approve or reject model versions.

Approval is a deliberate human step: a model registered by the pipeline is
PendingManualApproval and cannot be deployed until a reviewer approves it.

    python ml/scripts/registry.py list
    python ml/scripts/registry.py show 3
    python ml/scripts/registry.py approve 3 --note "Reviewed evaluation.json; urgent recall 1.00"
    python ml/scripts/registry.py reject 4 --note "Regression found in manual review"
"""
import argparse
import json
import os
import sys

import boto3


def sm_client(region):
    return boto3.client("sagemaker", region_name=region)


def package_arn(sm, group, version):
    arn = None
    paginator = sm.get_paginator("list_model_packages")
    for page in paginator.paginate(ModelPackageGroupName=group):
        for pkg in page["ModelPackageSummaryList"]:
            if pkg["ModelPackageVersion"] == int(version):
                arn = pkg["ModelPackageArn"]
    if not arn:
        raise SystemExit("Model version {} not found in group {}".format(version, group))
    return arn


def read_metrics(region, desc):
    try:
        uri = desc["ModelMetrics"]["ModelQuality"]["Statistics"]["S3Uri"]
        bucket, key = uri.replace("s3://", "", 1).split("/", 1)
        body = boto3.client("s3", region_name=region).get_object(Bucket=bucket, Key=key)["Body"].read()
        report = json.loads(body)
        return report["metrics"], report["release_gate"]["decision"]
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}, "UNKNOWN"


def cmd_list(args):
    sm = sm_client(args.region)
    rows = []
    for page in sm.get_paginator("list_model_packages").paginate(
            ModelPackageGroupName=args.group, SortBy="CreationTime", SortOrder="Descending"):
        rows.extend(page["ModelPackageSummaryList"])
    print("{:<8} {:<24} {}".format("VERSION", "STATUS", "CREATED"))
    for pkg in rows:
        print("{:<8} {:<24} {}".format(pkg["ModelPackageVersion"], pkg["ModelApprovalStatus"],
                                       pkg["CreationTime"].isoformat()))


def cmd_show(args):
    sm = sm_client(args.region)
    desc = sm.describe_model_package(ModelPackageName=package_arn(sm, args.group, args.version))
    metrics, decision = read_metrics(args.region, desc)
    print(json.dumps({
        "version": desc["ModelPackageVersion"], "arn": desc["ModelPackageArn"],
        "status": desc["ModelApprovalStatus"], "approvalNote": desc.get("ApprovalDescription"),
        "gitSha": desc.get("CustomerMetadataProperties", {}).get("git_sha"),
        "gateDecision": decision,
        "metrics": {k: metrics.get(k) for k in ("urgent_recall", "macro_f1", "accuracy", "test_rows")},
        "image": desc["InferenceSpecification"]["Containers"][0]["Image"],
    }, indent=2, default=str))


def cmd_set_status(args, status):
    sm = sm_client(args.region)
    arn = package_arn(sm, args.group, args.version)
    desc = sm.describe_model_package(ModelPackageName=arn)
    if status == "Approved":
        _, decision = read_metrics(args.region, desc)
        if decision != "REGISTER":
            raise SystemExit("Refusing to approve: evaluation report gate decision is {}".format(decision))
    note = args.note or "{} by {}".format(status, os.environ.get("USER", "operator"))
    sm.update_model_package(ModelPackageArn=arn, ModelApprovalStatus=status, ApprovalDescription=note)
    print("Model version {} -> {} ({})".format(args.version, status, note))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "ap-south-1"))
    parser.add_argument("--group", default=os.environ.get("MODEL_PACKAGE_GROUP", "patient-triage-models"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    for name in ("show", "approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("version", type=int)
        if name != "show":
            p.add_argument("--note")
    args = parser.parse_args()

    if args.command == "list":
        cmd_list(args)
    elif args.command == "show":
        cmd_show(args)
    elif args.command == "approve":
        cmd_set_status(args, "Approved")
    else:
        cmd_set_status(args, "Rejected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
