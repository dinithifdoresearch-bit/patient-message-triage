"""Call the IAM-protected triage API with a SigV4-signed request.

Uses the AWS credentials of whoever runs it (aws configure / env vars / SSO).
That identity needs the TriageApiClientPolicy managed policy from the app stack.

    python scripts/call_api.py --url <TriageApiUrl> --file data/test_requests/01_urgent_chest_pain.json
    python scripts/call_api.py --url <TriageApiUrl> --file data/test_requests/02_routine_with_pii.json --fault fm_unavailable
    python scripts/call_api.py --url <TriageApiUrl> --message "I need a refill" --unsigned   # expect 403
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--file", help="JSON request file")
    parser.add_argument("--message", help="Message text (instead of --file)")
    parser.add_argument("--channel", default="portal")
    parser.add_argument("--fault", choices=["ml_unavailable", "fm_unavailable", "fm_invalid_output", "fm_unsafe_output"])
    parser.add_argument("--region", default="ap-south-1")
    parser.add_argument("--unsigned", action="store_true", help="Send without a signature to show authentication")
    args = parser.parse_args()

    if args.file:
        with open(args.file) as fh:
            payload = json.load(fh)
        payload.pop("_expect", None)
    else:
        payload = {"channel": args.channel, "message": args.message}
    body = json.dumps(payload)
    headers = {"Content-Type": "application/json"}
    if args.fault:
        headers["X-Fault-Injection"] = args.fault

    request = AWSRequest(method="POST", url=args.url, data=body, headers=headers)
    if not args.unsigned:
        credentials = boto3.Session().get_credentials()
        if credentials is None:
            raise SystemExit("No AWS credentials found")
        SigV4Auth(credentials.get_frozen_credentials(), "execute-api", args.region).add_auth(request)

    req = urllib.request.Request(args.url, data=body.encode(), headers=dict(request.headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=35) as resp:
            print("HTTP", resp.status)
            print(json.dumps(json.loads(resp.read()), indent=2))
    except urllib.error.HTTPError as exc:
        print("HTTP", exc.code)
        print(exc.read().decode())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
