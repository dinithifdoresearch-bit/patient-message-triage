# Patient Message Triage – Applied AI Deployment prototype

MSc in Data Science and AI, University of Moratuwa: continuous assessment in Applied AI Deployment.

An outpatient clinic receives patient portal messages. This prototype:

1. **redacts personal data** (names, phone numbers, NIC, MRN, email, dates, addresses),
2. **routes** each message with a custom ML model deployed on Amazon SageMaker to one of
   `URGENT_CLINICAL`, `CLINICAL_ROUTINE`, `PRESCRIPTION`, `APPOINTMENT` or `BILLING_ADMIN`,
3. asks a **managed foundation model** for a nurse-facing summary and a draft holding reply: Amazon Nova Lite
   on Amazon Bedrock, or Google Gemini API (`FmProvider=gemini`), both behind the same Bedrock Guardrail,
4. **validates and safety-checks** that output, and
5. **fails safe**: if the ML model or the FM is unavailable, the message is still routed and flagged for a human.

All data is synthetic. Every name, phone number, NIC and MRN is fabricated.

- Proposal: [docs/PROPOSAL.md](docs/PROPOSAL.md)
- Technical decision note: [docs/technical-decision-note.md](docs/technical-decision-note.md)
- Demo script (5 min): [docs/demo-script.md](docs/demo-script.md)
- Evidence checklist and links: [docs/evidence/README.md](docs/evidence/README.md)

## Architecture

![Architecture](docs/architecture.png)

Source: [docs/architecture.dot](docs/architecture.dot) (regenerate with `dot -Tpng docs/architecture.dot -o docs/architecture.png`).

## Repository map

| Path | What it is |
|---|---|
| `data/generate_synthetic_data.py`, `data/synthetic/` | Synthetic dataset generator and the generated 3,000-row CSV |
| `data/test_requests/` | API test requests with fabricated PII, one per demo scenario |
| `ml/src/preprocess.py` | Pipeline step 1: redact PII and make a stratified train/validation/test split |
| `ml/src/train.py`, `ml/src/train_package.py` | Pipeline step 2 (a Processing job): TF-IDF + logistic regression, packaged with the SageMaker inference handlers |
| `ml/src/evaluate.py` | Pipeline step 3: metrics and the **release gate** (`evaluate_gate`) |
| `ml/config/release_criteria.json` | Registration and release thresholds, with the rationale for each |
| `ml/pipeline/pipeline.py` | SageMaker Pipeline definition (gate → register or FailStep) |
| `ml/local_pipeline.py` | Same steps locally, used for the **failing-model test** |
| `ml/scripts/registry.py` | List, show, approve or reject model versions |
| `deploy/deploy_model.py` | Deploy, rollback and verify an Approved version (serverless endpoint + smoke test) |
| `app/template.yaml` | SAM: IAM-authenticated API Gateway, Lambda, Bedrock Guardrail, client policy |
| `app/src/triage/` | Lambda: redaction, ML client, clinical rules, Bedrock adapter, output validation |
| `infra/bootstrap.yaml` | One-time: S3 bucket, SageMaker role, model package group, GitHub OIDC role |
| `.github/workflows/` | `ci.yml`, `model-build.yml`, **`model-deploy.yml` (separate CD)**, `app-deploy.yml` |
| `scripts/call_api.py` | SigV4-signed client for the API |
| `tests/` | 69 unit tests (no AWS needed) |

## Prerequisites

- An AWS account. New accounts get up to $200 in Free Tier credits, which is more than enough here. Region: **ap-south-1**.
- AWS CLI v2, AWS SAM CLI, Python 3.12, Git, and a GitHub account.
- Bedrock: the FM is **Claude Haiku 4.5** (`global.anthropic.claude-haiku-4-5-20251001-v1:0`). Submit the one-time
  Anthropic use-case form in your project Region first (Bedrock console → Model catalog → Claude Haiku 4.5).
  Accounts created with the new AWS sign-up are restricted to one Region (here `ap-south-1`).

## Setup and execution

### 0. Local checks (no AWS)
```bash
pip install -r requirements-dev.txt
pytest -q                                      # 69 tests
python ml/local_pipeline.py                    # good model  -> DECISION: REGISTER
python ml/local_pipeline.py --simulate-bad-model   # weak model -> DECISION: REJECT (exit 1)
```

### 1. Bootstrap AWS (once)
```bash
aws cloudformation deploy --stack-name patient-triage-bootstrap \
  --template-file infra/bootstrap.yaml --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides GitHubOwner=<your-github-username> GitHubRepo=patient-message-triage
aws cloudformation describe-stacks --stack-name patient-triage-bootstrap \
  --query "Stacks[0].Outputs" --output table
```
In GitHub, go to **Settings → Secrets and variables → Actions → Variables** and add the following. They are **variables, not secrets**, because none of them is a credential:

| Variable | Value |
|---|---|
| `AWS_REGION` | `ap-south-1` |
| `AWS_ROLE_ARN` | `GitHubActionsRoleArn` output |
| `SAGEMAKER_ROLE_ARN` | `SageMakerExecutionRoleArn` output |
| `ARTIFACT_BUCKET` | `ArtifactBucketName` output |
| `MODEL_PACKAGE_GROUP` | `patient-triage-models` |

Then go to **Settings → Environments**, create `production`, and add yourself as a required reviewer. Model deployments now need an explicit approval.

### 2. Train, evaluate and register (CI pipeline)
Push to `main`, or run **Actions → model-build → Run workflow**. To run it from your machine instead:
```bash
pip install -r requirements-ml.txt
python ml/pipeline/pipeline.py --role-arn <SageMakerExecutionRoleArn> --bucket <ArtifactBucketName> \
  --upload-data data/synthetic/patient_messages.csv --start --wait
```
To show the gate rejecting a model in the cloud, run model-build with **simulate_degraded_model = true**. The execution ends at `ReleaseGateFailed`, and nothing new appears in the registry.

### 3. Approve the model (human step)
```bash
python ml/scripts/registry.py list
python ml/scripts/registry.py show 1
python ml/scripts/registry.py approve 1 --note "Reviewed evaluation.json: urgent recall and macro F1 above thresholds"
```
(Or approve it in SageMaker Studio → Models → Model registry.)

### 4. Deploy the approved model (separate CD workflow)
**Actions → model-deploy → Run workflow** (action `deploy`, version `latest-approved`). The job deploys to the
serverless endpoint `patient-triage-endpoint`, runs the smoke test, rolls back automatically if the test fails, and then runs `verify`.

### 5. Deploy the API (SAM)
Run **Actions → app-deploy**, or deploy locally:
```bash
cd app && sam build && sam deploy          # live Bedrock
# sam deploy --config-env mock             # no Bedrock calls (deterministic FM output)
```
Attach the `TriageApiClientPolicyArn` output to the IAM user or role you will use to call the API.

### 5b. Choose the foundation-model provider
New AWS accounts can start with Bedrock on-demand token quotas of **0** (`Model invocation max tokens per day`,
not adjustable by the account owner), so every Bedrock call is throttled. The app therefore supports two providers:

| `sam deploy --config-env` | FM | Notes |
|---|---|---|
| `default` | Claude Haiku 4.5 on Bedrock (`global.anthropic.claude-haiku-4-5-20251001-v1:0`) | Needs the Anthropic use-case form and Bedrock quotas above 0 |
| `nova` | Amazon Nova Lite on Bedrock (`apac.amazon.nova-lite-v1:0`) | No Anthropic form needed |
| `gemini` | Google Gemini API (`gemini-2.5-flash-lite`) | Free tier; Bedrock Guardrail still applied via `ApplyGuardrail` |
| `mock` | Deterministic local output | No FM call; for repeatable demos of validation and failure handling |

For `gemini`: create a free API key in Google AI Studio, then store it in SSM Parameter Store (it is never in git):
```bash
read -s -p "Gemini API key: " KEY && aws ssm put-parameter --name /patient-triage/gemini-api-key \
  --type SecureString --value "$KEY" --overwrite && unset KEY
curl -s -H "x-goog-api-key: $(aws ssm get-parameter --name /patient-triage/gemini-api-key --with-decryption --query Parameter.Value --output text)" \
  "https://generativelanguage.googleapis.com/v1beta/models" | grep '"name"' | grep flash   # pick an available model
cd app && sam build && sam deploy --config-env gemini
```

### 6. Call the API (authenticated)
```bash
URL=<TriageApiUrl output>
python scripts/call_api.py --url $URL --file data/test_requests/01_urgent_chest_pain.json
python scripts/call_api.py --url $URL --file data/test_requests/02_routine_with_pii.json
python scripts/call_api.py --url $URL --message "I need a refill" --unsigned        # -> HTTP 403
python scripts/call_api.py --url $URL --file data/test_requests/03_prescription_refill.json --fault fm_unavailable
python scripts/call_api.py --url $URL --file data/test_requests/04_dosing_question.json
python scripts/call_api.py --url $URL --file data/test_requests/07_billing.json --fault fm_unsafe_output
python scripts/call_api.py --url $URL --file data/test_requests/06_red_flag_override.json --fault ml_unavailable
```
Fault-injection values are `ml_unavailable`, `fm_unavailable`, `fm_invalid_output` and `fm_unsafe_output`. They work only while `AllowFaultInjection=true`.

### 7. Rollback (documented; no live rollback required)
See the technical decision note. In short: run **model-deploy** with `action=rollback`, or with `deploy` and an earlier
approved version. Then run `action=verify`, which checks endpoint → model → registry version and reruns the smoke test.

### 8. Clean up (stop all charges)
```bash
aws sagemaker delete-endpoint --endpoint-name patient-triage-endpoint
cd app && sam delete --stack-name patient-triage-app --no-prompts && cd ..
aws s3 rm s3://<ArtifactBucketName> --recursive   # versioned bucket: also empty old versions in the console
aws cloudformation delete-stack --stack-name patient-triage-bootstrap
```
Also delete the endpoint configs and models (SageMaker console → Inference), and the pipeline if you no longer need it.

## Cost
Expected cost is a few US dollars at most, covered by Free Tier credits. Most of it is short SageMaker processing and training jobs (minutes each). The serverless endpoint charges only per request, and Bedrock Claude Haiku calls cost fractions of a cent each. Set an AWS Budget alert (for example $10) before starting.

## Reused code and my contributions

| Part | Source |
|---|---|
| Bedrock Converse request, guardrail config, text extraction, retry on invalid JSON (`app/src/triage/fm_adapter.py`) | **Adapted** from the course workshop [rav94/ai-signal-insight-action-workshop](https://github.com/rav94/ai-signal-insight-action-workshop), `src/analyze/app.py` |
| Bedrock Guardrail CloudFormation resource pattern (`app/template.yaml`) | **Adapted** from the workshop `template.yaml` (extended with denied topics, prompt-attack filter, regex PII) |
| SageMaker SDK pipeline constructs, GitHub OIDC action | Public AWS SDK / GitHub Actions usage patterns |
| Gemini REST call shape (`app/src/triage/gemini_client.py`) | Public Gemini API documentation |
| Everything else: use case, synthetic data generator, redaction, clinical rules, release gate and criteria, pipeline definition, registry/approval tooling, deploy/rollback/verify, IAM-auth API, output validation and safety, failure handling, tests, docs | Own work for this assessment |

<!-- If your university requires disclosure of AI assistance, add it here. -->

## Security notes
- No credentials are in the repository. GitHub uses OIDC, and local runs use your AWS CLI profile. `.gitignore` excludes `.env`, `*.pem` and AWS credential files.
- The API rejects unsigned requests (HTTP 403). Only identities with `TriageApiClientPolicy` can call it.
- Raw message text is never logged or sent to Bedrock.
