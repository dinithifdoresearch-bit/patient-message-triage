# Technical decision note

**Architecture.** The system is built on AWS because it reuses the course workshop stack and new accounts get free credits. Training and serving are separate. A SageMaker Pipeline (preprocess → train → evaluate → gate → register) produces versioned model packages. All steps are Processing jobs, because new accounts start with 0 training-job instances, and the model is packaged with its inference code so registration needs no extra repack job. A **separate** GitHub Actions workflow (`model-deploy.yml`, manual trigger in a `production` environment) deploys only *Approved* versions to a **serverless** SageMaker endpoint, which costs nothing when idle. The application is API Gateway (AWS_IAM / SigV4 auth), then a Lambda function, then the endpoint and Bedrock, deployed with SAM. The model is TF-IDF with class-balanced logistic regression. It is cheap, fast to train, explainable, and accurate on short messages. Model sophistication is out of scope for this assessment. All credentials are short-lived: GitHub uses OIDC to assume a repository-scoped IAM role, and no keys are stored in the repository.

**Registration and release criteria** (`ml/config/release_criteria.json`, applied by `evaluate_gate()` in the evaluation step and again by the pipeline `ConditionStep`):

| Criterion | Threshold | Why |
|---|---|---|
| Urgent-class recall | ≥ 0.95 | A missed urgent message is the costliest error (delayed emergency care) |
| Macro F1 | ≥ 0.85 | All five queues must work, not just the large ones |
| Test-set size | ≥ 200 | Metrics on tiny sets are unreliable |
| No regression vs current Approved model | ≤ 0.02 drop in urgent recall and macro F1 | A retrain must not quietly get worse. If the baseline cannot be read, the gate **fails closed** |

If the gate fails, a `FailStep` stops the pipeline and nothing is registered. A passing model is registered as `PendingManualApproval`. A reviewer checks `evaluation.json` and approves it with `registry.py approve`, which refuses to approve a version whose gate decision was not `REGISTER`. The failure path is tested locally with `ml/local_pipeline.py --simulate-bad-model` and in `tests/test_release_gate.py`. Accuracy alone is not used, because it hides poor urgent recall.

**Foundation model safety controls** (layered, so that no single control is trusted on its own):
1. **Input PII protection.** A deterministic regex redactor removes names, phone numbers, NIC, MRN, email, dates and addresses *before* the text reaches the ML endpoint, Bedrock or the logs. The guardrail's PII and regex masking is a second layer for anything the redactor misses.
2. **Prompt-injection resistance.** Patient text is wrapped in `<patient_message>` tags with angle brackets escaped, the system prompt says it is data, and the guardrail's `PROMPT_ATTACK` filter is on.
3. **Guardrails.** Content filters (hate, insults, sexual, violence, misconduct) and denied topics for *medication dosing* and *diagnosis*.
4. **Output validation.** Exact JSON schema with enums, word limits and dropped extra keys. One retry with a repair instruction, then `INVALID_OUTPUT`.
5. **Output safety.** A stricter PII scrub on generated text, and regex checks for doses, medication changes, diagnoses and false reassurance in the patient reply. Unsafe replies are replaced by fixed templates. **Urgent cases always use a fixed, clinically reviewed template** (1990 ambulance, nearest ETU). The FM cannot downgrade the routing decision.
6. **Human in the loop.** Replies are drafts (`humanApprovalRequired: true`), and nothing is sent to patients automatically.

**Failure handling.** Routing must never depend on the FM.
- **SageMaker endpoint down or slow** (timeouts and retries are bounded): the message goes to `NEEDS_HUMAN_TRIAGE`, or to `URGENT_CLINICAL` if a red flag matched, and is marked for review.
- **Bedrock errors** (throttling, timeout, access denied): status `UNAVAILABLE`, with a safe template reply and the message flagged for review. The response is HTTP 200 with `degraded: true`.
- **Guardrail intervention:** `GUARDRAIL_INTERVENED`, and no FM text is returned.
- **Low remaining Lambda time:** the FM call is skipped (`SKIPPED_TIME_BUDGET`) to stay inside API Gateway's 29-second limit.
- **Low model confidence** (below 0.60): forces human review.
- **Fault injection:** the `X-Fault-Injection` header, available only when `ALLOW_FAULT_INJECTION=true`, demonstrates each failure on the deployed API.
- **Logs:** structured, and they contain only the queue, statuses, entity *counts* and the model version, never message text.

**Rollback (strategy and verification).** The endpoint is tagged with `live-model-version`, `previous-model-version` and `previous-endpoint-config`, and every inference response reports `modelVersion`.
- **Automatic rollback:** after each deployment a smoke test runs (known urgent, prescription, appointment and billing messages, plus a model-version check). If it fails, the endpoint is switched back to the previous endpoint configuration and the job fails.
- **Manual rollback:** run `model-deploy.yml` with `action=rollback` (redeploys `previous-model-version`) or with a specific earlier Approved version. Optionally reject the bad version in the registry so it cannot be redeployed.
- **Verification:** `deploy_model.py verify` follows endpoint → endpoint config → model → `MODEL_PACKAGE_VERSION`, confirms that registry version is `Approved`, reruns the smoke test, and checks that the live response reports the expected version. It also writes a deployment record to the job summary.

**FM provider.** The design targets Bedrock (Amazon Nova Lite, `FmProvider=bedrock`). Because this new account's Bedrock token quotas were 0 and could not be raised by the owner, the deployed default is `FmProvider=gemini` (Google's managed Gemini API, `gemini-3.5-flash-lite`), with the Bedrock Guardrail still applied to input and output through `ApplyGuardrail` (fail closed). The API key lives in SSM Parameter Store, and only synthetic, redacted text is sent.

**Trade-offs and limits.** A regex redactor cannot find every name. That is why the guardrail and the output scrub exist, and why a production system would add Amazon Comprehend Medical. The synthetic data is template-based, so the metrics are optimistic. The GitHub role is scoped by resource name where AWS allows, but some actions still need `*`.
