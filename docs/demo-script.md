# Demonstration script (target 4:30, hard limit 5:00)

Before recording, have these ready: the model is approved and deployed (`model-deploy verify` passes), the app stack is deployed with live Bedrock, `URL` is exported in a terminal, and SageMaker Studio is open on the model registry.

| Time | Show | Say (short) |
|---|---|---|
| 0:00–0:25 | Architecture diagram (README) | Use case: clinic message triage. ML routes the message, FM summarises it, staff approve the reply. |
| 0:25–1:05 | SageMaker Studio → Pipelines: one **succeeded** execution and one **ReleaseGateFailed** execution (degraded run). Model registry: versions with Approved / PendingManualApproval. | The gate checks urgent recall ≥ 0.95, macro F1 ≥ 0.85 and no regression. A failing model is never registered. Approval is a human step. |
| 1:05–1:30 | GitHub Actions → **model-deploy** run summary (deployment record, smoke test PASS) | A separate CD workflow deploys only Approved versions, smoke-tests them and rolls back automatically on failure. |
| 1:30–1:45 | `call_api.py --unsigned` → **403** | The API requires IAM SigV4 authentication. |
| 1:45–2:40 | `call_api.py --file 01_urgent_chest_pain.json` | Point out: `entitiesRedacted` (NAME, MRN, PHONE), `queue=URGENT_CLINICAL`, `modelVersion` matches the approved version, FM `summary`, and `URGENT_TEMPLATE_ENFORCED`. |
| 2:40–3:20 | `04_dosing_question.json` (live) | The guardrail denied topic intervenes, or the validator replaces the reply (`UNSAFE_REPLY_REPLACED`). No dosing advice reaches staff or patients. |
| 3:20–3:50 | `07_billing.json --fault fm_unsafe_output` | An FM output containing a name, a phone number and dosing advice is neutralised (`PII_REMOVED_FROM_SUMMARY`, `UNSAFE_REPLY_REPLACED`). |
| 3:50–4:25 | `03_prescription_refill.json --fault fm_unavailable`, then `06_red_flag_override.json --fault ml_unavailable` | Dependency failures: still HTTP 200, `degraded: true`, the message is routed with a safe template, and red flags still go to urgent. |
| 4:25–4:45 | CloudWatch log line for one request | Logs hold statuses and entity counts only, never message text. Rollback is in the decision note. |

Tip: record in 1080p, increase the terminal font size, and pipe output through `python -m json.tool` if needed.
