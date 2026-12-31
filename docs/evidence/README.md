# Evidence (one item per rubric criterion)

Deployed in AWS `ap-south-1` on 30–31 Dec 2026. API responses are saved in [`api-responses/`](api-responses/).
Add screenshots to this folder and the demo video link at the bottom.

## A. Model Deployment and Inference (50)
| # | Criterion | Evidence | Link / file |
|---|---|---|---|
| A1 | Automated cloud ML pipeline (10) | GitHub `model-build` run #5 (Succeeded); SageMaker pipeline execution `ao8cq7l8zkw6`: PreprocessData → TrainTriageModel → EvaluateTriageModel → ReleaseGate → RegisterTriageModel, all Succeeded | screenshots: `a1-model-build-run.png`, `a1-pipeline-steps.png` |
| A2 | Registration gate + failure test (10) | `ci.yml` step "Release gate rejects a degraded model" (local test); `ml/local_pipeline.py --simulate-bad-model` → REJECT (macro_f1 0.41 < 0.85); optional cloud run with `simulate_degraded_model=true` ending at `ReleaseGateFailed` | screenshots: `a2-ci-gate-reject.png`, `a2-cloud-gate-failed.png` |
| A3 | Registry, versioning, approval (10) | `registry.py show 1`: version 1, gate REGISTER, urgent_recall 1.0, macro_f1 0.9698, 432 test rows, git SHA `4be4446`; status PendingManualApproval → Approved by `registry.py approve 1` | screenshots: `a3-registry-show.png`, `a3-registry-approved.png` |
| A4 | Separate CI/CD deployment workflow (10) | `model-deploy` run with `production` environment approval; deployment record: endpoint InService, live version 1, smoke test PASS | screenshots: `a4-deploy-approval.png`, `a4-deploy-record.png` |
| A5 | Authenticated inference + deployed model verification (7) | Unsigned request → [HTTP 403](api-responses/00_unsigned_403.txt); signed request → [HTTP 200, `modelVersion: "1"`](api-responses/01_urgent_chest_pain.txt); `deploy_model.py verify` record (registry status Approved, response model version 1) | |
| A6 | Rollback strategy + verification (3) | Technical decision note (rollback section); endpoint tags `live-model-version=1`, `previous-model-version=none` | [decision note](../technical-decision-note.md) |

## B. Foundation Model Integration (40)
| # | Criterion | Evidence |
|---|---|---|
| B1 | Managed FM integration + relevance (10) | Gemini (`gemini-3.5-flash-lite`) summaries and key symptoms for [urgent chest pain](api-responses/01_urgent_chest_pain.txt), [routine cough](api-responses/02_routine_with_pii.txt) and [stroke signs](api-responses/06_red_flag_ml_down.txt); `guardrailApplied: true` |
| B2 | Output validation (8) | [Unsafe/invalid-schema output corrected](api-responses/07_billing_unsafe_output.txt) (`NEXT_STEP_ALIGNED_TO_TRIAGE`); [invalid output retried, attempts 2](api-responses/07b_invalid_fm_output.txt); `tests/test_validation.py` |
| B3 | Sensitive data / PII (8) | `entitiesRedacted` in [01](api-responses/01_urgent_chest_pain.txt) (NAME, MRN, PHONE), [02](api-responses/02_routine_with_pii.txt) (EMAIL, NATIONAL_ID, NAME), [03](api-responses/03_prescription_fm_down.txt) (ADDRESS, NAME); FM output keeps `[NAME]` placeholders; logs hold counts only |
| B4 | Output safety + guardrails (8) | [Dosing question blocked](api-responses/04_dosing_question.txt) (`GUARDRAIL_INTERVENED`); [prompt injection blocked](api-responses/05_prompt_injection.txt); [leaked name/phone and dosing advice removed](api-responses/07_billing_unsafe_output.txt) (`PII_REMOVED_FROM_SUMMARY`, `UNSAFE_REPLY_REPLACED`); urgent template enforced in [01](api-responses/01_urgent_chest_pain.txt) |
| B5 | Safe dependency failure (6) | [FM unavailable](api-responses/03_prescription_fm_down.txt): `degraded: true`, still routed with safe template; [ML endpoint unavailable](api-responses/06_red_flag_ml_down.txt): `rule_fallback`, still URGENT; [invalid request → 400](api-responses/08_invalid_request.txt) |

## C. Documentation and Reproducibility (10)
| # | Criterion | Evidence |
|---|---|---|
| C1 | Architecture diagram (3) | [`docs/architecture.png`](../architecture.png) |
| C2 | Repo, config, instructions (3) | [`README.md`](../../README.md), `.github/workflows/`, `app/samconfig.toml`, `infra/bootstrap.yaml` |
| C3 | Demo + evidence (4) | Video link: ______ ; this file |

## Notes on issues met during deployment (and how they were resolved)
- New AWS sign-up restricts the account to one Region (`ap-south-1`); all resources moved there.
- Bedrock on-demand token quotas were 0 and not adjustable, so the deployed FM is the Gemini API behind the Bedrock Guardrail (`ApplyGuardrail`).
- Training-job instance quota was 0, so training runs as a SageMaker Processing job.
- GitHub's OIDC `sub` claim now includes owner/repo IDs; the IAM trust policy accepts that format.
