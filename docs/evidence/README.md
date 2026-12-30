# Evidence (one item per rubric criterion)

Put screenshots in this folder, or links to GitHub Actions runs and the demo video, and tick each item when it's done.

## A. Model Deployment and Inference (50)
| # | Criterion | Evidence to capture | Link / file |
|---|---|---|---|
| A1 | Automated cloud ML pipeline (10) | Studio → Pipelines → `patient-triage-training-pipeline` graph of a **Succeeded** execution; `model-build` Actions run | |
| A2 | Registration gate + failure test (10) | (a) `ml/local_pipeline.py --simulate-bad-model` terminal output showing **REJECT**; (b) `ci.yml` run with the "rejects a degraded model" step; (c) cloud execution ending at **ReleaseGateFailed** with its error message | |
| A3 | Registry, versioning, approval (10) | Studio model registry listing versions/statuses; `registry.py show N` output with metrics; approval note | |
| A4 | Separate CI/CD deployment workflow (10) | `model-deploy` run with the `production` environment approval, deployment record and smoke test PASS; `.github/workflows/model-deploy.yml` | |
| A5 | Authenticated inference + deployed model verification (7) | 403 for unsigned request; 200 for signed request showing `modelVersion`; `deploy_model.py verify` output | |
| A6 | Rollback strategy + verification (3) | Decision note section; endpoint tags (`previous-model-version`); optional `action=rollback` run | |

## B. Foundation Model Integration (40)
| # | Criterion | Evidence | Link / file |
|---|---|---|---|
| B1 | Managed FM integration + relevance (10) | Live response for `01`/`02` with summary + key symptoms + draft reply | |
| B2 | Output validation (8) | `--fault fm_invalid_output` → `INVALID_OUTPUT` after 2 attempts; `tests/test_validation.py` run | |
| B3 | Sensitive data / PII (8) | `entitiesRedacted` in responses; CloudWatch log without message text; guardrail PII config | |
| B4 | Output safety + guardrails (8) | `04_dosing_question` (denied topic / reply replaced); `05_prompt_injection`; `--fault fm_unsafe_output` | |
| B5 | Safe dependency failure (6) | `--fault fm_unavailable` and `--fault ml_unavailable` responses (`degraded: true`) | |

## C. Documentation and Reproducibility (10)
| # | Criterion | Evidence |
|---|---|---|
| C1 | Architecture diagram (3) | `docs/architecture.png` |
| C2 | Repo, config, instructions (3) | `README.md`, workflows, `samconfig.toml`, `infra/bootstrap.yaml` |
| C3 | Demo + evidence (4) | Video link: ______ ; this file |
