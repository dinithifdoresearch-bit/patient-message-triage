## A. Model Deployment and Inference
| No. | Criterion | Evidence |
|---|---|---|
| A1 | Automated cloud ML pipeline | [model-build run](a1-model-build-run.png), [run history](a1-model-build-history.png), [pipeline steps](a1-pipeline-steps.png) |
| A2 | Registration gate + failure test | [CI gate rejects degraded model](a2-ci-gate-reject.png), [cloud pipeline ReleaseGateFailed](a2-cloud-gate-failed.png) |
| A3 | Registry, versioning, approval | [registry show (pending)](a3-registry-show.png), [approved](a3-registry-approved.png) |
| A4 | Separate CI/CD deployment workflow | [model-deploy run](a4-model-deploy-run.png), [deploy + verify records](a4-model-deploy-records.png), [record close-up](a4-deploy-record.png), [waiting for review](a4-deploy-approval-waiting.png), [approved + verify PASS](a4-deploy-approval.png) |
| A5 | Authenticated inference + deployed model verification | [403 then 200](a5-unsigned-403-and-signed-200.png), [HTTP 403](api-responses/00_unsigned_403.txt), [HTTP 200, model version 1](api-responses/01_urgent_chest_pain.txt) |
| A6 | Rollback strategy + verification | [decision note](../technical-decision-note.md) |

## B. Foundation Model Integration 
| No. | Criterion | Evidence |
|---|---|---|
| B1 | Managed FM integration + relevance | [Gemini reachable](b1-gemini-reachable.png), [urgent response](b1-urgent-response.png), [urgent chest pain](api-responses/01_urgent_chest_pain.txt), [routine cough](api-responses/02_routine_with_pii.txt), [stroke signs](api-responses/06_red_flag_ml_down.txt) |
| B2 | Output validation | [unsafe output corrected](api-responses/07_billing_unsafe_output.txt), [invalid output rejected](api-responses/07b_invalid_fm_output.txt) |
| B3 | Sensitive data / PII | [01 redaction](api-responses/01_urgent_chest_pain.txt), [02 redaction](api-responses/02_routine_with_pii.txt), [03 redaction](api-responses/03_prescription_fm_down.txt) |
| B4 | Output safety + guardrails | [dosing question blocked](api-responses/04_dosing_question.txt), [prompt injection blocked](api-responses/05_prompt_injection.txt), [unsafe output removed](api-responses/07_billing_unsafe_output.txt) |
| B5 | Safe dependency failure | [FM unavailable](api-responses/03_prescription_fm_down.txt), [ML endpoint unavailable](api-responses/06_red_flag_ml_down.txt), [invalid request → 400](api-responses/08_invalid_request.txt) |
