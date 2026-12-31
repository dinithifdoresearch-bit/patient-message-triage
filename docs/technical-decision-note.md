# Technical Decision Note

**Title:** Patient Message Triage 


## The Problem
An outpatient clinic receives patient portal messages that staff read by hand to decide who handles them. We need to route each message to the right queue quickly, protect personal data, and give nurses a short summary, without ever letting an AI reply to a patient unreviewed.

## Options Considered
* **Custom ML classifier (TF-IDF + logistic regression) on SageMaker + managed FM for summaries** – cheap, fast, explainable routing; FM only assists 【selected】
* **Foundation model only (FM classifies and summarises)** – simpler, but routing would depend on an external model and could not be gated or versioned
* **Rules only** – predictable, but misses the variety of real wording

## Rationale
* Routing is the safety-critical part, so it uses a versioned model that must pass a release gate and human approval
* TF-IDF + logistic regression trains in seconds and is easy to explain; model sophistication is out of scope
* Serverless SageMaker endpoint costs nothing when idle
* Gemini (`gemini-3.5-flash-lite`) was chosen as the managed FM because this new AWS account's Bedrock token quotas were 0 and not adjustable; the Bedrock Guardrail still checks its input and output, and Amazon Nova Lite on Bedrock remains a one-setting alternative

## Registration and Release Criteria
* Urgent-class recall ≥ 0.95 (missing an urgent message is the costliest error)
* Macro F1 ≥ 0.85 (all five queues must work)
* Test set ≥ 200 messages
* No drop of more than 0.02 versus the current approved model (fails closed if the baseline cannot be read)
* Passing models are registered as PendingManualApproval; a person approves them; only Approved versions can be deployed

## FM Safety Controls
* Personal details redacted before any model, log or FM sees the text
* Patient text wrapped as data to resist prompt injection
* Bedrock Guardrail: content filters, prompt-attack filter, denied topics (medication dosing, diagnosis), PII masking
* Output schema validation; invalid JSON retried once, then rejected
* Output safety check: leaked PII removed, unsafe replies replaced; urgent cases always use a fixed safe template
* Replies are drafts only; staff approval is required

## Failure Handling
* SageMaker endpoint down → message goes to human triage, or urgent if a red-flag rule matches
* Gemini or guardrail unavailable → triage still returned, marked degraded, safe template reply
* Low model confidence (< 0.60) → flagged for human review

## Rollback Strategy and Verification
* Every deployment runs a smoke test; on failure the endpoint returns automatically to its previous configuration
* Manual rollback: run `model-deploy` with `rollback`, or deploy an earlier Approved version
* Verification: `deploy_model.py verify` checks endpoint → model → registry version (Approved), reruns the smoke test, and confirms live responses report the expected model version


