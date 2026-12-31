# Demo video – script and shot list (hard limit 5:00)

The spoken text below is written in full sentences. It is about 620 words, which takes about 4:40 at a steady pace (about 135 words per minute), including the time commands take to run.
Each section lists **what is on screen**, **what you do**, and **what you say**.

---

## Before you press record (10 minutes)

**Open these browser tabs, in this order:**
1. `data/synthetic/patient_messages.csv` on GitHub, and `docs/architecture.png` on GitHub (repository → docs → architecture.png)
2. GitHub **Actions → model-build** (list showing run #5 green and run #6 red)
3. GitHub **model-build #6** → run-pipeline → *Upsert and run SageMaker pipeline* expanded and scrolled to the bottom (ReleaseGateFailed)
4. GitHub **model-deploy #2** summary, scrolled to *Deployment protection rules* (approved for production) with the verify record above it
5. **AWS CloudShell** (Mumbai, `ap-south-1`)

**In CloudShell, run this once before recording** (so the endpoint is warm and commands are ready):
```bash
cd ~/patient-message-triage
URL=https://7z0k8ukid9.execute-api.ap-south-1.amazonaws.com/dev/triage
python3 scripts/call_api.py --url $URL --region ap-south-1 --file data/test_requests/07_billing.json > /dev/null
clear
```

**Recording settings:** full screen, 1080p, browser zoom 110–125% so text is readable, CloudShell font larger
(gear icon → font size). Close notifications. Use any recorder (OBS, Windows Game Bar `Win+Alt+R`, Mac `Cmd+Shift+5`, or Zoom/Teams record).

**Tip:** CloudShell output is long. After each command, scroll so the lines you talk about are visible, or pipe
through `| head -40`.

---

## 1. Introduction, data and architecture (0:00 – 1:00)

**Screen:** first `data/synthetic/patient_messages.csv` on GitHub (a few rows visible), then the architecture diagram.
**Do:** show the CSV while talking about the data; switch to the diagram for the architecture paragraph and move the mouse along it from left to right.

> "Hello, my name is [your name], and this is my Applied AI Deployment prototype, which triages patient portal messages for an outpatient clinic.
>
> I did not use any real patient data. I wrote a Python script that generates three thousand synthetic patient messages, and every name, phone number, identity number and medical record number in them is fabricated. Each message is labelled with one of five queues: urgent clinical, routine clinical, prescription, appointment, or billing. About forty-five percent of the messages contain fake personal details so that redaction can be tested. The pipeline redacts these details and then splits the data into training, validation and test sets.
>
> A message arrives through an authenticated API, and personal details are removed first. A custom machine-learning model, trained in an Amazon SageMaker pipeline, routes it to a queue. Then Google Gemini, protected by an Amazon Bedrock Guardrail, writes a summary for the nurse and a draft reply, which a staff member must approve."

---

## 2. Training pipeline and release gate (1:00 – 1:50)

**Screen:** tab 2 (model-build runs list), then tab 3 (run #6 bottom).
**Do:** point at run #5 (green) and run #6 (red); then switch to tab 3 and highlight the ReleaseGateFailed line.

> "Training is automated with GitHub Actions and a SageMaker pipeline, which preprocesses the data, trains a TF-IDF and logistic-regression classifier, evaluates it on a held-out test set, and applies a release gate.
>
> The gate requires urgent recall of at least zero point nine five, because missing an urgent message is the most dangerous mistake. It also requires a macro F1 of at least zero point eight five, enough test data, and no regression against the approved model.
>
> Run five passed with an urgent recall of one and a macro F1 of zero point nine seven, so the model was registered. In run six, I trained a deliberately degraded model. The gate rejected it, the pipeline stopped at ReleaseGateFailed, and no model version was registered."

---

## 3. Registry, approval and separate deployment (1:50 – 2:35)

**Screen:** CloudShell, then tab 4 (model-deploy #2).
**Do:** in CloudShell run:
```bash
python3 ml/scripts/registry.py --region ap-south-1 show 1
```
then switch to tab 4 and point at the approval row and the verify record.

> "A registered model does not go live automatically. Version one started as Pending Manual Approval, and the registry shows its gate decision, its metrics and the Git commit that trained it. I reviewed the results and approved it.
>
> Deployment is a separate workflow that only deploys approved versions, and it requires a reviewer's approval in a GitHub production environment. It deployed version one to a serverless SageMaker endpoint, ran a smoke test, and confirmed that the live endpoint serves version one. If a smoke test fails, it rolls back automatically."

---

## 4. Authenticated inference (2:35 – 3:25)

**Screen:** CloudShell.
**Do:** run, one at a time:
```bash
python3 scripts/call_api.py --url $URL --region ap-south-1 --message "I need a refill" --unsigned
python3 scripts/call_api.py --url $URL --region ap-south-1 --file data/test_requests/01_urgent_chest_pain.json
```
Scroll to show `queue`, `modelVersion`, `entitiesRedacted`, `summary`, `patientReplyDraft`.

> "The API uses AWS IAM authentication, so this unsigned request is rejected with a 403 error.
>
> This signed request contains a name, a record number and a phone number, and it returns 200. Model version one classified it as urgent clinical, and all three personal details were redacted before any model saw them. Gemini wrote a useful summary for the nurse, but because the case is urgent, the patient reply is a fixed, safe template that tells them to call 1990 or go to the emergency unit."

---

## 5. Foundation-model safety (3:25 – 4:05)

**Screen:** CloudShell.
**Do:** run:
```bash
python3 scripts/call_api.py --url $URL --region ap-south-1 --file data/test_requests/04_dosing_question.json | grep -E '"status"|patientReplyDraft'
python3 scripts/call_api.py --url $URL --region ap-south-1 --file data/test_requests/07_billing.json --fault fm_unsafe_output | grep -E 'safetyActions' -A4
```

> "When a patient asks how many tablets to take, the Bedrock Guardrail blocks the request because medication dosing is a denied topic. Prompt-injection attempts are blocked in the same way.
>
> Here I inject an unsafe model output that contains a name, a phone number, a diagnosis and a dose. The validator removes the personal details and replaces the unsafe reply with a safe template. Invalid JSON is retried once and then rejected."

---

## 6. Failure handling (4:05 – 4:30)

**Screen:** CloudShell.
**Do:** run:
```bash
python3 scripts/call_api.py --url $URL --region ap-south-1 --file data/test_requests/03_prescription_refill.json --fault fm_unavailable | grep -E '"degraded"|"queue"|"status"'
python3 scripts/call_api.py --url $URL --region ap-south-1 --file data/test_requests/06_red_flag_override.json --fault ml_unavailable | grep -E '"queue"|"source"|redFlags' -A1
```

> "Routing never depends on the foundation model. When Gemini is unavailable, the message is still routed, marked as degraded, and given a safe reply. When the SageMaker endpoint is unavailable, red-flag rules still send these stroke symptoms to the urgent queue."

---

## 7. Close (4:30 – 4:40)

**Screen:** GitHub repository home page (README).

> "The repository contains the code, the pipelines, the workflows, the decision note with the release criteria and rollback strategy, and all of the evidence. Thank you for watching."

---

## If you run over 5:00
Cut these first: the sentence about forty-five percent in section 1, the prompt-injection sentence in section 5, and the numbers in section 2 (they are visible on screen).

## If something goes wrong while recording
- **A command is slow (first call after a while):** keep talking; the serverless endpoint is warming up.
- **Gemini returns `UNAVAILABLE` unexpectedly:** say "this also shows the fallback working" and continue.
- **You make a mistake:** pause two seconds, then repeat the sentence. Trim it afterwards, or simply re-record that section.
