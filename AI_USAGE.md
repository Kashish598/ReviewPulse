# AI Usage

This file discloses how AI tools were used in ReviewPulse. Each team member has their own section. The team is responsible for everything committed, whether or not an AI helped to write it.

## Member: Kashish Anil Kumar

**Tool:** Claude (Anthropic), used through the Claude app with a coding sandbox. Sessions on 5 to 6 November 2026.

### What AI was used for

| Area | How AI helped | Files or outputs |
|---|---|---|
| Planning | Read the course project document and the Milestone 1 work plan, listed the requirements with the LLM part removed, and reviewed the repository and the BERT branch against them (split sizes, MLflow runs, leftover LLM code, missing documents). | Not committed |
| Debugging | Read the failed CI log, identified a ruff import-sorting error in the BERT candidate notebook, and suggested the fix. | Lint fix on `fix/bert-evidence` |
| Documentation | Drafted `CONTRIBUTION.md` and the structure of this file, and suggested README clean-up of leftover LLM wording. | `CONTRIBUTION.md`, `AI_USAGE.md` |

### What AI did not do

- The team made the decisions: the dataset and splits, the BERT-plus-TF-IDF-baseline plan, and which checkpoint to serve.
- AI did not produce or estimate any reported metric. Results come from the team's own runs.
- AI had no network access to the repository. It worked only from zip files and screenshots supplied by Kashish, and could not run the project's tests (the packages are not installed in its sandbox).

### How the output was checked

- Suggested fixes were pushed on a branch, and CI (ruff and pytest) passed on the pull request before it was merged by a teammate.
- AI's review findings were checked against the repository and the course document by Kashish.
- scripts/eval_prompts_mlflow.py was drafted with Claude (Anthropic). Before the first real run it was tested only against stubs, not against the live Groq or MLflow servers. Reviewed by Abdullah.

## Member: Abdullah Khalid and Muskan Pawan

The text below is the account these two members provided. Split it into one section per person if each used AI differently.

**Tool:** Claude (Anthropic), used through the Claude app with a coding sandbox. Sessions on 5 to 6 November 2026.

### What AI was used for

| Area | How AI helped | Files or outputs |
|---|---|---|
| Planning | Compared the repository and notebook with the Milestone 1 work plan and listed what was done, what was left, and where the repo differed from the plan (split sizes, MLflow experiment names, leftover LLM code). | Not committed |
| TF-IDF baseline | Drafted the TF-IDF predictor, the training script (three classifiers, selection on validation, one test run) and the MLflow tracking for it, plus their unit tests. | `src/tfidf_model.py`, `src/train_tfidf.py`, `tests/test_tfidf_model.py`, `tests/test_tfidf_mlflow.py` |
| MLflow | Explained the Kaggle-notebook workflow. Wrote a one-off script to copy the three candidate runs from the Kaggle database into `reviewpulse-bert`. The script was run once and then deleted. | `docs/mlflow_runs_summary.csv` was exported after that run |
| Documentation | Rewrote the README sections for the 600-review test results and MLflow tracking. Drafted the original version of this file. | `README.md`, `AI_USAGE.md` |
| Presentation | Built the Milestone 1 status deck from the repository, the notebook output and the work plan. | Slide deck (not in the repository) |
| Code review | Suggested fixes for the API adapter, evaluation script, tests and README mismatches. | Changes made in the pull requests |

### What AI did not do

- The three-candidate BERT experiment was written and run by the team on Kaggle, and the model was selected from its validation results.
- The team decided the data splits (10,000 / 1,000 / 600) and the label-mapping policy.
- All reported metrics come from the team's own runs (`bert_test_metrics.json`, the MLflow runs). AI did not supply or estimate any result.
- AI-written code was not run against the real `transformers` and MLflow packages in its sandbox. It was run locally by the team, with `python -m pytest -v` and `python -m ruff check .`.

### How the output was checked

- Test and lint runs on the members' machines before committing.
- Numbers in the README and slides recomputed from `bert_test.csv` and the MLflow exports.
- Pull requests reviewed by a different team member before merging.

### Limits and corrections

- One early patch set conflicted with a teammate's newer code and was discarded. Patches were then redone against the current files.
- An early claim that a missing `mlruns` folder was a problem was wrong and was corrected.
- AI-written TF-IDF results are not reported until the code has been run on the project data.

## Review statement

All AI-suggested code and text was read, run and reviewed by the group before being committed. Every member can explain any part of the codebase, including parts they did not write.

# AI Usage — Milestone 2

This document records how AI tools were used by each team member during Milestone 2. It distinguishes AI-generated assistance from work carried out and checked by the team members.

---

## Member: Kashish Anil Kumar

**Tool:** Claude (Anthropic).

### What AI was used for

| Area | How AI helped | Files or outputs |
|---|---|---|
| Latency monitoring and health endpoints | Supplied a starting implementation for the latency-monitoring and health-check work. The supplied kit had not been tested against the API by its author. | `src/app.py`, `src/bert_model.py`, `src/monitoring.py`, and three test files |
| Fine-tuned model loading | Explained why the API was serving the pretrained model rather than the fine-tuned model, identified the missing model directory as the issue, and explained what to check. | Guidance for checking `models/nlptown_finetuned_v2/` and `metadata.json` |
| Email alert configuration | Explained the `SMTP_USER`, `SMTP_PASSWORD`, and `ALERT_TO` variables and how to use a Gmail app password. No code was supplied for this task. | Email alert environment-variable configuration |
| Logging, drift detection, email alerts, and inference benchmark | Supplied code for these tasks as a kit. The code in the kit was AI-written; no part of that supplied code was written by a person. | `src/logging_config.py`, `src/drift.py`, `src/alerts.py`, `scripts/build_drift_reference.py`, `scripts/simulate_drift.py`, `scripts/benchmark_inference.py`, and their tests |
| Setup and Git help | Helped troubleshoot Windows setup issues, including the PowerShell execution-policy error, packages installing into global Python instead of `.venv`, and an interrupted `pip install`. Explained Git output and helped interpret test and Ruff output. | Setup instructions, Git commands, test output, and Ruff output |

### What AI did not do

- The initial latency-monitoring and health-check kit had not been run against the API by its author. I performed the API checks myself.
- For the email alert configuration task, AI explained the required settings and Gmail app password process; it did not provide code.
- AI did not carry out the repository operations on my behalf. I created the branches, commits, and pull requests and ran the commands myself.

### How the output was checked

- Copied the supplied files into the repository and ran the full test suite: **348 passed, 22 skipped**.
- Ran the API with both the pretrained and fine-tuned models and checked `/health`, `/ready`, and `/stats`.
- Downloaded the fine-tuned weights from the team's Hugging Face repository, checked `metadata.json` (`fine_tuned: true`, `run_name: r6000_seed43`), and confirmed that `/health` reported the fine-tuned model.
- Ran Ruff and pytest on the logging, drift, alert, and benchmark work.
- Ran the inference benchmark on my machine and sent a real alert email, which arrived.
- Ran each setup and Git command myself and compared the advice with the instruction file. Where I was unsure about setup, I followed the instruction file.


---

## Member: Abdullah Khalid

**Tool:** Claude (Anthropic)

### What AI was used for

| Area | How AI helped | Files or outputs |
|---|---|---|
| Docker image | Helped draft and refine the multi-stage CPU-only PyTorch Dockerfile, non-root user setup, `/health` healthcheck, `PORT` binding, and serving dependencies. | `Dockerfile`, `.dockerignore`, `requirements-serve.txt` |
| Model weights in the container | Assisted with drafting the model download script and unit tests to fetch fine-tuned weights at container startup/build time. | `scripts/fetch_model.py` and its tests |
| CI pipeline | Helped troubleshoot the GitHub Actions workflow for linting, testing, Docker builds, and GHCR publishing (`sha-<short>`, `latest`, and Git tags). | `.github/workflows/` CI workflow |
| Render deployment | Provided guidance for deploying the GHCR image on Render and verifying the `/health` endpoint. | Render service configuration (no PR) |
| Runbook | Helped refine operational redeploy, rollback, and smoke-test instructions after peer review. | `RUNBOOK.md` |

### What AI did not do

- The selection of hosting platform had many issues so the decision was taken as a team. Ai helped with the commands but everything was ran and verified by me locally. All the results are legit and reviewed. The docker build and deployment was ran by me. AI was used to refine things and understand errors.

---

## Member: Muskan Pawan

**Tool:** Claude (Anthropic).

### What AI was used for

| Area | How AI helped | Files or outputs |
|---|---|---|
| Planning | Drafted the Milestone 2 task plan from the course document, split the work between the three members, and wrote the branch, commit, and pull request instructions for each member. | Task plan and instruction files (not committed) |
| Request store | Drafted the request store and its tests. | `src/feedback_store.py`, `tests/test_feedback_store.py` |
| LLM labeller | Drafted the labeller, retry and error handling, and validation script. After Groq retired the first model, helped change the labeller so an unusable answer is retried once and a bad key or missing model stops it without discarding anything. | `src/labeler.py`, `scripts/eval_labeler.py`, `tests/test_labeler.py`, `tests/test_eval_labeler.py` |
| Retraining | Drafted the retraining script, fresh-reviews demo script, and their tests. | `src/retrain.py`, `scripts/fresh_reviews.py`, `tests/test_retrain.py` |
| Docker and runbook | Suggested fixes for the Docker build after it timed out, including putting torch in its own layer, increasing the pip timeout, using serving requirements, and copying the drift reference. Checked the runbook's redeploy, rollback, and environment-variable steps against Render's documentation. | `Dockerfile`, `requirements-serve.txt`, `RUNBOOK.md` |
| Documentation | Compared the repository with the Milestone 2 requirements, identified README gaps (deployment section, Docker command, stale Project Focus status, placeholders, and port in the local Docker command), and drafted the Docker, deployment, and monitoring README sections. Also drafted the Project Focus section and the Milestone 2 part of `CONTRIBUTION.md`. | `README.md`, `CONTRIBUTION.md`, `AI_USAGE.md` |

### What AI did not do

- The team made the decisions: Render as the host, drift detection with an email alert as the Project Focus, Postgres for saved requests, Groq as the labeller, and where the model weights live.
- AI did not produce or estimate any reported result. The labeller accuracy (**96.8% on the 600 human-labelled test reviews**) comes from running `scripts/eval_labeler.py`, and the figures in `docs/labeler_eval.md` come from that run.
- AI could not reach the real services. I ran the request store against a real Postgres database and the labeller against the real Groq API, not in AI's sandbox.


# AI Usage — Project Focus

This section records how AI tools were used by each team member for the Project Focus (MLflow with role-based access, LLM experiments with varying prompts, and BERT fine-tuning with cross-validation). It distinguishes AI-generated assistance from work carried out and checked by the team members.

---

## Member: Muskan Pawan

**Tool:** Claude (Anthropic).

### What AI was used for

| Area | How AI helped | Files or outputs |
|---|---|---|
| MLflow server and RBAC | Explained MLflow basic auth and permissions, and drafted the scripts that create the users and roles and test them. Helped find why 24 of 26 checks passed (any logged-in user could create experiments and models) and what option fixed it. | `mlflow-server/create_users.py`, `setup_roles.py`, `test_rbac.py`, `demo_rbac.py`, `start_server.ps1` |
| Understanding RBAC in MLflow | Explained how MLflow basic auth, permissions, roles and workspaces work, so I could choose the three roles and understand why each check passes or fails. | Understanding only; no file |
| Shared server setup and debugging | Helped set up the shared server on my laptop (basic auth, the start script, the firewall rule and the hotspot network) and debugged connection and permission problems when teammates could not log in or got 401 and 403 errors. | `mlflow-server/start_server.ps1`, `start_server_lan.ps1`, firewall and network settings |
| Registries | Drafted the script that registers the winning prompt in the MLflow Prompt Registry and sets the `winner` alias, and the model registration script. | `mlflow-server/register_prompt.py`, `register_model.py` |
| LLM prompt winner | Drafted the script that scores the winning prompt once on the 600-review test set and compares it with the served BERT model (McNemar test). | `scripts/eval_winner_test.py` |
| Debugging and CI | Read the ruff, pytest and CI output, explained the failures, and suggested the fixes: line-length and format errors, the leftover `/drift` route, the tokenizer test errors, and excluding `mlflow-server` from lint. Explained the Git commands to use. | Fixes in `src/app.py`, `eval_winner_test.py`, `pyproject.toml`; Git and test commands |
| Drift removal | Listed every place the drift code was wired into `src/app.py` and suggested what to remove, and that `/stats` and `/metrics` were the same endpoint. | `src/app.py`, tests |
| Documentation | Rewrote `README.md` and `RUNBOOK.md` for the final project state (MLflow with RBAC, the registries, connecting as the grader) and helped structure `CONTRIBUTION.md` and this file. All the content was given by the team. | `README.md`, `RUNBOOK.md`, `CONTRIBUTION.md`, `AI_USAGE.md` |
| Presentation | Built the slides and the flow images from the structure and descriptions I gave it. Images of the flow make the project easier to explain during the presentation. | Slide deck (not in the repository) |

### What AI did not do

- The team made the decisions: MLflow with RBAC as the focus, running our own server instead of a hosted one, the three roles, the BERT recipes to compare, and which model is served.
- The fine-tuning and cross-validation runs were run by me. AI did not produce or estimate any reported result. Accuracy and F1 values come from the MLflow runs and from `scripts/eval_winner_test.py`.
- AI could not reach the MLflow server, which runs on my laptop. I ran every script and pasted the output back; the 26 of 26 result comes from my run of `test_rbac.py`.
- AI did not run Git for me. I made the branches, commits and pull requests.

### How the output was checked

- Ran `test_rbac.py` after each change to users, roles or server options, until 26 of 26 checks passed, and kept the output in `rbac_test_log.txt` and `demo_evidence.txt`.
- Ran `ruff check`, `ruff format --check` and `python -m pytest` locally (476 passed after the drift removal) and waited for CI to pass on the pull request.
- Checked the numbers in the README and slides against the MLflow runs.
- Searched the `mlflow-server` folder for typed-in passwords before committing. The scripts read passwords from environment variables or ask for them.

### Limits and corrections

- A first version of the `demo_rbac.py` fix used the wrong URL prefix and two variables that did not exist. It was corrected to use the script's own helpers.
- The pytest failures during the drift removal looked like a drift problem. Running the tests with the change stashed showed they were tokenizer errors in the BERT tests, not drift.
- An early version of the README and RUNBOOK used the wrong line endings and showed the whole file as changed. They were saved again to match the originals.

---

## Member: Abdullah Khalid

**Tool:** Claude (Anthropic).

### What AI was used for

| Area | How AI helped | Files or outputs |
|---|---|---|
| Understanding RBAC in MLflow | Explained how role-based access works in MLflow: users, permissions, and why I could log runs to the LLM experiment but only read the BERT results. | Understanding only; no file |
| LLM prompt design | Generated the `fewshot` and `sarcasm` system prompt templates entirely; both prompts were evaluated unchanged. | Logged to MLflow as `abdullah_fewshot` and `abdullah_sarcasm` (prompts not committed) |
| Troubleshooting network timeouts | At first I was logging to the MLflow server and sending the LLM requests at the same time over the phone hotspot. The connection was unreliable and the runs kept failing with network timeouts. I asked AI for alternatives, and used its suggestions to change how the runs were logged. | Changes to how the LLM experiment runs are logged |
| Presentation | Helped structure the content of my slides and make them more presentable. | Slides (not in the repository) |

### What AI did not do

- AI did not run the evaluations or fabricate any metrics. All scores (`96.75%` accuracy on `abdullah_fewshot` and `96.25%` accuracy on `abdullah_sarcasm`) come from my own runs against the 400-review validation subset (`775c978041281828`) via Groq (`openai/gpt-oss-20b`). The thought process was mine.
- I verified all MLflow parameters, metrics, tags, and artifacts (`predictions.csv`, `evaluation.json`, `prompt.txt`) directly in the tracking UI.

---

## Member: Kashish Anil Kumar

**Tool:** Claude (Anthropic)

### What AI was used for

| Area | How AI helped | Files or outputs |
|---|---|---|
| Understanding RBAC in MLflow | Explained how role-based access works in MLflow: users, permissions, and why I could log runs to the LLM experiment but only read the BERT results. | Understanding only; no file |
| Using the MLflow UI | Helped me understand and move around the MLflow UI: how to open experiments, runs and metrics, compare runs, and read the model and prompt registries. | Understanding only; no file |
| Troubleshooting | While connecting to the shared server, I ran into many errors, and AI helped me understand and resolve them. | Understanding and fixing errors only; no file |
| Presentation | Helped make my slides presentable. | Slides (not in the repository) |

### What AI did not do

- All decisions were made by the team and not by AI. AI was used to speed up the work and to understand the options.

---

## Review statement

All AI-suggested code and text was read, run and reviewed by the group before being committed. Every member can explain any part of the codebase, including parts they did not write.
