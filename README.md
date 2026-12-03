# ReviewPulse

A sentiment analysis service for Amazon product reviews. ReviewPulse prepares a reproducible dataset, evaluates pretrained BERT sentiment models, fine-tunes the selected one, compares it with a TF-IDF baseline, tracks every experiment with MLflow, and serves the selected model through a FastAPI REST API. The service runs in Docker, is checked by GitHub Actions on every push, is deployed on Render, and watches its own traffic: it counts and times requests. Every experiment is logged to one shared MLflow server with role-based access control (see Project Focus).

**Status:** Milestone 2: containerisation, CI/CD, deployment and monitoring are in place. The Project Focus has three parts, all built and tested: a shared MLflow server with role-based access, an LLM compared across varying prompts, and BERT fine-tuning with cross-validation (see the last section). The Milestone 1 work (model evaluation, TF-IDF baseline, fine-tuning study and API) is documented below; see `docs/MILESTONE_1_COMPLETION.md` for its summary.

- **Live API:** https://reviewpulse-0j1b.onrender.com (interactive docs at `/docs`). *The service is suspended outside grading hours to save cost. The first request after a pause can take a minute or more: call `/health` first and wait until `/ready` answers 200.*
- **Container image:** [`ghcr.io/kashish598/reviewpulse`](https://github.com/Kashish598/ReviewPulse/pkgs/container/reviewpulse)
- **Image running in production:** `sha-dd0305d`
- **Redeploy, roll back, logs:** [RUNBOOK.md](RUNBOOK.md)

## Architecture

```mermaid
flowchart LR
    A[Amazon Polarity Dataset] --> B[prepare_data.py]
    B --> C[Train / Validation / Test CSVs]
    C --> D[Candidate Model Evaluation]
    D --> E[MLflow Experiment Tracking]
    D --> F[Selected nlptown BERT]
    F --> G[train_bert.py: Save Model Locally]
    G --> H[FastAPI: app.py]
    C --> I[evaluate_bert.py]
    H --> J[POST /predict]
    I --> K[Test Metrics and Predictions]
    C --> L[train_tfidf.py: TF-IDF Baseline]
    C --> M[finetune_bert.py: Fine-tuning on GPU]
    L --> E
    M --> E
    M --> N[Fine-tuned nlptown model]
    H --> P["/stats and log file"]
```

The API serves the fine-tuned BERT model when it is present locally (the pretrained model otherwise). Model selection is based on validation-set performance. The held-out test set is reserved for final evaluation. Fine-tuning runs on a GPU (Kaggle); everything else runs on a CPU. In production the API runs as a Docker image on Render (see CI/CD and Deployment).

## Technology Stack

- **Language:** Python 3.11
- **Data processing:** pandas, NumPy, Hugging Face Datasets
- **Machine learning:** scikit-learn, PyTorch, Transformers (fine-tuning needs a GPU; the Kaggle notebooks install what they need)
- **Experiment tracking:** MLflow 3.18.0, one shared server with basic auth and role-based access
- **API:** FastAPI, Pydantic, Uvicorn
- **Testing and code quality:** pytest, Ruff
- **Packaging and delivery:** Docker, GitHub Actions, GitHub Container Registry, Render
- **Monitoring:** Python `logging`, request and latency counters (`/stats`)

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Kashish598/ReviewPulse.git
cd ReviewPulse
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Prepare the dataset

```bash
python -m src.prepare_data
```

This downloads the Amazon Polarity dataset from Hugging Face, cleans the review text, creates the train, validation, and test splits, and writes the processed files to `data/processed/`.

### 5. Save the selected model locally

```bash
python -m src.train_bert
```

This downloads the selected pretrained model and tokenizer and saves them under `models/nlptown_sentiment/`. This step does **not** fine-tune the model.

### 6. Run the API

```bash
python -m uvicorn src.app:app --reload
```

Open the interactive API documentation at:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 7. Run tests and lint checks

```bash
python -m pytest -v
python -m ruff check .
python -m ruff format --check src tests scripts
```

### 8. Run it in Docker

One command builds the image and one runs it. The build downloads the fine-tuned model (about 640 MB) into the image, so allow some minutes the first time.

```bash
docker build --build-arg MODEL_HF_REPO=Musknnnn/nlptown-sentiment -t reviewpulse:local .
docker run --rm -p 10000:10000 -e PORT=10000 reviewpulse:local
```

Open http://localhost:10000/docs. In a second terminal, `docker ps` shows `(healthy)` in the STATUS column once the model has loaded.

Without settings the container saves requests to a local SQLite file inside the container, and does not label them. To switch those on, pass your settings from a `.env` file (copy `.env.example`; write values without quotes and without spaces around `=`):

```bash
docker run --rm -p 10000:10000 -e PORT=10000 --env-file .env reviewpulse:local
```

To run the published image instead of building it, use a pinned `sha-` tag (the tag running in production is listed at the top of this file):

```bash
docker run --rm -p 10000:10000 -e PORT=10000 ghcr.io/kashish598/reviewpulse:sha-<SHORT_COMMIT>
```

Add `--env-file .env` as above to switch on the database and the labeller.

## Dataset and Task

- **Dataset:** [`fancyzhx/amazon_polarity`](https://huggingface.co/datasets/fancyzhx/amazon_polarity)
- **Task:** Binary sentiment classification.
- **Labels:** `0` = negative, `1` = positive.
- **Model input:** The review `content` field. The `title` field is not used.
- **Random seed:** `42`.
- **Dataset revision:** Pinned in `src/common.py` to support reproducibility.

### Dataset Splits

| Split | Number of reviews | Purpose |
|---|---:|---|
| Training | 10,000 | Trains the TF-IDF baseline and the fine-tuned BERT; the pretrained BERT candidates do not use it |
| Validation | 1,000 | Candidate model selection |
| Test | 600 | Final held-out evaluation |

Training and validation examples are sampled from the official training split. Test examples are sampled from the official test split.

Sampling is not stratified. The data preparation pipeline removes missing or empty reviews, removes exact duplicates before sampling, and excludes test-pool reviews that also occur in the training pool. Text is otherwise preserved, including casing, punctuation, stop words, and emojis.


The dataset files are generated locally and are not required to be committed to the repository. The pinned dataset revision and random seed are used to make the preparation process reproducible.

## Model Selection

Three pretrained sentiment-analysis checkpoints were evaluated on the same validation set. Macro-F1 was the primary selection metric; accuracy was used as a secondary metric.

| Candidate | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|
| DistilBERT (`distilbert-base-uncased-finetuned-sst-2-english`) | 0.8910 | 0.8909 |
| RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment`) | 0.8970 | 0.8969 |
| **nlptown BERT (`nlptown/bert-base-multilingual-uncased-sentiment`)** | **0.9300** | **0.9298** |

The nlptown checkpoint was selected because it achieved the highest validation accuracy and macro-F1 among the evaluated candidates.

The selected checkpoint is a pretrained five-star sentiment model. ReviewPulse maps its output to binary sentiment labels as follows:

- 1, 2, and 3 stars → `negative`
- 4 and 5 stars → `positive`

The pretrained model is used as is for the candidate comparison and the first test evaluation. It is then fine-tuned (see Fine-Tuning below).

### MLflow Tracking

Experiments are tracked with MLflow:

| Experiment | Contents |
|---|---|
| `reviewpulse-bert-candidates` | The three candidate runs from `notebooks/bert_candidate_selection.ipynb` (Kaggle GPU), kept in the original Kaggle database `notebooks/kaggle_mlflow.db`. |
| `reviewpulse-bert` | The same three candidate runs copied into the repository's experiment (tag `source=kaggle_mlflow_db`), the run logged by `python -m src.train_bert`, and the fine-tuning runs (`finetune_<recipe>`, `finetune_selected_<recipe>`). |
| `reviewpulse-tfidf` | One run per TF-IDF classifier plus one for the selected model. |

Each candidate run records the model checkpoint, label-mapping policy, truncation setting, maximum sequence length (512) and the validation accuracy and macro-F1. `docs/mlflow_runs_summary.csv` is an export of the runs in `reviewpulse-bert`, including the three candidates, with their parameters, metrics and run IDs.

MLflow 3 no longer accepts the old `./mlruns` folder as a tracking location, so use a database backend. Set the tracking URI before running any script that logs to MLflow, and use the same value for `mlflow ui`.

Windows (PowerShell):

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///reviewpulse_mlflow.db"
mlflow ui --backend-store-uri sqlite:///reviewpulse_mlflow.db
```

macOS/Linux:

```bash
export MLFLOW_TRACKING_URI=sqlite:///reviewpulse_mlflow.db
mlflow ui --backend-store-uri sqlite:///reviewpulse_mlflow.db
```

The candidate runs were logged with MLflow 3.18.0, the version used by the project. The fine-tuning runs were logged on Kaggle, in `finetune_mlflow.db` and `scaling_mlflow.db`. Copy them into your local database with `scripts/merge_mlflow_runs.py`, which keeps each run's name, times, params and full epoch-by-epoch metric history (it does not copy the small files logged as artifacts, which are in `scaling_results.zip`). The source database is only read, and a run that was already merged is skipped, so running it twice is safe.

```bash
cp reviewpulse_mlflow.db ../reviewpulse_mlflow.backup.db       # back up first (PowerShell: Copy-Item)
python scripts/merge_mlflow_runs.py scaling_mlflow.db --dry-run  # list the runs, change nothing
python scripts/merge_mlflow_runs.py scaling_mlflow.db            # merge into reviewpulse-bert
python scripts/merge_mlflow_runs.py finetune_mlflow.db           # the first study's three recipes
mlflow ui --backend-store-uri sqlite:///reviewpulse_mlflow.db
```

MLflow databases and run artifacts are generated locally and are not committed. `docs/mlflow_runs_summary.csv` is a snapshot; re-export it after merging if it should include the fine-tuning runs. The validation metrics above and the CSV files in `docs/` are the reported comparison results.

## Held-Out Test Evaluation

The selected nlptown BERT model was evaluated once on the held-out test set of 600 reviews. These examples were not used for candidate selection or model tuning.

| Metric | Result |
|---|---:|
| Accuracy | 0.9283 |
| Macro-F1 | 0.9282 |
| Correct predictions | 557 / 600 |

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.91 | 0.96 | 0.93 | 302 |
| Positive | 0.95 | 0.90 | 0.93 | 298 |

### Confusion Matrix

Rows represent actual labels; columns represent predicted labels.

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 289 | 13 |
| Positive | 30 | 268 |

The model correctly classified 557 of the 600 test reviews. The final test accuracy was 92.8%, with a macro-F1 score of approximately 0.9282. A 95% confidence interval for the accuracy is roughly 90.8% to 94.9%. The model misses positive reviews (30) more often than negative ones (13), which is consistent with treating 3-star reviews as negative.

### Reproduce the Test Evaluation

After preparing the data and saving the model locally, run:

```bash
python -m src.evaluate_bert
```

This scores the pretrained model in `models/nlptown_sentiment/`; it is the baseline that the fine-tuned model is compared with.

The evaluation script runs inference on the held-out test split and saves `bert_test.csv` (predictions) and `bert_test_metrics.json` (accuracy, macro-F1 and confusion matrix) under `data/predictions/`. The test split should be evaluated once, with the final configuration.

## TF-IDF Baseline

A classical baseline is trained on the same data splits as the BERT models, so the two can be compared fairly. It uses TF-IDF features with one of three classifiers (linear SVM with calibrated probabilities, multinomial Naive Bayes, random forest). All three are fitted on the 10,000 training reviews, the best one is chosen on the 1,000 validation reviews (macro-F1, then accuracy), and only that model is scored on the 600 test reviews, once. It runs on a CPU and needs no GPU.

```bash
python -m src.train_tfidf               # trains, selects, saves the model, scores the test set
python -m src.train_tfidf --no-mlflow   # same, without MLflow tracking
```

Outputs:

- `models/tfidf_v1/`: `model.joblib` and `metadata.json` (not committed).
- `data/predictions/tfidf_test.csv`: row-by-row test predictions, in the same format as `bert_test.csv`.
- `data/predictions/tfidf_test_metrics.json`: test metrics of the selected model.
- MLflow experiment `reviewpulse-tfidf`: one run per candidate classifier (validation metrics, fit time, tags) plus one run for the selected model.

Selected model: linear SVM.

| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 | Test errors (of 600) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + linear SVM | 0.8730 | 0.8730 | 0.8683 | 0.8683 | 79 |
| nlptown BERT (no fine-tuning) | 0.9300 | 0.9298 | 0.9283 | 0.9282 | 43 |
| nlptown BERT, fine-tuned (final model, `lr1e5_ep1`, seed 44) | – | – | 0.9333 | – | 40 |

TF-IDF confusion matrix on the test set (rows are the true label, columns the prediction): `[[266, 36], [43, 255]]`. On the same 600 reviews, the pretrained BERT made 36 fewer errors than the baseline and the final fine-tuned model 39 fewer. Both models use the same split and seed, so the comparison is like for like. A row-by-row paired test needs `tfidf_test.csv`.

`MLFLOW_TRACKING_URI` should be set the same way as for BERT (see MLflow Tracking above), so both experiments are stored in the same database.

## Fine-Tuning

The selected nlptown model was fine-tuned on the training split, on a GPU (Kaggle, 2 × T4). Both scripts are in `src/`; the Kaggle notebooks in `notebooks/` run them end to end and log to MLflow.

**Method.** The 5-star output layer is kept. The training loss is the negative log-likelihood of the *mapped binary* probability (1–3 stars against 4–5 stars, computed with a log-sum-exp over the stars), so training matches how the model is scored and the saved model stays a drop-in replacement. Serving still takes the most likely star and maps it. Training uses AdamW (no weight decay on bias and LayerNorm), a linear warm-up (10%) and decay, gradient clipping at 1.0, fp16 on the GPU, batch size 16, maximum length 256 for training and 512 for evaluation. The best epoch is kept, chosen on validation. The test split is never used to choose anything.

### 1. Three recipes on 10,000 reviews

```bash
python -m src.finetune_bert                 # all three recipes, picks the best on validation
python -m src.finetune_bert --smoke         # tiny end-to-end check
```

| Recipe | Learning rate | Epochs | Best epoch | Validation accuracy | Validation macro-F1 |
|---|---:|---:|---:|---:|---:|
| Pretrained, no fine-tuning | – | – | – | 0.9300 | 0.9298 |
| **`lr1e5_ep2`** | 1e-5 | 2 | 1 | **0.9440** | **0.9440** |
| `lr2e5_ep3` | 2e-5 | 3 | 2 | 0.9380 | 0.9380 |
| `lr3e5_ep3_freeze6` (lower 6 layers frozen) | 3e-5 | 3 | 3 | 0.9330 | 0.9330 |

The three recipes are within 1.1 points of each other, which is inside the noise of a 1,000-review validation set, and one seed cannot say whether 0.944 is typical. The next study checks both.

### 2. Cross-validation and the final model

The three-recipe study used one seed, so a second study compared ten recipes with five-fold cross-validation on the 10,000 training reviews (validation and test sets untouched). A `cv_comparison` run summarises it; the MLflow experiment holds 61 runs. The best recipe by cross-validation was `lr1e5_ep4` (0.9293).

The model the API serves is recipe `lr1e5_ep1`, seed 44. Its test results, with the pretrained model for comparison:

| Model | Test accuracy | Correct (of 600) |
|---|---:|---:|
| Pretrained nlptown BERT | 0.9283 | 557 |
| Fine-tuned, final model (`lr1e5_ep1`, seed 44) | 0.9333 | 560 |

Across three seeds the test macro-F1 of this recipe was 0.9383, 0.9383 and 0.9333 (mean 0.9367). On a 600-review test set one accuracy has a standard error of about 1 point, so the gain over the pretrained model is small. The same 600 reviews are used to compare it with the LLM (see Project Focus).

All runs are logged to the shared MLflow server. The final model is registered as `ReviewPulse-BERT` version 1 with the alias `served`. Only a model card is registered (the path to the weights and their SHA-256 hash); the weights stay on disk and are not committed.

**Serving it.** The API serves the fine-tuned model when `models/nlptown_finetuned_v3/` exists, and otherwise falls back to the pretrained model in `models/nlptown_sentiment/` (with a warning in the log). Unzip the fine-tuned model so the folder looks like this, then start the API as usual:

```text
models/nlptown_finetuned_v3/
├── config.json, model.safetensors (or pytorch_model.bin), tokenizer files
└── metadata.json
```

`GET /health` shows which model was loaded (`"fine_tuned": true` for the fine-tuned model). To serve a different folder, set `REVIEWPULSE_MODEL_DIR` before starting the API. Model weights are not committed, so every teammate unzips the file locally.

## API Usage

Start the API:

```bash
python -m uvicorn src.app:app --reload
```

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness: the process is up. Answers at once and never loads the model. Names the model (and whether it is fine-tuned) once it is loaded. |
| GET | `/ready` | Readiness: 200 when the model is loaded, 503 (`loading` or `error`) otherwise. |
| POST | `/predict` | Sentiment for `{"text": "..."}` (1 to 5000 characters). Empty, blank, missing or over-long text gets HTTP 422. |
| GET | `/stats` | Request count, average API latency and average model latency, in total and per model with tokenize, inference and label-mapping times. Counts successful `/predict` calls; resets on restart. |
| GET | `/docs` | Interactive Swagger UI. |

### Sentiment prediction

```http
POST /predict
Content-Type: application/json
```

Example request:

```json
{
  "text": "I absolutely love this product. It works perfectly!"
}
```

The endpoint returns a sentiment prediction and its associated model score. The score is the confidence associated with the model's original star prediction; it should not be interpreted as a calibrated probability of the mapped binary sentiment.

> **Privacy.** Reviews sent to `/predict` are stored, together with the model's answer. Nothing else about the caller is stored. Do not send personal data.

Interactive request and response schemas are available through `/docs`.

### Example requests against the live service

```bash
curl https://reviewpulse-0j1b.onrender.com/health
curl https://reviewpulse-0j1b.onrender.com/ready
curl -X POST https://reviewpulse-0j1b.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Great product, works well."}'
curl https://reviewpulse-0j1b.onrender.com/stats
```

PowerShell:

```powershell
$H = "https://reviewpulse-0j1b.onrender.com"
Invoke-RestMethod "$H/health"
Invoke-RestMethod -Method Post -Uri "$H/predict" -ContentType "application/json" -Body '{"text":"Great product, works well."}'
Invoke-RestMethod "$H/stats" | ConvertTo-Json -Depth 5
```

## Monitoring

- **Request count and latency:** `/stats` returns `request_count`, `avg_api_latency_ms`, `avg_model_latency_ms` and a `per_model` block. The API time includes the model time, so it is always the larger.
- **Logs:** every component logs through Python's `logging` module to the console and to `logs/reviewpulse.log` (rotating, 5 MB, 5 backups). `LOG_LEVEL=DEBUG` also records what each stage received and returned. On Render the console output is in the service's Logs tab.

## CI/CD and Deployment

- **CI** (`.github/workflows/ci.yml`) runs on pushes to `main`, on pull requests, on version tags (`v*`) and manually: a **lint** job (`ruff check`, `ruff format --check`), a **test** job (`pytest`), and a **Docker build** job that needs both. On `main` and on tags the image is published to GitHub Container Registry as `sha-<short commit>`, `latest`, and the git tag.
- **Deployment:** Render runs the published image as a web service with health check path `/health`. The model needs about 1 GB of memory, so the service uses a 2 GB instance (Render's 512 MB free plan is too small). Image-backed services do not redeploy by themselves: a new image is deployed from the Render dashboard or with a deploy hook.
- **Redeploy and roll back:** see [RUNBOOK.md](RUNBOOK.md). Every image keeps its `sha-` tag, so an earlier version can be deployed again or run locally.

## Settings (environment variables)

Everything is optional locally. Copy `.env.example` to `.env` for a Docker run; on Render set them in the service's Environment tab. **Never commit `.env` or any key.**

| Variable | Purpose |
|---|---|
| `PORT` | Port to listen on (default 8000; Render sets its own; the Docker examples above use 10000). |
| `LOG_LEVEL`, `LIB_LOG_LEVEL`, `LOG_DIR` | Logging level for the app and for libraries (default `INFO`), log folder. |
| `MODEL_HF_REPO` | Hugging Face repo to fetch the fine-tuned model from (`Musknnnn/nlptown-sentiment`). Without it the public pretrained model is used. |
| `MODEL_URL`, `MODEL_SHA256` | Alternative source: a zip of the model folder and its checksum. |
| `REVIEWPULSE_MODEL_DIR`, `MODEL_PRELOAD` | Serve a model from another folder; `off` loads the model on the first request instead of at startup. |
| `DATABASE_URL`, `FEEDBACK_STORE` | Neon PostgreSQL connection string for saved requests (a SQLite file if unset); `off` stops saving. |
| `GROQ_API_KEY`, `LABEL_ENABLED`, `LABEL_DAILY_CAP`, `LABEL_MIN_INTERVAL_SECONDS`, `LABEL_POLL_SECONDS`, `LABEL_MODEL`, `LABEL_MAX_TOKENS` | LLM labeller: key (it stays off without one), switch, daily call limit, pacing, model. |

## Shared Code (`src/common.py`)

| Component | Purpose |
|---|---|
| `load_split(name, sample=False)` | Loads a prepared dataset split. |
| `compute_metrics(y_true, y_pred)` | Computes macro-F1, accuracy, and confusion matrix. |
| `Predictor`, `Prediction` | Shared interface and prediction representation for model adapters. |
| `write_predictions(...)`, `read_predictions(...)` | Writes and reads prediction CSV files. |
| `MLFLOW_BERT_EXPERIMENT` | Shared MLflow experiment name for BERT experiments. |

Predictions use the columns `row_id`, `label_true`, `pred`, and `score`.

## Repository Layout

```text
ReviewPulse/
├── .github/
│   └── workflows/
│       └── ci.yml             # lint, test, Docker build and publish
├── data/
│   ├── sample/                # Small test fixtures, if included
│   ├── processed/             # Generated dataset splits (not committed)
│   ├── predictions/           # Evaluation predictions and metrics
│   └── reference/             # Drift reference snapshot (kept, no longer used by the API)
├── docs/                      # data report, MLflow summary, Milestone 1 report
├── notebooks/                 # Kaggle notebooks (candidate selection, fine-tuning, seeds and size) and the candidate MLflow database
├── models/                    # Locally saved model weights (not committed)
├── src/
│   ├── app.py                 # FastAPI service
│   ├── common.py
│   ├── prepare_data.py
│   ├── train_bert.py, evaluate_bert.py, bert_model.py
│   ├── train_tfidf.py, tfidf_model.py
│   ├── finetune_bert.py       # three fine-tuning recipes (GPU)
│   ├── finetune_scaling.py    # earlier seeds x training size study (GPU)
│   ├── logging_config.py, monitoring.py
│   ├── drift.py, alerts.py    # drift detector and email alert (kept with their tests, not connected to the API)
│   ├── feedback_store.py, labeler.py, retrain.py
├── scripts/                   # model fetch, healthcheck, labeller validation, LLM prompt evaluation, benchmark, requirements check, MLflow merge, earlier drift tools
├── tests/
├── Dockerfile, .dockerignore
├── requirements.txt, requirements-serve.txt, pyproject.toml
├── .env.example
├── README.md, RUNBOOK.md, CONTRIBUTION.md, AI_USAGE.md, LICENSE
```

Generated dataset splits, model weights, virtual environments, MLflow run artifacts, and local database files should not be committed unless explicitly required for a particular deliverable.

## Team Workflow

- Use descriptive branches such as `feat/...`, `fix/...`, and `infra/...`.
- Open a pull request for changes and obtain approval from another team member before merging into `main`.
- Run Ruff and pytest before pushing changes.
- CI runs `ruff check`, `ruff format --check src tests scripts` and `pytest`, then builds the Docker image. A pull request needs a green run and one approval.
- Add new dependencies to `requirements.txt` with pinned versions in the same change that introduces them. If the API needs them at run time, add the same pins to `requirements-serve.txt` too (`scripts/check_requirements_sync.py` checks that both files agree).
- Do not commit API keys, virtual environments, generated model weights, or local MLflow artifact directories.

## Tests

Run the complete test suite:

```bash
python -m pytest -v
```

The tests cover data preparation, shared utilities, the BERT and TF-IDF model adapters, TF-IDF MLflow logging, the FastAPI endpoints (including `/ready` and `/stats`), logging, request and latency monitoring, the drift and alert modules (kept, not connected to the API; mocked mail server), the request store (without a real database), the model fetch script and the requirements check, and the pure logic of the two fine-tuning scripts (configs, selection rules, the extended training set, statistics, job splitting, MLflow replay). The tests that need PyTorch are skipped when it is not installed, so CI does not need a GPU; the training itself is checked by the smoke test (`--smoke`) in the Kaggle notebooks.

## Additional Documentation

- `RUNBOOK.md`: how to check, redeploy and roll back the service, run an older image locally, and find the logs.
- `CONTRIBUTION.md`: team responsibilities and contributions.
- `AI_USAGE.md`: disclosure of AI-assisted development and review.
- `docs/MILESTONE_1_COMPLETION.md`: what was delivered in Milestone 1, how it is structured, the results and the known limitations.
- `LICENSE`: MIT.

## Project Focus

The focus has three connected parts: (1) a shared MLflow server with role-based access, (2) an LLM compared across varying prompts, and (3) BERT fine-tuning with cross-validation. All three log to the same MLflow server.

### 1. MLflow with role-based access

**The problem.** We have all asked a teammate for the notebook they ran on Kaggle or Colab, arranged everything on GitHub, and then reopened a notebook to find the exact metrics of one run.

**The solution.** One place to create experiments, run many configurations and keep every metric and artifact together. Open MLflow, pick the experiment, and view the run and its details. The interesting part is who may do what: the team shares one MLflow 3.18.0 server with basic auth and role-based access.

**Roles.** Nobody has any permission by default (`default_permission = NO_PERMISSIONS`). Three roles grant access:

| Role | Who | Allows |
|---|---|---|
| `team-reader` | everyone | READ on experiments and registered models |
| `llm-contributor` | Kashish, Abdullah | EDIT on the LLM experiment |
| `muskan-registry` | Muskan | MANAGE on registered models, workspace USE |

A request with no login gets 401; a logged-in user without permission gets 403.

**The gap we found and fixed.** Without workspaces, MLflow's create check lets any logged-in user create experiments and models, and the creator gets MANAGE. Our first full check passed 24 of 26 for this reason. Starting the server with `--enable-workspaces` and giving workspace USE only to the `muskan-registry` role closed it: 26 of 26 pass.

**Network.** The server runs on Muskan's laptop on a private network (a phone hotspot, with a firewall rule for TCP port 5000 on the Private profile only). Plain HTTP with basic auth is acceptable only because the network is private. Campus Wi-Fi is classed Public on Windows, so it is not used. We run our own server because DagsHub's free access control is too coarse for per-person roles.

**Checks.** `test_rbac.py` runs 26 permission checks (26 of 26 pass on 4 Dec 2026). `demo_rbac.py` runs the demonstrations shown in the presentation and writes `demo_evidence.txt`. These scripts are in the `mlflow-server/` folder of this repository. The server itself runs on Muskan's laptop, and its databases, auth config with the real passwords, and virtual environment are kept out of Git (see `mlflow-server/.gitignore`).

**Connecting as the grader (read-only).** The `grader` user can view every experiment, run, model and prompt but cannot create, edit or delete anything (checks 14 to 19 and 22 to 26 in `test_rbac.py`). The server is only up while Muskan's laptop is on and on the hotspot, so ask the team for the address `<HOST:5000>` and the grader password, which are given in the submission notes and not stored in this repository. Then, in a browser, open `http://<HOST:5000>` and log in as `grader`. From PowerShell:

```powershell
$env:MLFLOW_TRACKING_URI = "http://<HOST:5000>"
$env:MLFLOW_TRACKING_USERNAME = "grader"
$env:MLFLOW_TRACKING_PASSWORD = "<grader password>"
python -c "import mlflow; print([e.name for e in mlflow.search_experiments()])"
```

A wrong or missing login returns 401. A read-only user trying to change something returns 403. If the server is offline, `mlflow-server/demo_evidence.txt` and `mlflow-server/rbac_test_log.txt` hold the saved results of the demonstration and of the 26 checks.

**Registries.**

- Model registry: `ReviewPulse-BERT` version 1, alias `served` (a model card with the weights' path and SHA-256 hash).
- Prompt Registry: `reviewpulse-minimal` version 1, alias `winner`, tagged with the model, test accuracy, McNemar p-value, evaluation script and git commit.

### 2. LLM with varying prompts

Six prompts were compared with `openai/gpt-oss-20b` on Groq, on a fixed 400-review subset of the validation set (fingerprint `775c978041281828`). The winner, `minimal`, was scored once on the 600 test reviews (`scripts/eval_winner_test.py`, branch `feat/llm-prompt-eval`, commit `d4f754a`):

| | Accuracy | Correct (of 600) |
|---|---:|---:|
| LLM, prompt `minimal` | 0.9633 | 578 |
| Served BERT | 0.9333 | 560 |
| Pretrained BERT | 0.9283 | 557 |

Against the served BERT: both right on 553 reviews, BERT only on 7, the LLM only on 25, both wrong on 15 (exact McNemar p = 0.0021). The LLM run used 124,202 tokens, took 402 s and gave no invalid answers. It is more accurate but slower and costlier per review than the BERT model, which is why the BERT model serves the API.

### 3. BERT fine-tuning with cross-validation

Ten fine-tuning recipes were compared with five-fold cross-validation on the 10,000 training reviews, and every run is logged to the shared MLflow server (61 runs in the experiment, including a `cv_comparison` summary run). The best recipe by cross-validation was `lr1e5_ep4` (0.9293). The model the API serves is recipe `lr1e5_ep1`, seed 44: test accuracy 0.9333 (560 of 600), against 0.9283 for the pretrained model. Across three seeds its test macro-F1 was 0.9383, 0.9383 and 0.9333 (mean 0.9367). It is registered as `ReviewPulse-BERT` version 1 with the alias `served`. Details are in Fine-Tuning above.

**Drift detection (removed).** An earlier version of the API also compared incoming reviews with the training data and emailed an alert, with a `/drift` endpoint. It was left out of scope: the endpoint and its wiring are removed. `src/drift.py`, `src/alerts.py` and their tests stay in the repository but nothing in the API calls them.