"""Score one LLM prompt on the fixed validation subset and log it as one MLflow run.

    python scripts/eval_prompts_mlflow.py --prompt-name B --prompt-file prompts/B.txt --limit 10
    python scripts/eval_prompts_mlflow.py --prompt-name B --prompt-file prompts/B.txt

Why
---
The prompts are compared on the same 400 validation reviews (stratified, fixed seed). The
600-review test set is NOT used here: only the winning prompt is scored on it, once, later.
The subset is redrawn on every machine and checked against a fingerprint, so nobody can
score a different set of reviews by accident.

What it does
------------
* Uses the labeller's Groq client (src/labeler.py) unchanged: temperature 0, one word answer,
  the same review format. Only the system prompt is replaced, by the text in --prompt-file.
  src/labeler.py is not edited.
* Saves every answer to a progress file as it goes, so a stop, a rate limit or the daily token
  budget never loses work. Run the same command again to resume.
* An unusable answer (not exactly negative or positive) counts as WRONG in the scores. The
  run records how many there were. Accuracy on usable answers only is logged too.
* Logs one run to the shared MLflow server, tagged with the logged-in username.

--limit N scores only the first N reviews of the subset and logs nothing. Use it to check that
the prompt and the key work before spending the real budget.

Needs in the environment: GROQ_API_KEY (never in a file), MLFLOW_TRACKING_URI (the server),
MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD. LABEL_MODEL, LABEL_MAX_TOKENS and
LABEL_REASONING_EFFORT are read as in src/labeler.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split  # noqa: E402

import src.labeler as labeler  # noqa: E402
from src.common import ID_TO_LABEL, PROCESSED_DIR, SEED, load_split  # noqa: E402
from src.labeler import (  # noqa: E402
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_INTERVAL,
    DEFAULT_MODEL,
    DEFAULT_REASONING_EFFORT,
    MAX_LABEL_CHARS,
    RETIRED_MODELS,
    AuthError,
    ConfigError,
    GroqClient,
    PermanentError,
    RateLimitError,
    TransientError,
    parse_label,
)

EXPERIMENT = "reviewpulse-llm-prompts"
SUBSET_SIZE = 400
EXPECTED_FINGERPRINT = "775c978041281828"
OUT_DIR = ROOT / "data" / "predictions" / "prompt_eval"
OK, INVALID, REFUSED = "ok", "invalid", "refused"
MAX_RETRIES = 5
MAX_WAIT_SECONDS = 300.0
DEFAULT_TOKEN_BUDGET = 180_000  # Groq free tier: 200,000 tokens a day, keep some room
NAME_TO_ID = {ID_TO_LABEL[i]: i for i in (0, 1)}


class Aborted(Exception):
    """The run cannot go on. Answers saved so far are kept."""


# ------------------------------------------------------------------------------ subset


def fingerprint(subset) -> str:
    ids = sorted(str(i) for i in subset["row_id"])
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:16]


def draw_subset():
    """The same 400 validation reviews on every machine: stratified, fixed seed."""
    validation = load_split("validation")
    _, subset = train_test_split(
        validation, test_size=SUBSET_SIZE, stratify=validation["label"], random_state=SEED
    )
    return subset.sort_values("row_id").reset_index(drop=True)


# ------------------------------------------------------------------------------ prompt


def make_builder(system_prompt: str):
    """Same message format as src/labeler.py, with a different system prompt."""

    def build(text: str) -> list[dict]:
        clean = text.replace("<review>", "").replace("</review>", "")[:MAX_LABEL_CHARS]
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"<review>\n{clean}\n</review>"},
        ]

    return build


def settings_key(prompt: str, model: str, effort, max_tokens: int) -> str:
    raw = json.dumps([prompt, model, effort, max_tokens])
    return hashlib.sha256(raw.encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------- answering


def load_progress(path: Path) -> dict:
    done: dict = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
            done[str(record["row_id"])] = record
        except (ValueError, KeyError, TypeError):
            continue
    return done


def ask(client, row_id: str, text: str, *, sleep, say) -> dict:
    failures = 0
    while True:
        started = time.perf_counter()
        try:
            result = client.complete(text)
        except RateLimitError as error:
            failures += 1
            wait = min(error.retry_after, MAX_WAIT_SECONDS)
            reason = f"rate limited, waiting {wait:.0f}s"
        except TransientError as error:
            failures += 1
            wait = min(30.0 * 2 ** (failures - 1), MAX_WAIT_SECONDS)
            reason = f"{error}, waiting {wait:.0f}s"
        except (AuthError, ConfigError) as error:
            raise Aborted(str(error)) from error
        except PermanentError as error:
            return {
                "row_id": row_id,
                "status": REFUSED,
                "label": None,
                "raw": str(error)[:80],
                "tokens": 0,
                "seconds": time.perf_counter() - started,
            }
        else:
            label = parse_label(result.raw)
            return {
                "row_id": row_id,
                "status": OK if label else INVALID,
                "label": label,
                "raw": result.raw[:80],
                "tokens": result.tokens,
                "seconds": time.perf_counter() - started,
                "finish_reason": result.finish_reason,
            }
        if failures >= MAX_RETRIES:
            raise Aborted(f"review {row_id}: gave up after {failures} tries ({reason})")
        say(f"  review {row_id}: {reason}")
        sleep(wait)


def run_reviews(client, reviews, progress_path: Path, *, interval, token_budget, sleep, say):
    """Answer every review without a saved answer. Stops cleanly at the token budget.

    Returns (results, stopped_for_budget).
    """
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    results = load_progress(progress_path)
    todo = [(rid, text) for rid, text in reviews if rid not in results]
    if results:
        say(f"Resuming: {len(results)} answers saved, {len(todo)} to go.")
    spent = 0
    last_call = None
    with progress_path.open("a", encoding="utf-8") as progress:
        for position, (rid, text) in enumerate(todo, start=1):
            if spent >= token_budget:
                say(f"Token budget of {token_budget} reached. Run the same command tomorrow.")
                return results, True
            if last_call is not None:
                wait = interval - (time.monotonic() - last_call)
                if wait > 0:
                    sleep(wait)
            record = ask(client, rid, text, sleep=sleep, say=say)
            last_call = time.monotonic()
            spent += int(record.get("tokens") or 0)
            results[rid] = record
            progress.write(json.dumps(record) + "\n")
            progress.flush()
            if position % 25 == 0 or position == len(todo):
                say(f"  {position}/{len(todo)} done, {spent} tokens spent in this run")
    return results, False


# ------------------------------------------------------------------------------ scores


def score(truth: list[tuple], results: dict) -> dict:
    """`truth` is (row_id, human label id). Unusable answers count as wrong."""
    y_true, y_pred, usable_true, usable_pred = [], [], [], []
    invalid = refused = 0
    for rid, human in truth:
        record = results[rid]
        if record["status"] == OK:
            predicted = NAME_TO_ID[record["label"]]
            usable_true.append(human)
            usable_pred.append(predicted)
        else:
            predicted = 1 - human  # an unusable answer is a wrong answer
            invalid += record["status"] == INVALID
            refused += record["status"] == REFUSED
        y_true.append(human)
        y_pred.append(predicted)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    total_tokens = sum(int(results[rid].get("tokens") or 0) for rid, _ in truth)
    return {
        "reviews": len(truth),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "usable_answers": len(usable_true),
        "invalid_answers": int(invalid),
        "refused_requests": int(refused),
        "accuracy_usable_only": (
            float(accuracy_score(usable_true, usable_pred)) if usable_true else None
        ),
        "confusion_matrix_rows_human_cols_predicted": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
        "total_tokens": total_tokens,
        "tokens_per_review": total_tokens / len(truth),
        "execution_seconds": float(sum(results[rid].get("seconds", 0.0) for rid, _ in truth)),
        "unusable_counted_as": "wrong",
    }


def write_local(out_dir: Path, subset, results: dict, summary: dict, meta: dict, prompt: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row_id", "human", "predicted", "status", "raw_answer", "tokens"])
        for rid, human in zip(subset["row_id"], subset["label"], strict=True):
            record = results[str(rid)]
            writer.writerow(
                [
                    rid,
                    ID_TO_LABEL[int(human)],
                    record["label"] or "",
                    record["status"],
                    record["raw"],
                    record.get("tokens", 0),
                ]
            )
    (out_dir / "evaluation.json").write_text(
        json.dumps({**meta, **summary}, indent=2), encoding="utf-8"
    )
    (out_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------ MLflow


def mlflow_ready(run_name: str, allow_duplicates: bool):
    """Check the server and login BEFORE any tokens are spent. Returns the mlflow module."""
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not uri.startswith("http"):
        raise SystemExit(
            "MLFLOW_TRACKING_URI is not set to the shared server (it must start with http). "
            "Without it the run would be logged to a local file nobody else can see."
        )
    if not os.environ.get("MLFLOW_TRACKING_USERNAME"):
        raise SystemExit("MLFLOW_TRACKING_USERNAME is not set. Set it to your own account.")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT)
    if not allow_duplicates:
        found = mlflow.search_runs(
            experiment_names=[EXPERIMENT],
            filter_string=f"tags.mlflow.runName = '{run_name}'",
            max_results=1,
        )
        if len(found) > 0:
            raise SystemExit(f"{run_name} is already in MLflow (use --allow-duplicates).")
    return mlflow


def log_run(mlflow, run_name: str, who: str, meta: dict, summary: dict, out_dir: Path, prompt: str):
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "logged_by": who,
                "stage": "llm_prompt_eval",
                "model_family": "llm",
                "prompt_name": meta["prompt_name"],
                "subset_fingerprint": meta["subset_fingerprint"],
            }
        )
        mlflow.log_params(
            {
                "prompt": prompt[:5900],
                "prompt_name": meta["prompt_name"],
                "model": meta["model"],
                "temperature": "0",
                "reasoning_effort": str(meta["reasoning_effort"]),
                "max_completion_tokens": meta["max_tokens"],
                "split": "validation",
                "subset_size": SUBSET_SIZE,
                "subset_seed": SEED,
                "subset_fingerprint": meta["subset_fingerprint"],
                "unusable_answers_counted_as": "wrong",
            }
        )
        metrics = {
            "accuracy": summary["accuracy"],
            "precision_macro": summary["precision_macro"],
            "recall_macro": summary["recall_macro"],
            "f1_macro": summary["f1_macro"],
            "invalid_answers": summary["invalid_answers"],
            "refused_requests": summary["refused_requests"],
            "total_tokens": summary["total_tokens"],
            "tokens_per_review": summary["tokens_per_review"],
            "execution_seconds": summary["execution_seconds"],
        }
        if summary["accuracy_usable_only"] is not None:
            metrics["accuracy_usable_only"] = summary["accuracy_usable_only"]
        mlflow.log_metrics(metrics)
        for name in ("predictions.csv", "evaluation.json", "prompt.txt"):
            mlflow.log_artifact(str(out_dir / name))
        return run.info.run_id


# ------------------------------------------------------------------------------- main


def build_client() -> tuple[GroqClient, str | None, int]:
    key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not key:
        raise SystemExit("Set GROQ_API_KEY in this window first (never write it in a file).")
    model = (os.environ.get("LABEL_MODEL") or "").strip() or DEFAULT_MODEL
    if model in RETIRED_MODELS:
        print(f"Warning: {model} was shut down by Groq. Use {DEFAULT_MODEL}.")
    effort = (os.environ.get("LABEL_REASONING_EFFORT") or DEFAULT_REASONING_EFFORT).strip().lower()
    effort = None if effort in {"", "none", "off"} else effort
    try:
        max_tokens = int(os.environ.get("LABEL_MAX_TOKENS") or DEFAULT_MAX_TOKENS)
    except ValueError:
        max_tokens = DEFAULT_MAX_TOKENS
    return (
        GroqClient(key, model, max_tokens=max_tokens, reasoning_effort=effort),
        effort,
        max_tokens,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Score one prompt and log it to MLflow.")
    parser.add_argument("--prompt-name", required=True, help="short name, e.g. B")
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=DEFAULT_MIN_INTERVAL)
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--limit", type=int, default=None, help="first N reviews, logs nothing")
    parser.add_argument("--no-mlflow", action="store_true", help="score and save locally only")
    parser.add_argument("--allow-duplicates", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="delete saved answers first")
    parser.add_argument("--expect-fingerprint", default=EXPECTED_FINGERPRINT)
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", args.prompt_name):
        raise SystemExit("--prompt-name may only use letters, digits, - and _ (max 30).")
    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    if not prompt:
        raise SystemExit(f"{args.prompt_file} is empty.")

    who = os.environ.get("MLFLOW_TRACKING_USERNAME", "unknown")
    run_name = f"{who}_{args.prompt_name}"
    logging_on = not (args.no_mlflow or args.limit)
    mlflow = mlflow_ready(run_name, args.allow_duplicates) if logging_on else None

    subset = draw_subset()
    found = fingerprint(subset)
    if len(subset) != SUBSET_SIZE or found != args.expect_fingerprint:
        raise SystemExit(
            f"Subset check failed: {len(subset)} reviews, fingerprint {found}, expected "
            f"{args.expect_fingerprint}. Stop and compare with the team before spending tokens."
        )
    print(f"Subset OK: {len(subset)} validation reviews, fingerprint {found}.")

    client, effort, max_tokens = build_client()
    labeler.build_messages = make_builder(prompt)  # GroqClient.complete looks this up at call time

    key = settings_key(prompt, client.model, effort, max_tokens)
    progress = PROCESSED_DIR / f"prompt_eval_{who}_{args.prompt_name}_{key}.jsonl"
    if args.fresh and progress.exists():
        progress.unlink()

    rows = list(zip(subset["row_id"].astype(str), subset["review_text"], strict=True))
    if args.limit:
        rows = rows[: args.limit]
    print(
        f"Prompt {args.prompt_name}, model {client.model}, {len(rows)} reviews, "
        f"one call every {args.interval:g} s (about {len(rows) * args.interval / 60:.0f} min)."
    )
    try:
        results, out_of_budget = run_reviews(
            client,
            rows,
            progress,
            interval=args.interval,
            token_budget=args.token_budget,
            sleep=time.sleep,
            say=print,
        )
    except Aborted as error:
        print(f"\nStopped: {error}\nAnswers so far are saved. Run the same command to resume.")
        return 1

    wanted = {rid for rid, _ in rows}
    if not wanted <= set(results):
        print(
            f"\nIncomplete: {len(wanted & set(results))} of {len(rows)} answered. "
            "Nothing logged."
        )
        return 0 if out_of_budget else 1

    truth = [
        (str(rid), int(human))
        for rid, human in zip(subset["row_id"], subset["label"], strict=True)
        if str(rid) in wanted
    ]
    summary = score(truth, results)
    shown = {k: v for k, v in summary.items() if k != "confusion_matrix_rows_human_cols_predicted"}
    print(json.dumps(shown, indent=2))
    if args.limit:
        print("\n--limit trial: nothing saved or logged.")
        return 0

    meta = {
        "prompt_name": args.prompt_name,
        "model": client.model,
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
        "subset_fingerprint": found,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "logged_by": who,
    }
    out_dir = OUT_DIR / f"{who}_{args.prompt_name}"
    write_local(out_dir, subset, results, summary, meta, prompt)
    print(f"\nSaved locally in {out_dir}")
    if logging_on:
        run_id = log_run(mlflow, run_name, who, meta, summary, out_dir, prompt)
        print(f"Logged to MLflow as {run_name} (run {run_id}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
