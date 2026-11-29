"""Final training of the recipes that cross-validation shortlisted, with seeds, then one test run.

Why
---
Cross-validation (`src/finetune_cv.py`) chooses a setting, not a model: its fold models were not
kept and each fold trained on 8,000 reviews. This step trains the shortlisted recipes on ALL
10,000 training reviews, with several seeds, and produces the model that can be served.

Protocol (decided before the results are known)
-----------------------------------------------
1. Finalists: the recipes that cross-validation could not tell apart, by default `lr1e5_ep4`
   (best mean) and `lr1e5_ep1` (about four times cheaper).
2. Every finalist is trained with every seed on the 10,000 training reviews. The weights after
   the LAST epoch are kept (same as in cross-validation), so a recipe with more epochs does not
   get more chances to look good on the validation reviews.
3. The 1,000 validation reviews choose the recipe: the highest mean macro-F1 over the seeds,
   except that the cheapest recipe wins when it is within one standard error of the best.
4. Only now is the 600-review test set used, once, and only for the chosen recipe. All its seeds
   are scored, so the report is a mean and a spread and not the luckiest seed.
5. The model to serve is the seed of the chosen recipe with the best VALIDATION macro-F1. Its test
   score is one of the scores already reported, so nothing is picked on the test set.
6. `select` refuses to run twice (it would be a second look at the test set) unless forced.
7. The result is compared with the pretrained model and with the current champion on the same
   600 reviews. The champion was trained on 40,000 reviews, so a gap is expected.

Two steps like `finetune_cv`:
    train   GPU. One JSON file and one model folder per (recipe, seed). No MLflow, no token.
    select  Choose, score the test set once, save the candidate model, optionally log to MLflow.
    log     Replay finished results into MLflow later (same code as `select --log-to`).

    python -m src.finetune_final train --smoke
    python -m src.finetune_final train
    python -m src.finetune_final select --log-to <MLflow address>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from dataclasses import asdict, replace
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import numpy as np

from src.common import (
    DATASET_REVISION,
    MODELS_DIR,
    PREDICTIONS_DIR,
    compute_metrics,
    load_split,
    write_predictions,
)
from src.finetune_bert import (
    BASE_MODEL,
    EVAL_MAX_LENGTH,
    FinetuneConfig,
    decide,
    evaluate_probabilities,
    predict_probabilities,
    release,
    train_one,
)
from src.finetune_cv import Recorder, epoch_table, resolve_configs, write_json
from src.finetune_scaling import compare_predictions

FINAL_EXPERIMENT = "reviewpulse-bert-final"
FINAL_DIR = PREDICTIONS_DIR / "final"
RUNS_DIR = MODELS_DIR / "final_runs"
CANDIDATE_DIR = MODELS_DIR / "nlptown_finetuned_v3"
SMOKE_SUFFIX = "_smoke"
CHAMPION_TEST = PREDICTIONS_DIR / "bert_finetuned_v2_test.csv"
PRETRAINED_TEST = PREDICTIONS_DIR / "bert_test.csv"
DEFAULT_FINALISTS = ("lr1e5_ep4", "lr1e5_ep1")
DEFAULT_SEEDS = (42, 43, 44)
DEFAULT_TRACKING_URI = "sqlite:///reviewpulse_mlflow.db"
PARENT_RUN_NAME = "final_training"


# ------------------------------------------------------------- pure helpers (no torch)


def run_key(recipe: str, seed: int) -> str:
    return f"{recipe}_seed{seed}"


def run_path(out_dir: Path, recipe: str, seed: int) -> Path:
    return Path(out_dir) / f"{run_key(recipe, seed)}.json"


def load_runs(out_dir: Path) -> list[dict]:
    """All finished (recipe, seed) runs, ordered by recipe and seed."""
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in Path(out_dir).glob("*_seed*.json")]
    return sorted(runs, key=lambda r: (r["recipe"], r["seed"]))


def summarize_recipes(runs: list[dict]) -> list[dict]:
    """Validation macro-F1 over the seeds of each recipe."""
    by_recipe: dict[str, list[dict]] = {}
    for run in runs:
        by_recipe.setdefault(run["recipe"], []).append(run)
    rows = []
    for recipe, group in by_recipe.items():
        scores = np.array([r["validation"]["macro_f1"] for r in group], dtype=float)
        std = float(scores.std(ddof=1)) if scores.size > 1 else 0.0
        rows.append(
            {
                "recipe": recipe,
                "epochs": int(group[0]["config"]["epochs"]),
                "seeds": sorted(r["seed"] for r in group),
                "n_seeds": int(scores.size),
                "macro_f1_mean": float(scores.mean()),
                "macro_f1_std": std,
                "macro_f1_se": std / math.sqrt(scores.size),
                "accuracy_mean": float(np.mean([r["validation"]["accuracy"] for r in group])),
                "train_minutes_mean": float(np.mean([r["train_seconds"] for r in group])) / 60,
                "macro_f1_by_seed": {
                    str(r["seed"]): r["validation"]["macro_f1"]
                    for r in sorted(group, key=lambda r: r["seed"])
                },
            }
        )
    return sorted(rows, key=lambda row: row["recipe"])


def select_finalist(rows: list[dict]) -> dict:
    """Highest mean validation macro-F1, but the cheapest recipe within one standard error."""
    if not rows:
        raise ValueError("No recipes to choose from.")
    best = max(rows, key=lambda row: row["macro_f1_mean"])
    threshold = best["macro_f1_mean"] - best["macro_f1_se"]
    eligible = [row for row in rows if row["macro_f1_mean"] >= threshold]
    chosen = min(eligible, key=lambda row: (row["train_minutes_mean"], row["epochs"]))
    return {
        "best": best["recipe"],
        "chosen": chosen["recipe"],
        "threshold": threshold,
        "within_one_standard_error": [row["recipe"] for row in eligible],
        "rule": "cheapest recipe within one standard error of the best mean validation macro-F1",
    }


def best_seed_run(runs: list[dict], recipe: str) -> dict:
    """The seed of a recipe with the best validation macro-F1 (accuracy, then lowest seed)."""
    group = [r for r in runs if r["recipe"] == recipe]
    if not group:
        raise ValueError(f"No runs for recipe {recipe}.")
    return max(
        group,
        key=lambda r: (r["validation"]["macro_f1"], r["validation"]["accuracy"], -r["seed"]),
    )


def _package_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


# ------------------------------------------------------------------------ train step


def train_runs(
    recipes: dict[str, FinetuneConfig],
    seeds,
    out_dir: Path,
    runs_dir: Path,
    train,
    validation,
    tokenizer,
    device,
    use_amp: bool,
    zero_shot: dict,
    force: bool = False,
) -> list[Path]:
    """Train every (recipe, seed) on the full training set. Returns the result files written."""
    written = []
    for name, config in recipes.items():
        for seed in seeds:
            path = run_path(out_dir, name, seed)
            if path.exists() and not force:
                print(f"{run_key(name, seed)}: already done, skipped ({path})")
                continue
            print(f"\n{run_key(name, seed)}: {asdict(config)}")
            recorder = Recorder()
            model, summary = train_one(
                config=config,
                train=train,
                validation=validation,
                tokenizer=tokenizer,
                device=device,
                use_amp=use_amp,
                seed=seed,
                tracker=recorder,
                zero_shot=zero_shot,
                keep_last=True,
            )
            model_dir = Path(runs_dir) / run_key(name, seed)
            if model_dir.exists():
                shutil.rmtree(model_dir)
            model_dir.mkdir(parents=True)
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            del model
            release()
            write_json(
                path,
                {
                    "recipe": name,
                    "config": asdict(config),
                    "seed": seed,
                    "train_size": len(train),
                    "validation_size": len(validation),
                    "zero_shot_validation": zero_shot,
                    "validation": summary["metrics"],
                    "weights": "after the last epoch",
                    "epochs": epoch_table(recorder.series, config.epochs),
                    "train_seconds": summary["train_seconds"],
                    "model_dir": str(model_dir),
                    "base_model": BASE_MODEL,
                    "dataset_revision": DATASET_REVISION,
                    "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "recorded": recorder.to_json(),
                },
            )
            written.append(path)
    return written


def run_training(args) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    if device.type == "cpu" and not args.smoke:
        print("WARNING: no GPU found. Use --smoke to check the script, then train on a GPU.")

    suffix = SMOKE_SUFFIX if args.smoke else ""
    out_dir = Path(args.out_dir) if args.out_dir else FINAL_DIR.with_name("final" + suffix)
    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS_DIR.with_name("final_runs" + suffix)
    recipes = resolve_configs(args.finalists, args.grid)
    seeds = list(args.seeds)
    train, validation = load_split("train"), load_split("validation")
    if args.smoke:
        print("Smoke mode: 160 training reviews, 1 epoch, 2 recipes, 2 seeds. Scores mean nothing.")
        train = train.groupby("label", group_keys=False).head(80).reset_index(drop=True)
        validation = validation.groupby("label", group_keys=False).head(40).reset_index(drop=True)
        recipes = {n: replace(c, epochs=1) for n, c in list(recipes.items())[:2]}
        seeds = seeds[:2]
    print(
        f"{len(recipes)} recipes x {len(seeds)} seeds on {len(train)} training reviews, "
        f"validated on {len(validation)}. Device {device}, mixed precision {use_amp}."
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    print("Scoring the pretrained model on the validation reviews (reference)...")
    reference = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL).to(device)
    zero_shot = evaluate_probabilities(
        predict_probabilities(
            reference, tokenizer, validation["review_text"].tolist(), device, use_amp
        ),
        validation["label"].tolist(),
    )
    del reference
    release()
    print(f"  pretrained validation macro-F1 {zero_shot['macro_f1']:.4f}")

    train_runs(
        recipes,
        seeds,
        out_dir,
        runs_dir,
        train,
        validation,
        tokenizer,
        device,
        use_amp,
        zero_shot,
        force=args.force,
    )
    print(f"\nDone. Results are in {out_dir}, models in {runs_dir}. Next: select")


# ----------------------------------------------------------------------- select step


def select_and_report(
    out_dir: Path,
    runs_dir: Path,
    candidate_dir: Path,
    test,
    score_fn,
    expected: list[str] | None = None,
    force: bool = False,
    keep_all: bool = False,
    champion_csv: Path = CHAMPION_TEST,
    pretrained_csv: Path = PRETRAINED_TEST,
) -> dict:
    """Choose the recipe on validation, score the test set once, save the candidate model.

    `score_fn(model_dir, texts)` returns the five-star probabilities of that saved model.
    """
    out_dir, runs_dir, candidate_dir = Path(out_dir), Path(runs_dir), Path(candidate_dir)
    selection_path = out_dir / "selection.json"
    if selection_path.exists() and not force:
        raise SystemExit(
            f"{selection_path} exists: the test set was already scored. Looking again would be "
            "a second look at the test set. Use --force only on purpose."
        )
    runs = load_runs(out_dir)
    if not runs:
        raise SystemExit(f"No finished runs in {out_dir}. Run the `train` step first.")
    done = {run_key(r["recipe"], r["seed"]) for r in runs}
    missing = [key for key in (expected or []) if key not in done]
    if missing:
        raise SystemExit(f"Runs missing: {missing}. Finish training or choose other finalists.")

    rows = summarize_recipes(runs)
    decision = select_finalist(rows)
    chosen = decision["chosen"]
    served = best_seed_run(runs, chosen)

    texts, labels = test["review_text"].tolist(), test["label"].tolist()
    test_results = []
    for run in (r for r in runs if r["recipe"] == chosen):
        probabilities = score_fn(Path(run["model_dir"]), texts)
        predicted, scores = decide(probabilities)
        metrics = compute_metrics(labels, predicted)
        predictions = write_predictions(
            out_dir / f"{run_key(chosen, run['seed'])}_test.csv",
            test["row_id"].tolist(),
            labels,
            predicted,
            scores,
        )
        test_results.append(
            {
                "seed": run["seed"],
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "predictions": str(predictions),
            }
        )
    macro = np.array([t["macro_f1"] for t in test_results])
    served_test = next(t for t in test_results if t["seed"] == served["seed"])

    comparisons = {
        "pretrained_vs_served": compare_predictions(pretrained_csv, served_test["predictions"]),
        "champion_vs_served": compare_predictions(champion_csv, served_test["predictions"]),
    }

    metadata = {
        "model_name": BASE_MODEL,
        "label_mapping": "1-3 stars -> negative, 4-5 stars -> positive",
        "max_token_length": EVAL_MAX_LENGTH,
        "fine_tuned": True,
        "recipe": served["config"],
        "weights": "after the last epoch",
        "train_size": served["train_size"],
        "dataset_revision": served["dataset_revision"],
        "seed": served["seed"],
        "selected_by": "cross-validation, then mean validation macro-F1 over seeds",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "torch": _package_version("torch"),
        "transformers": _package_version("transformers"),
        "validation_accuracy": served["validation"]["accuracy"],
        "validation_macro_f1": served["validation"]["macro_f1"],
        "test_accuracy": served_test["accuracy"],
        "test_macro_f1": served_test["macro_f1"],
    }
    if candidate_dir.exists():
        shutil.rmtree(candidate_dir)
    shutil.copytree(Path(served["model_dir"]), candidate_dir)
    (candidate_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if not keep_all:
        for run in runs:
            model_dir = Path(run["model_dir"])
            if model_dir.exists():
                shutil.rmtree(model_dir)

    selection = {
        "created_at": metadata["created_at"],
        "decision": decision,
        "recipes": rows,
        "served": {"recipe": chosen, "seed": served["seed"], "model_dir": str(candidate_dir)},
        "test_set": {
            "size": len(texts),
            "recipe": chosen,
            "seeds": test_results,
            "macro_f1_mean": float(macro.mean()),
            "macro_f1_std": float(macro.std(ddof=1)) if macro.size > 1 else 0.0,
        },
        "comparisons": comparisons,
        "pretrained_validation": runs[0]["zero_shot_validation"],
    }
    write_json(selection_path, selection)
    return selection


def make_score_fn(device, use_amp):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    def score(model_dir: Path, texts: list[str]):
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        probabilities = predict_probabilities(model, tokenizer, texts, device, use_amp)
        del model
        release()
        return probabilities

    return score


def print_selection(selection: dict) -> None:
    print("Validation (1,000 reviews), mean over seeds, weights after the last epoch:")
    print(f"{'recipe':<14}{'seeds':>6}{'macro-F1 mean +/- std':>26}{'min/run':>9}")
    for row in selection["recipes"]:
        mark = "  <- chosen" if row["recipe"] == selection["decision"]["chosen"] else ""
        print(
            f"{row['recipe']:<14}{row['n_seeds']:>6}"
            f"{row['macro_f1_mean']:>14.4f} +/- {row['macro_f1_std']:.4f}"
            f"{row['train_minutes_mean']:>9.1f}{mark}"
        )
    test = selection["test_set"]
    print(f"\nTest ({test['size']} reviews), chosen recipe {test['recipe']}:")
    for seed in test["seeds"]:
        print(
            f"  seed {seed['seed']}: macro-F1 {seed['macro_f1']:.4f}, "
            f"accuracy {seed['accuracy']:.4f}"
        )
    print(f"  mean {test['macro_f1_mean']:.4f} +/- {test['macro_f1_std']:.4f}")
    for name, result in selection["comparisons"].items():
        if result:
            print(
                f"{name}: reviews fixed {result['fixed']}, broken {result['broken']}, "
                f"exact McNemar p {result['mcnemar_p']:.3f}"
            )
    served = selection["served"]
    print(f"\nModel to serve: {served['recipe']} seed {served['seed']} -> {served['model_dir']}")


# ------------------------------------------------------------------------ log step


def log_final(
    out_dir: Path,
    tracking_uri: str,
    experiment: str = FINAL_EXPERIMENT,
    allow_duplicates: bool = False,
) -> bool:
    """Replay the runs and the selection into MLflow: one parent run, one nested run per run."""
    import mlflow

    out_dir = Path(out_dir)
    selection_path = out_dir / "selection.json"
    if not selection_path.exists():
        raise FileNotFoundError(f"{selection_path} not found. Run the `select` step first.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    runs = load_runs(out_dir)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    if not allow_duplicates:
        found = mlflow.search_runs(
            experiment_names=[experiment],
            filter_string=f"tags.mlflow.runName = '{PARENT_RUN_NAME}'",
            max_results=1,
        )
        if len(found) > 0:
            print(f"{PARENT_RUN_NAME}: already in MLflow, skipped (use --allow-duplicates).")
            return False

    chosen = selection["decision"]["chosen"]
    test = selection["test_set"]
    test_by_seed = {t["seed"]: t for t in test["seeds"]}
    who = os.environ.get("MLFLOW_TRACKING_USERNAME", "unknown")
    tags = {"model_family": "bert", "base_model": BASE_MODEL, "logged_by": who}
    first = runs[0]
    with mlflow.start_run(run_name=PARENT_RUN_NAME):
        mlflow.set_tags({**tags, "stage": "final_training", "chosen_recipe": chosen})
        mlflow.log_params(
            {
                "recipes": ",".join(row["recipe"] for row in selection["recipes"]),
                "seeds": ",".join(str(s) for s in selection["recipes"][0]["seeds"]),
                "train_size": first["train_size"],
                "validation_size": first["validation_size"],
                "test_size": test["size"],
                "dataset_revision": first["dataset_revision"],
                "weights": "after the last epoch",
                "selection_rule": selection["decision"]["rule"],
                "chosen_recipe": chosen,
                "served_seed": selection["served"]["seed"],
            }
        )
        for run in runs:
            with mlflow.start_run(run_name=run_key(run["recipe"], run["seed"]), nested=True):
                mlflow.set_tags(
                    {
                        **tags,
                        "stage": "final_training_run",
                        "recipe": run["recipe"],
                        "seed": str(run["seed"]),
                        "trained_at": run["created_at"],
                    }
                )
                mlflow.log_params(run["recorded"]["parameters"])
                for metric, points in run["recorded"]["series"].items():
                    for step, value in points:
                        mlflow.log_metric(metric, value, step=int(step))
                mlflow.log_metrics(
                    {
                        "final_val_accuracy": run["validation"]["accuracy"],
                        "final_val_macro_f1": run["validation"]["macro_f1"],
                        "pretrained_val_macro_f1": run["zero_shot_validation"]["macro_f1"],
                        "train_seconds": run["train_seconds"],
                    }
                )
                scored = test_by_seed.get(run["seed"]) if run["recipe"] == chosen else None
                if scored:
                    mlflow.log_metrics(
                        {"test_accuracy": scored["accuracy"], "test_macro_f1": scored["macro_f1"]}
                    )
        for row in selection["recipes"]:
            mlflow.log_metric(f"val_macro_f1_mean/{row['recipe']}", row["macro_f1_mean"])
            mlflow.log_metric(f"val_macro_f1_std/{row['recipe']}", row["macro_f1_std"])
        mlflow.log_metrics(
            {"test_macro_f1_mean": test["macro_f1_mean"], "test_macro_f1_std": test["macro_f1_std"]}
        )
        for name, result in selection["comparisons"].items():
            if result:
                mlflow.log_metrics(
                    {
                        f"{name}_fixed": result["fixed"],
                        f"{name}_broken": result["broken"],
                        f"{name}_mcnemar_p": result["mcnemar_p"],
                    }
                )
        mlflow.log_artifact(str(selection_path))
        served_csv = test_by_seed[selection["served"]["seed"]]["predictions"]
        if Path(served_csv).exists():
            mlflow.log_artifact(served_csv)
        candidate_metadata = Path(selection["served"]["model_dir"]) / "metadata.json"
        if candidate_metadata.exists():
            mlflow.log_artifact(str(candidate_metadata))
    return True


# -------------------------------------------------------------------------- command line


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train every (recipe, seed) on the full training set")
    train.add_argument("--finalists", nargs="+", default=list(DEFAULT_FINALISTS))
    train.add_argument("--grid", nargs="+", default=None, metavar="FIELD=V1,V2")
    train.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    train.add_argument("--out-dir", default=None)
    train.add_argument("--runs-dir", default=None)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--force", action="store_true", help="retrain runs that already exist")
    train.add_argument("--no-amp", action="store_true")

    select = sub.add_parser("select", help="choose on validation, score the test set once")
    select.add_argument("--finalists", nargs="+", default=list(DEFAULT_FINALISTS))
    select.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    select.add_argument("--out-dir", default=None)
    select.add_argument("--runs-dir", default=None)
    select.add_argument("--candidate-dir", default=None)
    select.add_argument("--smoke", action="store_true")
    select.add_argument("--force", action="store_true", help="score the test set again")
    select.add_argument("--keep-all", action="store_true", help="keep the models of all runs")
    select.add_argument("--allow-partial", action="store_true")
    select.add_argument("--log-to", default=None, metavar="TRACKING_URI")
    select.add_argument("--experiment", default=FINAL_EXPERIMENT)

    log = sub.add_parser("log", help="replay finished results into MLflow")
    log.add_argument("--out-dir", default=str(FINAL_DIR))
    log.add_argument(
        "--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    )
    log.add_argument("--experiment", default=FINAL_EXPERIMENT)
    log.add_argument("--allow-duplicates", action="store_true")
    return parser.parse_args(argv)


def run_select(args) -> None:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    suffix = SMOKE_SUFFIX if args.smoke else ""
    out_dir = Path(args.out_dir) if args.out_dir else FINAL_DIR.with_name("final" + suffix)
    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS_DIR.with_name("final_runs" + suffix)
    candidate = (
        Path(args.candidate_dir)
        if args.candidate_dir
        else CANDIDATE_DIR.with_name(CANDIDATE_DIR.name + suffix)
    )
    test = load_split("test")
    if args.smoke:
        test = test.groupby("label", group_keys=False).head(40).reset_index(drop=True)
    expected = (
        None
        if args.allow_partial or args.smoke
        else [run_key(r, s) for r in args.finalists for s in args.seeds]
    )
    selection = select_and_report(
        out_dir,
        runs_dir,
        candidate,
        test,
        make_score_fn(device, use_amp),
        expected=expected,
        force=args.force,
        keep_all=args.keep_all,
    )
    print_selection(selection)
    if args.log_to and not args.smoke:
        log_final(out_dir, args.log_to, args.experiment)
    print(
        f"\nSaved the model to serve in {candidate}. "
        f"Selection details: {out_dir / 'selection.json'}"
    )


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.command == "train":
        run_training(args)
    elif args.command == "select":
        run_select(args)
    else:
        log_final(Path(args.out_dir), args.tracking_uri, args.experiment, args.allow_duplicates)


if __name__ == "__main__":
    main()
