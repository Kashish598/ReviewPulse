"""Tests for src/finetune_final.py. No GPU, no model download: training and scoring are faked."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import finetune_bert as fb
from src import finetune_final as fin
from src.common import write_predictions

SEEDS = (42, 43, 44)


class FakeModel:
    """Stands in for a Hugging Face model: it only has to be saveable."""

    def __init__(self, tag):
        self.tag = tag

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "model.bin").write_text(self.tag)


class FakeTokenizer:
    def save_pretrained(self, path):
        (Path(path) / "tokenizer.json").write_text("{}")


def make_run(recipe, seed, macro_f1, minutes=1.0, epochs=1, accuracy=None, model_dir=None):
    """A finished run, shaped like the JSON file the train step writes."""
    return {
        "recipe": recipe,
        "config": {"name": recipe, "learning_rate": 1e-5, "epochs": epochs},
        "seed": seed,
        "train_size": 100,
        "validation_size": 50,
        "zero_shot_validation": {"accuracy": 0.90, "macro_f1": 0.90},
        "validation": {"accuracy": accuracy or macro_f1, "macro_f1": macro_f1},
        "weights": "after the last epoch",
        "epochs": [],
        "train_seconds": minutes * 60,
        "model_dir": str(model_dir or f"models/{recipe}_seed{seed}"),
        "base_model": "base/model",
        "dataset_revision": "abc123",
        "created_at": "2026-11-29T10:00:00+00:00",
        "recorded": {
            "parameters": {"learning_rate": "1e-05"},
            "series": {"val_macro_f1": [[0, 0.90], [epochs, macro_f1]]},
            "final_metrics": {},
            "documents": {},
        },
    }


# ------------------------------------------------------------------ choosing a recipe


def rows_for(scores_by_recipe, minutes):
    runs = []
    for recipe, scores in scores_by_recipe.items():
        for seed, score in zip(SEEDS, scores, strict=False):
            runs.append(make_run(recipe, seed, score, minutes=minutes[recipe]))
    return fin.summarize_recipes(runs)


def test_summary_has_mean_spread_and_standard_error():
    (row,) = rows_for({"lr1e5_ep4": (0.90, 0.92, 0.94)}, {"lr1e5_ep4": 7.0})
    assert row["macro_f1_mean"] == pytest.approx(0.92)
    assert row["macro_f1_std"] == pytest.approx(0.02)
    assert row["macro_f1_se"] == pytest.approx(0.02 / np.sqrt(3))
    assert row["n_seeds"] == 3 and row["seeds"] == [42, 43, 44]
    assert row["train_minutes_mean"] == pytest.approx(7.0)


def test_the_cheaper_recipe_wins_when_it_is_within_one_standard_error():
    rows = rows_for(
        {"lr1e5_ep4": (0.930, 0.940, 0.950), "lr1e5_ep1": (0.928, 0.939, 0.948)},
        {"lr1e5_ep4": 7.0, "lr1e5_ep1": 2.0},
    )
    decision = fin.select_finalist(rows)
    assert decision["best"] == "lr1e5_ep4"
    assert decision["chosen"] == "lr1e5_ep1"
    assert set(decision["within_one_standard_error"]) == {"lr1e5_ep4", "lr1e5_ep1"}


def test_the_best_recipe_wins_when_the_cheaper_one_is_clearly_worse():
    rows = rows_for(
        {"lr1e5_ep4": (0.950, 0.951, 0.952), "lr1e5_ep1": (0.920, 0.921, 0.922)},
        {"lr1e5_ep4": 7.0, "lr1e5_ep1": 2.0},
    )
    assert fin.select_finalist(rows)["chosen"] == "lr1e5_ep4"


def test_choosing_from_nothing_is_an_error():
    with pytest.raises(ValueError):
        fin.select_finalist([])


def test_the_served_seed_is_the_best_on_validation_not_on_test():
    runs = [make_run("r", 42, 0.91), make_run("r", 43, 0.95), make_run("r", 44, 0.93)]
    assert fin.best_seed_run(runs, "r")["seed"] == 43
    tied = [make_run("r", 42, 0.95, accuracy=0.94), make_run("r", 43, 0.95, accuracy=0.96)]
    assert fin.best_seed_run(tied, "r")["seed"] == 43  # accuracy breaks the tie
    with pytest.raises(ValueError):
        fin.best_seed_run(runs, "missing")


# ---------------------------------------------------------------------- train step


def fake_train_one(**kwargs):
    config, seed, tracker = kwargs["config"], kwargs["seed"], kwargs["tracker"]
    assert kwargs["keep_last"] is True  # the protocol keeps the last epoch
    for epoch in range(1, config.epochs + 1):
        tracker.metrics({"val_macro_f1": 0.9 + 0.01 * epoch, "train_loss": 0.3}, step=epoch)
    metrics = {"accuracy": 0.93 + 0.001 * seed % 7, "macro_f1": 0.93}
    summary = {"metrics": metrics, "train_seconds": 12.0, "best_epoch": config.epochs}
    return FakeModel(f"{config.name}-{seed}"), summary


@pytest.fixture
def fake_training(monkeypatch):
    monkeypatch.setattr(fin, "train_one", fake_train_one)
    monkeypatch.setattr(fin, "release", lambda: None)


def test_train_runs_writes_one_result_and_one_model_per_recipe_and_seed(tmp_path, fake_training):
    recipes = fin.resolve_configs(["lr1e5_ep2", "lr1e5_ep1"], None)
    out, runs_dir = tmp_path / "final", tmp_path / "models"
    written = fin.train_runs(
        recipes, (42, 43), out, runs_dir, pd.DataFrame(), pd.DataFrame(), FakeTokenizer(),
        "cpu", False, {"accuracy": 0.9, "macro_f1": 0.9},
    )  # fmt: skip
    assert len(written) == 4
    loaded = fin.load_runs(out)
    assert [(r["recipe"], r["seed"]) for r in loaded] == [
        ("lr1e5_ep1", 42), ("lr1e5_ep1", 43), ("lr1e5_ep2", 42), ("lr1e5_ep2", 43),
    ]  # fmt: skip
    run = loaded[2]
    assert run["weights"] == "after the last epoch"
    assert [e["epoch"] for e in run["epochs"]] == [1, 2]
    assert run["epochs"][1]["val_macro_f1"] == pytest.approx(0.92)
    assert (Path(run["model_dir"]) / "model.bin").read_text() == "lr1e5_ep2-42"
    assert (Path(run["model_dir"]) / "tokenizer.json").exists()


def test_finished_runs_are_skipped_unless_forced(tmp_path, fake_training, capsys):
    recipes = fin.resolve_configs(["lr1e5_ep1"], None)
    args = (tmp_path / "f", tmp_path / "m", pd.DataFrame(), pd.DataFrame(), FakeTokenizer())
    zero = {"accuracy": 0.9, "macro_f1": 0.9}
    assert len(fin.train_runs(recipes, (42,), *args, "cpu", False, zero)) == 1
    assert fin.train_runs(recipes, (42,), *args, "cpu", False, zero) == []
    assert "already done" in capsys.readouterr().out
    assert len(fin.train_runs(recipes, (42,), *args, "cpu", False, zero, force=True)) == 1


# -------------------------------------------------------------------- select step


def make_test_set(n=20):
    labels = [0, 1] * (n // 2)
    return pd.DataFrame(
        {
            "row_id": [f"te{i}" for i in range(n)],
            "review_text": [f"review {i}" for i in range(n)],
            "label": labels,
        }
    )


def probabilities_for(test, wrong=()):
    """Five-star probabilities that decide 'negative' (star 1) or 'positive' (star 5)."""
    rows = []
    for i, label in enumerate(test["label"]):
        said_positive = bool(label) != (i in wrong)
        row = [0.0] * 5
        row[4 if said_positive else 0] = 1.0
        rows.append(row)
    return np.array(rows)


@pytest.fixture
def finished_runs(tmp_path):
    """Two recipes x three seeds, with real model folders on disk."""
    out, runs_dir = tmp_path / "final", tmp_path / "models"
    scores = {"lr1e5_ep4": (0.93, 0.94, 0.95), "lr1e5_ep1": (0.928, 0.939, 0.948)}
    minutes = {"lr1e5_ep4": 7.0, "lr1e5_ep1": 2.0}
    for recipe, values in scores.items():
        for seed, score in zip(SEEDS, values, strict=True):
            folder = runs_dir / fin.run_key(recipe, seed)
            folder.mkdir(parents=True)
            (folder / "model.bin").write_text(f"{recipe}-{seed}")
            run = make_run(
                recipe, seed, score, minutes=minutes[recipe], epochs=int(recipe[-1]),
                model_dir=folder,
            )  # fmt: skip
            fin.write_json(fin.run_path(out, recipe, seed), run)
    return out, runs_dir, tmp_path / "candidate"


def reference_predictions(tmp_path, test, wrong, name="ref"):
    pred = [1 - label if i in wrong else label for i, label in enumerate(test["label"])]
    return write_predictions(
        tmp_path / f"{name}.csv",
        test["row_id"].tolist(),
        test["label"].tolist(),
        pred,
        [0.9] * len(pred),
    )


def test_select_scores_the_test_set_only_for_the_chosen_recipe(finished_runs, tmp_path):
    out, runs_dir, candidate = finished_runs
    test = make_test_set()
    scored = []

    def score_fn(model_dir, texts):
        scored.append(model_dir.name)
        return probabilities_for(test, wrong={0, 1} if "seed44" in model_dir.name else {0})

    selection = fin.select_and_report(
        out, runs_dir, candidate, test, score_fn,
        champion_csv=reference_predictions(tmp_path, test, {0, 1, 2}, "champion"),
        pretrained_csv=reference_predictions(tmp_path, test, {0, 1, 2, 3}, "pretrained"),
    )  # fmt: skip
    # The cheaper recipe is within one standard error, so it is chosen. The other never sees test.
    assert selection["decision"]["chosen"] == "lr1e5_ep1"
    assert sorted(scored) == [f"lr1e5_ep1_seed{s}" for s in SEEDS]
    test_set = selection["test_set"]
    assert test_set["size"] == 20 and len(test_set["seeds"]) == 3
    assert test_set["macro_f1_std"] > 0  # the report is a mean and a spread over seeds
    assert (out / "lr1e5_ep1_seed42_test.csv").exists()
    assert not (out / "lr1e5_ep4_seed42_test.csv").exists()


def test_the_served_model_is_the_best_validation_seed_and_carries_metadata(finished_runs, tmp_path):
    out, runs_dir, candidate = finished_runs
    test = make_test_set()
    selection = fin.select_and_report(
        out, runs_dir, candidate, test, lambda d, t: probabilities_for(test, wrong={0}),
        champion_csv=reference_predictions(tmp_path, test, {0, 1}, "champion"),
        pretrained_csv=reference_predictions(tmp_path, test, {0, 1, 2}, "pretrained"),
    )  # fmt: skip
    assert selection["served"] == {
        "recipe": "lr1e5_ep1", "seed": 44, "model_dir": str(candidate),
    }  # fmt: skip
    assert (candidate / "model.bin").read_text() == "lr1e5_ep1-44"
    meta = json.loads((candidate / "metadata.json").read_text())
    assert meta["fine_tuned"] is True and meta["seed"] == 44
    assert meta["validation_macro_f1"] == pytest.approx(0.948)
    assert meta["test_accuracy"] == pytest.approx(0.95)  # 1 wrong of 20
    assert meta["weights"] == "after the last epoch"
    assert meta["selected_by"].startswith("cross-validation")


def test_losing_models_are_deleted_unless_kept(finished_runs, tmp_path):
    out, runs_dir, candidate = finished_runs
    test = make_test_set()
    fin.select_and_report(
        out, runs_dir, candidate, test, lambda d, t: probabilities_for(test),
        champion_csv=tmp_path / "none.csv", pretrained_csv=tmp_path / "none.csv",
    )  # fmt: skip
    assert list(runs_dir.iterdir()) == []
    assert candidate.exists()


def test_keep_all_keeps_every_run_model(finished_runs, tmp_path):
    out, runs_dir, candidate = finished_runs
    test = make_test_set()
    fin.select_and_report(
        out, runs_dir, candidate, test, lambda d, t: probabilities_for(test), keep_all=True,
        champion_csv=tmp_path / "none.csv", pretrained_csv=tmp_path / "none.csv",
    )  # fmt: skip
    assert len(list(runs_dir.iterdir())) == 6


def test_the_test_set_cannot_be_scored_twice_without_force(finished_runs, tmp_path):
    out, runs_dir, candidate = finished_runs
    test = make_test_set()
    common = dict(
        champion_csv=tmp_path / "none.csv", pretrained_csv=tmp_path / "none.csv", keep_all=True
    )
    fin.select_and_report(
        out, runs_dir, candidate, test, lambda d, t: probabilities_for(test), **common
    )
    with pytest.raises(SystemExit, match="second look at the test set"):
        fin.select_and_report(
            out, runs_dir, candidate, test, lambda d, t: probabilities_for(test), **common
        )
    again = fin.select_and_report(
        out, runs_dir, candidate, test, lambda d, t: probabilities_for(test), force=True, **common
    )
    assert again["decision"]["chosen"] == "lr1e5_ep1"


def test_select_needs_the_expected_runs(finished_runs, tmp_path):
    out, runs_dir, candidate = finished_runs
    test = make_test_set()
    with pytest.raises(SystemExit, match="Runs missing"):
        fin.select_and_report(
            out, runs_dir, candidate, test, lambda d, t: probabilities_for(test),
            expected=["lr1e5_ep4_seed42", "lr1e5_ep4_seed99"],
        )  # fmt: skip
    with pytest.raises(SystemExit, match="train"):
        fin.select_and_report(
            tmp_path / "empty", runs_dir, candidate, test, lambda d, t: probabilities_for(test)
        )


def test_the_comparison_with_the_champion_counts_fixed_and_broken_reviews(finished_runs, tmp_path):
    out, runs_dir, candidate = finished_runs
    test = make_test_set()
    selection = fin.select_and_report(
        out, runs_dir, candidate, test, lambda d, t: probabilities_for(test, wrong={5}),
        champion_csv=reference_predictions(tmp_path, test, {0, 1, 2}, "champion"),
        pretrained_csv=reference_predictions(tmp_path, test, {0, 1, 2, 3, 4}, "pretrained"),
    )  # fmt: skip
    vs_champion = selection["comparisons"]["champion_vs_served"]
    assert (vs_champion["fixed"], vs_champion["broken"]) == (3, 1)
    assert vs_champion["accuracy_b"] == pytest.approx(0.95)
    assert selection["comparisons"]["pretrained_vs_served"]["fixed"] == 5


# --------------------------------------------------------------------- MLflow log


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "tester")
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def selected(finished_runs, tmp_path):
    out, runs_dir, candidate = finished_runs
    test = make_test_set()
    fin.select_and_report(
        out, runs_dir, candidate, test, lambda d, t: probabilities_for(test, wrong={0}),
        champion_csv=reference_predictions(tmp_path, test, {0, 1}, "champion"),
        pretrained_csv=reference_predictions(tmp_path, test, {0, 1, 2}, "pretrained"),
    )  # fmt: skip
    return out


def test_log_final_records_every_run_and_the_selection(finished_runs, tmp_path, local_mlflow):
    import mlflow

    out = selected(finished_runs, tmp_path)
    assert fin.log_final(out, local_mlflow) is True
    mlflow.set_tracking_uri(local_mlflow)
    runs = mlflow.search_runs(experiment_names=[fin.FINAL_EXPERIMENT])
    parent = runs[runs["tags.mlflow.runName"] == fin.PARENT_RUN_NAME].iloc[0]
    children = runs[runs["tags.mlflow.parentRunId"].notna()]
    assert len(children) == 6
    assert parent["tags.chosen_recipe"] == "lr1e5_ep1"
    assert parent["params.served_seed"] == "44"
    assert parent["metrics.test_macro_f1_mean"] == pytest.approx(0.95, abs=0.01)
    assert parent["metrics.val_macro_f1_mean/lr1e5_ep4"] == pytest.approx(0.94)
    assert parent["metrics.champion_vs_served_fixed"] == 1
    # Test metrics are logged only on the runs of the chosen recipe.
    chosen = children[children["tags.recipe"] == "lr1e5_ep1"]
    other = children[children["tags.recipe"] == "lr1e5_ep4"]
    assert chosen["metrics.test_macro_f1"].notna().all()
    assert other["metrics.test_macro_f1"].isna().all()
    assert set(children["tags.trained_at"]) == {"2026-11-29T10:00:00+00:00"}


def test_log_final_does_not_duplicate_and_needs_a_selection(finished_runs, tmp_path, local_mlflow):
    out = selected(finished_runs, tmp_path)
    assert fin.log_final(out, local_mlflow) is True
    assert fin.log_final(out, local_mlflow) is False
    assert fin.log_final(out, local_mlflow, allow_duplicates=True) is True
    with pytest.raises(FileNotFoundError, match="select"):
        fin.log_final(tmp_path / "nowhere", local_mlflow)


# -------------------------------------------------------------------------- misc


def test_command_line_defaults_follow_the_protocol():
    args = fin.parse_args(["train"])
    assert args.finalists == ["lr1e5_ep4", "lr1e5_ep1"] and args.seeds == [42, 43, 44]
    select = fin.parse_args(["select", "--log-to", "https://x.test/y.mlflow"])
    assert select.log_to == "https://x.test/y.mlflow" and select.force is False
    assert set(fin.resolve_configs(list(fin.DEFAULT_FINALISTS), None)) == {"lr1e5_ep4", "lr1e5_ep1"}


def test_keep_last_is_an_option_of_train_one_and_off_by_default():
    import inspect

    assert inspect.signature(fb.train_one).parameters["keep_last"].default is False
