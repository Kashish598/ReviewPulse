"""Tests for src/finetune_cv.py. No GPU and no model download: only the parts around training."""

import json

import numpy as np
import pytest

from src import finetune_cv as cv


def make_result(fold: int, macro_f1: float, zero: float = 0.90, epochs: int = 2) -> dict:
    """A fold result shaped like the JSON file the train step writes."""
    series = {
        "val_accuracy": [[0, zero]] + [[e, macro_f1] for e in range(1, epochs + 1)],
        "val_macro_f1": [[0, zero]] + [[e, macro_f1] for e in range(1, epochs + 1)],
        "train_loss": [[e, 0.3 / e] for e in range(1, epochs + 1)],
        "train_loss_step": [[50, 0.4], [100, 0.3]],
    }
    return {
        "config_name": f"lr1e5_ep{epochs}",
        "config": {"name": f"lr1e5_ep{epochs}", "learning_rate": 1e-5, "epochs": epochs},
        "fold": fold,
        "n_folds": 3,
        "cv_seed": 42,
        "train_size": 80,
        "validation_size": 40,
        "zero_shot": {"accuracy": zero, "macro_f1": zero},
        "final": {"accuracy": macro_f1, "macro_f1": macro_f1},
        "epochs": cv.epoch_table(series, epochs),
        "best_epoch_by_validation": epochs,
        "train_seconds": 60.0 + fold,
        "base_model": "base/model",
        "dataset_revision": "abc123",
        "created_at": f"2026-11-28T01:0{fold}:00+00:00",
        "recorded": {
            "parameters": {"learning_rate": "1e-05", "seed": "42"},
            "series": series,
            "final_metrics": {"best_val_macro_f1": macro_f1},
            "documents": {},
        },
    }


def write_results(out_dir, name="lr1e5_ep2", scores=(0.94, 0.95, 0.96), epochs=2):
    cv.write_json(
        out_dir / "folds.json",
        {"n_folds": len(scores), "seed": 42, "train_pool_size": 120, "validation_row_ids": {}},
    )
    for k, score in enumerate(scores):
        result = make_result(k, score, epochs=epochs)
        result["n_folds"] = len(scores)
        cv.write_json(cv.result_path(out_dir, name, k), result)


# ----------------------------------------------------------------------------- folds


def test_folds_cover_every_row_once_and_do_not_overlap():
    labels = np.array([0] * 60 + [1] * 40)
    folds = cv.make_folds(labels, 5, seed=42)
    assert len(folds) == 5
    held_out = sorted(i for f in folds for i in f["validation_index"])
    assert held_out == list(range(100))
    for f in folds:
        assert set(f["train_index"]).isdisjoint(f["validation_index"])
        assert len(f["train_index"]) + len(f["validation_index"]) == 100


def test_folds_keep_the_label_balance():
    labels = np.array([0] * 60 + [1] * 40)
    for f in cv.make_folds(labels, 5, seed=1):
        share = labels[f["validation_index"]].mean()
        assert share == pytest.approx(0.4, abs=0.001)


def test_folds_are_repeatable_and_depend_on_the_seed():
    labels = np.array([0, 1] * 50)
    assert cv.make_folds(labels, 4, seed=7) == cv.make_folds(labels, 4, seed=7)
    assert cv.make_folds(labels, 4, seed=7) != cv.make_folds(labels, 4, seed=8)


def test_folds_need_at_least_two():
    with pytest.raises(ValueError, match="at least 2"):
        cv.make_folds(np.array([0, 1] * 10), 1, seed=0)


# --------------------------------------------------------------------- numbers and logs


def test_summarize_values_uses_the_sample_standard_deviation():
    summary = cv.summarize_values([0.9, 0.95, 1.0])
    assert summary["mean"] == pytest.approx(0.95)
    assert summary["std"] == pytest.approx(0.05)
    assert summary["min"] == 0.9 and summary["max"] == 1.0 and summary["n"] == 3
    assert cv.summarize_values([0.5])["std"] == 0.0
    with pytest.raises(ValueError):
        cv.summarize_values([])


def test_recorder_keeps_steps_and_unstepped_values_apart():
    rec = cv.Recorder()
    rec.params({"seed": 42})
    rec.metrics({"val_accuracy": 0.9}, step=0)
    rec.metrics({"val_accuracy": 0.95}, step=1)
    rec.metrics({"best_epoch": 1})
    rec.dict({"a": 1}, "x.json")
    assert rec.parameters == {"seed": "42"}
    assert rec.series["val_accuracy"] == [[0, 0.9], [1, 0.95]]
    assert rec.final_metrics == {"best_epoch": 1.0}
    assert rec.documents["x.json"] == {"a": 1}
    json.dumps(rec.to_json())  # must be saveable


def test_final_epoch_score_ignores_the_untrained_step_and_earlier_epochs():
    series = {
        "val_accuracy": [[0, 0.80], [1, 0.90], [2, 0.93]],
        "val_macro_f1": [[0, 0.79], [1, 0.89], [2, 0.92]],
    }
    assert cv.final_epoch_scores(series, 2) == {"accuracy": 0.93, "macro_f1": 0.92}
    assert cv.final_epoch_scores(series, 1)["accuracy"] == 0.90
    with pytest.raises(ValueError, match="epoch 3"):
        cv.final_epoch_scores(series, 3)


def test_epoch_table_has_one_row_per_epoch():
    series = {
        "val_accuracy": [[0, 0.8], [1, 0.9], [2, 0.93]],
        "val_macro_f1": [[1, 0.89], [2, 0.92]],
        "train_loss": [[1, 0.4], [2, 0.2]],
    }
    rows = cv.epoch_table(series, 2)
    assert [r["epoch"] for r in rows] == [1, 2]
    assert rows[1] == {"epoch": 2, "val_accuracy": 0.93, "val_macro_f1": 0.92, "train_loss": 0.2}


def test_aggregate_reports_the_gain_over_the_untrained_model():
    summary = cv.aggregate([make_result(0, 0.94, zero=0.90), make_result(1, 0.96, zero=0.92)])
    assert summary["n_folds"] == 2
    assert summary["val_macro_f1"]["mean"] == pytest.approx(0.95)
    assert summary["zero_shot_val_macro_f1"]["mean"] == pytest.approx(0.91)
    assert summary["gain_macro_f1"]["mean"] == pytest.approx(0.04)
    with pytest.raises(ValueError):
        cv.aggregate([])


def test_the_five_recipes_differ_only_in_epochs():
    configs = cv.CV_CONFIGS
    assert list(configs) == [f"lr1e5_ep{n}" for n in range(1, 6)]
    assert [c.epochs for c in configs.values()] == [1, 2, 3, 4, 5]
    base = configs["lr1e5_ep2"]
    for config in configs.values():
        assert config.learning_rate == base.learning_rate
        assert config.batch_size == base.batch_size and config.warmup_ratio == base.warmup_ratio
        assert config.max_length == base.max_length


def test_saved_json_survives_numpy_numbers(tmp_path):
    path = tmp_path / "x.json"
    cv.write_json(path, {"a": np.float32(0.5), "b": np.int64(3), "c": np.array([1, 2])})
    assert json.loads(path.read_text()) == {"a": 0.5, "b": 3, "c": [1, 2]}


def test_fold_results_load_in_fold_order(tmp_path):
    write_results(tmp_path, scores=(0.9, 0.91, 0.92))
    loaded = cv.load_fold_results(tmp_path, "lr1e5_ep2")
    assert [r["fold"] for r in loaded] == [0, 1, 2]


# ---------------------------------------------------------------------------- MLflow


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow writes artifacts next to the working directory
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "tester")
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


def runs_of(uri, experiment):
    import mlflow

    mlflow.set_tracking_uri(uri)
    return mlflow.search_runs(experiment_names=[experiment])


def test_log_creates_one_parent_run_with_one_nested_run_per_fold(tmp_path, local_mlflow):
    write_results(tmp_path / "cv", scores=(0.94, 0.95, 0.96))
    rows = cv.log_results(tmp_path / "cv", local_mlflow)

    assert len(rows) == 1 and rows[0]["recipe"] == "lr1e5_ep2" and rows[0]["folds"] == 3
    runs = runs_of(local_mlflow, cv.CV_EXPERIMENT)
    parents = runs[runs["tags.mlflow.runName"] == "cv_lr1e5_ep2"]
    children = runs[runs["tags.mlflow.parentRunId"].notna()]
    assert len(parents) == 1 and len(children) == 3
    parent = parents.iloc[0]
    assert children["tags.mlflow.parentRunId"].eq(parent["run_id"]).all()
    assert parent["metrics.cv_val_macro_f1_mean"] == pytest.approx(0.95)
    assert parent["metrics.cv_val_macro_f1_std"] == pytest.approx(0.01)
    assert parent["metrics.cv_gain_macro_f1_mean"] == pytest.approx(0.05)
    assert parent["tags.logged_by"] == "tester"
    assert parent["params.n_folds"] == "3"
    assert set(children["tags.fold"]) == {"0", "1", "2"}


def test_fold_runs_keep_the_per_epoch_curve(tmp_path, local_mlflow):
    import mlflow

    write_results(tmp_path / "cv", scores=(0.94, 0.95, 0.96))
    cv.log_results(tmp_path / "cv", local_mlflow)
    runs = runs_of(local_mlflow, cv.CV_EXPERIMENT)
    fold0 = runs[runs["tags.mlflow.runName"] == "cv_lr1e5_ep2_fold0"].iloc[0]
    history = mlflow.MlflowClient().get_metric_history(fold0["run_id"], "val_macro_f1")
    assert [(m.step, round(m.value, 2)) for m in history] == [(0, 0.9), (1, 0.94), (2, 0.94)]
    assert fold0["metrics.final_val_macro_f1"] == pytest.approx(0.94)


def test_logging_twice_does_not_duplicate_runs(tmp_path, local_mlflow):
    write_results(tmp_path / "cv")
    cv.log_results(tmp_path / "cv", local_mlflow)
    assert cv.log_results(tmp_path / "cv", local_mlflow) == []
    runs = runs_of(local_mlflow, cv.CV_EXPERIMENT)
    assert (runs["tags.mlflow.runName"] == "cv_lr1e5_ep2").sum() == 1
    again = cv.log_results(tmp_path / "cv", local_mlflow, allow_duplicates=True)
    assert len(again) == 1


def test_unfinished_recipes_are_skipped_unless_allowed(tmp_path, local_mlflow):
    out = tmp_path / "cv"
    write_results(out, scores=(0.94, 0.95, 0.96))
    cv.result_path(out, "lr1e5_ep2", 2).unlink()  # fold 2 never finished
    assert cv.log_results(out, local_mlflow) == []
    rows = cv.log_results(out, local_mlflow, allow_partial=True)
    assert rows[0]["folds"] == 2


def test_log_needs_the_train_step_first(tmp_path, local_mlflow):
    with pytest.raises(FileNotFoundError, match="train"):
        cv.log_results(tmp_path / "nothing", local_mlflow)


def test_runs_carry_the_real_training_time_as_a_tag(tmp_path, local_mlflow):
    write_results(tmp_path / "cv", scores=(0.94, 0.95, 0.96))
    cv.log_results(tmp_path / "cv", local_mlflow)
    runs = runs_of(local_mlflow, cv.CV_EXPERIMENT)
    parent = runs[runs["tags.mlflow.runName"] == "cv_lr1e5_ep2"].iloc[0]
    fold1 = runs[runs["tags.mlflow.runName"] == "cv_lr1e5_ep2_fold1"].iloc[0]
    assert parent["tags.trained_at"] == "2026-11-28T01:00:00+00:00"  # the earliest fold
    assert fold1["tags.trained_at"] == "2026-11-28T01:01:00+00:00"


def test_a_logging_failure_after_training_does_not_raise(tmp_path, capsys, monkeypatch):
    def unreachable(*args, **kwargs):
        raise ConnectionError("server not reachable")

    monkeypatch.setattr(cv, "log_results", unreachable)
    cv.log_recipe_safely(tmp_path / "cv", "lr1e5_ep2", "https://example.test/x.mlflow", "x")
    out = capsys.readouterr().out
    assert "WARNING: could not log lr1e5_ep2" in out
    assert "server not reachable" in out
    assert "python -m src.finetune_cv log" in out


# ------------------------------------------------------------------------ command line


def test_train_accepts_log_to_and_defaults_to_no_logging():
    assert cv.parse_args(["train"]).log_to is None
    args = cv.parse_args(["train", "--log-to", "https://example.test/x.mlflow"])
    assert args.log_to == "https://example.test/x.mlflow"
    assert args.experiment == cv.CV_EXPERIMENT


def test_smoke_results_are_never_sent_to_a_server():
    args = cv.parse_args(["train", "--smoke", "--log-to", "https://example.test/x.mlflow"])
    with pytest.raises(SystemExit, match="smoke"):
        cv.run_training(args)


# ------------------------------------------------------------------------- comparing recipes


def recipes(
    scores_by_epochs: dict[int, tuple], seconds_per_epoch=100.0, group="lr1e5"
) -> dict[str, list[dict]]:
    """Fold results for several recipes on the same folds. `group` is the non-epoch part."""
    out = {}
    for epochs, scores in scores_by_epochs.items():
        results = []
        for k, score in enumerate(scores):
            result = make_result(k, score, epochs=epochs)
            result["train_seconds"] = seconds_per_epoch * epochs
            result["config"]["name"] = f"{group}_ep{epochs}"
            results.append(result)
        out[f"{group}_ep{epochs}"] = results
    return out


def test_compare_picks_the_fewest_epochs_within_one_standard_error_of_the_best():
    # ep3 is best by a hair. ep2 is within one standard error of it and cheaper.
    data = recipes(
        {
            1: (0.90, 0.91, 0.92, 0.91),
            2: (0.93, 0.94, 0.95, 0.94),
            3: (0.934, 0.944, 0.954, 0.942),
            4: (0.92, 0.93, 0.94, 0.93),
        }
    )
    comparison = cv.compare_recipes(data)
    assert comparison["best"] == "lr1e5_ep3"
    assert comparison["chosen"] == "lr1e5_ep2" and comparison["chosen_epochs"] == 2
    assert [row["epochs"] for row in comparison["rows"]] == [1, 2, 3, 4]
    assert comparison["n_folds"] == 4


def test_compare_keeps_the_best_when_the_cheaper_ones_are_clearly_worse():
    data = recipes({1: (0.90, 0.90, 0.90), 2: (0.95, 0.95, 0.951), 3: (0.97, 0.971, 0.972)})
    comparison = cv.compare_recipes(data)
    assert comparison["best"] == comparison["chosen"] == "lr1e5_ep3"


def test_compare_pairs_each_recipe_with_the_best_on_the_same_folds():
    data = recipes({1: (0.90, 0.91, 0.92, 0.93), 2: (0.93, 0.93, 0.95, 0.96)})
    comparison = cv.compare_recipes(data)
    (paired,) = comparison["paired_vs_best"]
    assert paired["recipe"] == "lr1e5_ep1"
    assert paired["best_minus_recipe_mean"] == pytest.approx(0.0275)
    assert paired["folds_where_best_wins"] == 4
    assert 0 < paired["p_value"] < 0.05
    assert paired["p_value_bonferroni"] == pytest.approx(paired["p_value"])  # one comparison


def test_compare_refuses_recipes_run_on_different_folds():
    data = recipes({1: (0.9, 0.9, 0.9), 2: (0.9, 0.9)})
    with pytest.raises(ValueError, match="same folds"):
        cv.compare_recipes(data)
    with pytest.raises(ValueError, match="No recipes"):
        cv.compare_recipes({})


def test_only_finished_recipes_are_loaded_for_the_comparison(tmp_path, capsys):
    out = tmp_path / "cv"
    write_results(out, "lr1e5_ep1", epochs=1)
    write_results(out, "lr1e5_ep2", epochs=2)
    cv.result_path(out, "lr1e5_ep2", 2).unlink()
    assert list(cv.load_complete_recipes(out)) == ["lr1e5_ep1"]
    assert "lr1e5_ep2: 2 of 3 folds, left out." in capsys.readouterr().out


def test_comparison_run_shows_score_against_epochs(tmp_path, local_mlflow):
    import mlflow

    comparison = cv.compare_recipes(
        recipes({1: (0.90, 0.91, 0.92), 2: (0.93, 0.94, 0.95), 3: (0.931, 0.941, 0.951)})
    )
    assert cv.log_comparison(comparison, local_mlflow) is True
    assert cv.log_comparison(comparison, local_mlflow) is False  # no duplicate
    runs = runs_of(local_mlflow, cv.CV_EXPERIMENT)
    run = runs[runs["tags.mlflow.runName"] == "cv_comparison_3_recipes"].iloc[0]
    assert run["tags.stage"] == "cv_comparison"
    assert run["tags.chosen_recipe"] == "lr1e5_ep2"
    assert run["metrics.chosen_epochs"] == 2
    assert run["metrics.macro_f1_mean/lr1e5_ep2"] == pytest.approx(0.94)
    history = mlflow.MlflowClient().get_metric_history(
        run["run_id"], "cv_val_macro_f1_mean_by_epochs__lr1e5"
    )
    assert [m.step for m in history] == [1, 2, 3]
    assert history[0].value == pytest.approx(0.91)


def test_each_group_of_recipes_gets_its_own_curve(tmp_path, local_mlflow):
    import mlflow

    data = {
        **recipes({1: (0.90, 0.91, 0.92), 2: (0.92, 0.93, 0.94)}, group="lr1e5"),
        **recipes({1: (0.91, 0.92, 0.93), 2: (0.95, 0.96, 0.97)}, group="lr2e5"),
    }
    comparison = cv.compare_recipes(data)
    assert comparison["best"] == "lr2e5_ep2"
    assert {row["group"] for row in comparison["rows"]} == {"lr1e5", "lr2e5"}
    cv.log_comparison(comparison, local_mlflow)
    runs = runs_of(local_mlflow, cv.CV_EXPERIMENT)
    run = runs[runs["tags.mlflow.runName"] == "cv_comparison_4_recipes"].iloc[0]
    client = mlflow.MlflowClient()
    for group in ("lr1e5", "lr2e5"):
        history = client.get_metric_history(
            run["run_id"], f"cv_val_macro_f1_mean_by_epochs__{group}"
        )
        assert [m.step for m in history] == [1, 2]


def test_the_cheapest_recipe_wins_even_when_it_has_more_epochs():
    # lr2e5_ep1 costs less than lr1e5_ep2 and is within one standard error of the best.
    cheap = recipes({1: (0.95, 0.96, 0.97)}, seconds_per_epoch=50.0, group="lr2e5")
    dear = recipes({2: (0.951, 0.961, 0.971)}, seconds_per_epoch=100.0, group="lr1e5")
    comparison = cv.compare_recipes({**cheap, **dear})
    assert comparison["best"] == "lr1e5_ep2"
    assert comparison["chosen"] == "lr2e5_ep1"


def test_compare_command_prints_a_table(tmp_path, capsys):
    out = tmp_path / "cv"
    write_results(out, "lr1e5_ep1", scores=(0.90, 0.91, 0.92), epochs=1)
    write_results(out, "lr1e5_ep2", scores=(0.93, 0.94, 0.95), epochs=2)
    cv.main(["compare", "--out-dir", str(out)])
    text = capsys.readouterr().out
    assert "lr1e5_ep2" in text and "<- chosen" in text and "best" in text


# ------------------------------------------------------------------------------- the grid


def test_grid_builds_every_combination_with_readable_names():
    grid = cv.build_grid({"learning_rate": [1e-5, 2e-5, 3e-5], "epochs": [1, 2]})
    assert list(grid) == [
        "lr1e5_ep1", "lr1e5_ep2", "lr2e5_ep1", "lr2e5_ep2", "lr3e5_ep1", "lr3e5_ep2",
    ]  # fmt: skip
    config = grid["lr2e5_ep2"]
    assert (config.learning_rate, config.epochs, config.name) == (2e-5, 2, "lr2e5_ep2")
    assert config.batch_size == cv.BASE_CONFIG.batch_size  # unlisted fields keep the base value


def test_grid_names_match_the_recipes_of_the_first_study():
    from src.finetune_bert import CONFIGS

    grid = cv.build_grid({"learning_rate": [3e-5], "epochs": [3], "freeze_layers": [6]})
    assert list(grid) == ["lr3e5_ep3_freeze6"]
    assert grid["lr3e5_ep3_freeze6"] == CONFIGS["lr3e5_ep3_freeze6"]
    assert cv.build_grid({"epochs": [2]})["lr1e5_ep2"] == CONFIGS["lr1e5_ep2"]


def test_other_fields_appear_in_the_name_only_when_they_differ_from_the_base():
    name = next(iter(cv.build_grid({"batch_size": [32], "weight_decay": [0.0], "epochs": [3]})))
    assert name == "lr1e5_ep3_bs32_wd0e0"
    assert cv.recipe_group("lr1e5_ep3_bs32_wd0e0") == "lr1e5_bs32_wd0e0"
    assert cv.recipe_group("lr1e5_ep10") == "lr1e5"


def test_grid_rejects_unknown_empty_and_invalid_values():
    with pytest.raises(ValueError, match="Unknown grid fields"):
        cv.build_grid({"dropout": [0.1]})
    with pytest.raises(ValueError, match="at least one value"):
        cv.build_grid({"epochs": []})
    with pytest.raises(ValueError, match="Invalid recipe"):
        cv.build_grid({"epochs": [0]})
    with pytest.raises(ValueError, match="Invalid recipe"):
        cv.build_grid({"learning_rate": [-1e-5]})
    with pytest.raises(ValueError, match="Invalid recipe"):
        cv.build_grid({"freeze_layers": [13]})


def test_grid_words_round_trip_through_the_command_line():
    spec = {"learning_rate": [1e-5, 2e-5], "epochs": [1, 2, 3]}
    words = cv.grid_tokens(spec)
    assert cv.parse_grid(words) == spec
    assert cv.build_grid(cv.parse_grid(words)).keys() == cv.build_grid(spec).keys()
    with pytest.raises(ValueError, match="Bad grid word"):
        cv.parse_grid(["epochs"])
    with pytest.raises(ValueError, match="Bad grid word"):
        cv.parse_grid(["colour=red"])


def test_resolve_configs_picks_a_grid_or_a_named_subset():
    assert list(cv.resolve_configs(None, None)) == [f"lr1e5_ep{n}" for n in range(1, 6)]
    grid = ["learning_rate=1e-05,2e-05", "epochs=1,2"]
    assert len(cv.resolve_configs(None, grid)) == 4
    subset = cv.resolve_configs(["lr2e5_ep2", "lr1e5_ep1"], grid)
    assert list(subset) == ["lr2e5_ep2", "lr1e5_ep1"]
    with pytest.raises(SystemExit, match="Unknown recipes"):
        cv.resolve_configs(["lr9e9_ep9"], grid)


def test_train_takes_a_grid_on_the_command_line():
    args = cv.parse_args(["train", "--grid", "epochs=1,2", "--configs", "lr1e5_ep2"])
    assert args.grid == ["epochs=1,2"] and args.configs == ["lr1e5_ep2"]
    assert cv.parse_args(["train"]).grid is None and cv.parse_args(["train"]).configs is None
