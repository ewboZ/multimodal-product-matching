"""Run a validation-only, resumable Optuna search for mmBERT-small."""

import argparse
import gc
import json
from pathlib import Path

import optuna
import torch
from optuna.trial import TrialState
from transformers import TrainerCallback

from train_title_classifier import main as train

BASELINE = {"learning_rate": 2e-5, "epochs": 2, "weight_decay": 0.01}
MODEL = "models/mmBERT-small"
PREVIOUS = Path("runs/title-classification/v2-seed1234-t4/mmBERT-small/metrics.json")


class ReportValidation(TrainerCallback):
    def __init__(self, trial):
        self.trial = trial

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        score = float(metrics["eval_macro_f1"])
        self.trial.report(score, step=round(state.epoch))
        if self.trial.should_prune():
            raise optuna.TrialPruned(f"epoch {state.epoch}: Macro-F1 {score:.4f}")


def run(path, settings, seed, callback=None):
    try:
        return train(
            [
                MODEL, str(path), "--seed", str(seed),
                "--epochs", str(settings["epochs"]),
                "--learning-rate", str(settings["learning_rate"]),
                "--weight-decay", str(settings["weight_decay"]),
            ],
            callbacks=[callback] if callback else None, save_only_model=True,
        )
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def read_result(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--trials", type=int, default=8)
    args = parser.parse_args()

    study = optuna.create_study(
        study_name="mmbert-title-v2",
        storage=f"sqlite:///{(args.run / 'study.sqlite3').resolve()}",
        direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=1234, n_startup_trials=3),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    )
    if not study.trials:
        study.enqueue_trial({"learning_rate": 3e-5, "epochs": 2, "weight_decay": 0.01})
        study.enqueue_trial({"learning_rate": 2e-5, "epochs": 3, "weight_decay": 0.01})

    def objective(trial):
        settings = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
            "epochs": trial.suggest_int("epochs", 2, 3),
            "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 0.01, 0.05]),
        }
        result = run(args.run / f"trial-{trial.number:02d}", settings, 1234, ReportValidation(trial))
        trial.set_user_attr("validation_accuracy", float(result["metrics"]["val_accuracy"]))
        trial.set_user_attr("train_seconds", float(result["train_metrics"]["train_runtime"]))
        return float(result["metrics"]["val_macro_f1"])

    # Recover a completed run if an SSH interruption prevented the study from recording it.
    for trial in study.get_trials(states=(TrialState.RUNNING,)):
        metrics_file = args.run / f"trial-{trial.number:02d}" / "metrics.json"
        if metrics_file.is_file():
            study.tell(trial.number, float(read_result(metrics_file)["metrics"]["val_macro_f1"]))
        else:
            study.tell(trial.number, state=TrialState.FAIL)
    counted = len(study.get_trials(states=(TrialState.COMPLETE, TrialState.PRUNED)))
    if counted < args.trials:
        study.optimize(objective, n_trials=args.trials - counted, gc_after_trial=True)

    best = study.best_trial
    base1 = read_result(PREVIOUS)
    base2_path = args.run / "baseline-seed2027"
    best2_path = args.run / "best-seed2027"
    for directory, config in ((base2_path, BASELINE), (best2_path, best.params)):
        if not (directory / "metrics.json").is_file():
            run(directory, config, 2027)
    base2 = read_result(base2_path / "metrics.json")
    best2 = read_result(best2_path / "metrics.json")
    scores = {
        "baseline_seed1234": base1["metrics"]["val_macro_f1"],
        "baseline_seed2027": base2["metrics"]["val_macro_f1"],
        "best_seed1234": best.value,
        "best_seed2027": best2["metrics"]["val_macro_f1"],
    }
    gain_original = scores["best_seed1234"] - scores["baseline_seed1234"]
    gain_repeat = scores["best_seed2027"] - scores["baseline_seed2027"]
    chosen = args.run / f"trial-{best.number:02d}" / "model" if min(gain_original, gain_repeat) > 0 else PREVIOUS.parent / "model"
    summary = {
        "best_trial": best.number, "best_params": best.params, "validation_scores": scores,
        "gain_seed1234": gain_original, "gain_seed2027": gain_repeat,
        "selection_rule": "Use the tuned configuration only if it beats baseline on both seeds.",
        "selected_checkpoint": str(chosen),
        "trials": [
            {"id": t.number, "state": t.state.name, "params": t.params, "value": t.value,
             "val_macro_f1_by_epoch": t.intermediate_values, "metrics": t.user_attrs}
            for t in study.trials
        ],
    }
    if not (chosen / "model.safetensors").is_file():
        raise FileNotFoundError(chosen)
    save_json(args.run / "summary.json", summary)


if __name__ == "__main__":
    main()
