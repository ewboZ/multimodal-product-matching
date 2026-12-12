"""Train and evaluate a 21-class product-title encoder on the fixed v2 split."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

DATA = Path("data/processed/classification_split_v2_seed1234")
CLASSES = Path("data/processed/classification_v2/classification_metadata.json")


class Titles(Dataset):
    def __init__(self, path, tokenizer, max_length, expected_sha, limit=None):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f"Unexpected split checksum: {path}")
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))[:limit]
        self.labels = [int(row["category_id"]) for row in rows]
        self.tokens = tokenizer(
            [row["title"] for row in rows], truncation=True, max_length=max_length,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {**{key: value[index] for key, value in self.tokens.items()}, "labels": self.labels[index]}


def main(argv=None, *, callbacks=None, save_only_model=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args(argv)
    if args.test and args.smoke:
        parser.error("--test and --smoke are mutually exclusive")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the agreed comparison.")

    set_seed(args.seed)
    classes = json.loads(CLASSES.read_text(encoding="utf-8"))
    split = json.loads((DATA / "split_metadata.json").read_text(encoding="utf-8"))
    if split["source_sha256"] != classes["csv_sha256"]:
        raise ValueError("Split and taxonomy dataset versions differ.")
    names = {c["id"]: c["name"] for c in classes["classes"]}
    labels = sorted(names)
    base_config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, use_fast=base_config.model_type != "deberta-v2",
    )
    model_args = dict(local_files_only=True, num_labels=len(names), id2label=names,
                      label2id={name: label for label, name in names.items()})
    if base_config.model_type == "modernbert":
        model_args["attn_implementation"] = "sdpa"
        model_args["reference_compile"] = False
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **model_args)
    params = sum(p.numel() for p in model.parameters())

    def titles(split_name):
        return Titles(DATA / f"{split_name}.csv", tokenizer, args.max_length,
                      split["splits"][split_name]["sha256"], limit=128 if args.smoke else None)

    def metrics(prediction):
        scores, references = prediction
        predicted = scores.argmax(axis=-1)
        return {
            "accuracy": accuracy_score(references, predicted),
            "macro_f1": f1_score(references, predicted, labels=labels, average="macro", zero_division=0),
        }

    train_data = None if args.test else titles("train")
    eval_data = titles("test" if args.test else "val")
    args.output.mkdir(parents=True, exist_ok=False)
    settings = TrainingArguments(
        output_dir=str(args.output / "checkpoints"),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=2 if args.smoke else -1,
        warmup_ratio=0.1, weight_decay=args.weight_decay,
        fp16=not args.fp32,
        eval_strategy="no" if args.test or args.smoke else "epoch",
        save_strategy="no" if args.test or args.smoke else "epoch",
        save_total_limit=2,
        save_only_model=save_only_model,
        load_best_model_at_end=not (args.test or args.smoke),
        metric_for_best_model="macro_f1", greater_is_better=True,
        seed=args.seed, data_seed=args.seed,
        group_by_length=True,
        logging_steps=50, logging_first_step=True,
        report_to="none", disable_tqdm=True,
    )
    trainer = Trainer(
        model=model, args=settings, train_dataset=train_data,
        eval_dataset=eval_data, processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        compute_metrics=metrics,
        callbacks=callbacks,
    )
    # A lower starting scale avoids early FP16 gradient overflows on the T4.
    scaler = trainer.accelerator.scaler
    if scaler is not None:
        scaler_state = scaler.state_dict()
        scaler_state["scale"] = 128.0
        scaler.load_state_dict(scaler_state)
    started = time.perf_counter()
    train_metrics = trainer.train().metrics if not args.test else {}
    predictions = trainer.predict(eval_data, metric_key_prefix="test" if args.test else "val")
    if not args.smoke and not args.test:
        trainer.save_model(str(args.output / "model"))
    settings_info = vars(args).copy()
    settings_info.update(model=str(args.model), output=str(args.output))
    result = {
        "config": settings_info, "parameters": params,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "transformers": transformers.__version__,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "total_seconds": round(time.perf_counter() - started, 2),
        "train_metrics": train_metrics, "metrics": predictions.metrics,
        "per_category": classification_report(
            predictions.label_ids, predictions.predictions.argmax(axis=-1),
            labels=labels, target_names=[names[label] for label in labels], output_dict=True, zero_division=0,
        ),
    }
    (args.output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(predictions.metrics)
    return result


if __name__ == "__main__":
    main()
