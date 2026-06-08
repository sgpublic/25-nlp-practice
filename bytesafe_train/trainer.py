from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    DataCollatorWithPadding,
    PrinterCallback,
    ProgressCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from bytesafe.byte_safe import DEFAULT_MODEL_DIR, MODEL_NAME, load_sequence_classifier, load_tokenizer
from utils.logger import get_logger
from bytesafe_train.dataset import load_train_val_datasets


logger = get_logger(__name__)


def env_default(name: str, default, cast):
    val = os.getenv(name)
    return cast(val) if val is not None else default


def env_flag(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.lower() in {"1", "true", "yes", "on"}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--batch_size", type=int, default=env_default("BATCH_SIZE", 30, int))
    parser.add_argument("--lr", type=float, default=env_default("LEARNING_RATE", 5e-4, float))
    parser.add_argument("--warmup_ratio", type=float, default=env_default("WARMUP_RATIO", 0.1, float))
    parser.add_argument("--epochs", type=int, default=env_default("EPOCHS", 60, int))
    parser.add_argument("--weight_decay", type=float, default=env_default("WEIGHT_DECAY", 0.01, float))
    parser.add_argument("--max_length", type=int, default=env_default("MAX_LENGTH", 768, int))
    parser.add_argument("--optimizer", default=os.getenv("OPTIMIZER", "adafactor"))
    parser.add_argument(
        "--lr_scheduler_type",
        choices=("constant_with_warmup", "linear", "cosine", "custom"),
        default=os.getenv("LR_SCHEDULER_TYPE", "custom"),
    )
    parser.add_argument(
        "--metric_lr_rules",
        default=os.getenv("METRIC_LR_RULES", "0.8:1e-5,0.85:51e-6,0.9:1e-7"),
        help="custom scheduler rules such as 0.88:5e-5,0.90:2e-5",
    )
    parser.add_argument("--dataloader_num_workers", type=int, default=env_default("DATALOADER_NUM_WORKERS", 0, int))
    parser.add_argument(
        "--loss_type",
        choices=("focal", "cross_entropy"),
        default=os.getenv("LOSS_TYPE", "focal"),
        help="training loss to use",
    )
    parser.add_argument(
        "--focal_gamma",
        type=float,
        default=env_default("FOCAL_GAMMA", 2.0, float),
        help="focusing parameter used by focal loss",
    )
    parser.add_argument(
        "--focal_alpha",
        default=os.getenv("FOCAL_ALPHA", "auto"),
        help="focal alpha weights: 'auto' or two comma-separated values such as 0.25,0.75",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=env_default("PATIENCE", 10, int),
        help="stop training after this many validation epochs without F1 improvement",
    )
    parser.add_argument(
        "--min_delta",
        type=float,
        default=env_default("MIN_DELTA", 0.0002, float),
        help="minimum validation F1 gain required to save a new best model",
    )
    parser.add_argument(
        "--early_stop_warmup_epochs",
        type=int,
        default=env_default("EARLY_STOP_WARMUP_EPOCHS", 0, int),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=os.getenv("DEVICE"),
        help="optional device hint; use 'cpu' to force CPU training",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.getenv("MODEL_PATH", DEFAULT_MODEL_DIR),
        help="Hugging Face model output directory",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=env_flag("VALIDATE"),
        help="only run validation against --model_path",
    )
    parser.add_argument(
        "--threshold_only",
        action="store_true",
        default=env_flag("THRESHOLD_ONLY"),
        help="only recompute the best positive-F1 threshold on the validation split",
    )
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default=os.getenv("PRETRAINED_MODEL", MODEL_NAME),
        help="base model used when starting a new training run",
    )

    return parser.parse_args()


class EvaluationLogCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        logger.info(
            "[epoch %.0f] eval_loss=%.4f accuracy=%.4f f1=%.4f threshold=%.4f precision=%.4f recall=%.4f",
            float(state.epoch or 0.0),
            metrics.get("eval_loss", 0.0),
            metrics.get("eval_accuracy", 0.0),
            metrics.get("eval_f1", 0.0),
            metrics.get("eval_threshold", 0.5),
            metrics.get("eval_precision", 0.0),
            metrics.get("eval_recall", 0.0),
        )


class MetricLrCallback(TrainerCallback):
    def __init__(self, rules: list[tuple[float, float]]) -> None:
        self.rules = sorted(rules)
        self.current_rule_index = -1
        self.target_lr: float | None = None

    def on_evaluate(self, args, state, control, metrics=None, optimizer=None, **kwargs):
        if not metrics:
            return

        f1 = metrics.get("eval_f1")
        if f1 is None:
            return

        next_rule_index = self.current_rule_index
        for index, (threshold, _) in enumerate(self.rules):
            if f1 >= threshold:
                next_rule_index = index

        if next_rule_index <= self.current_rule_index:
            return

        self.current_rule_index = next_rule_index
        threshold, lr = self.rules[next_rule_index]
        previous_lr = self.target_lr
        self.target_lr = lr
        self._apply_lr(optimizer)
        logger.info(
            "custom lr scheduler: eval_f1=%.4f reached %.4f, lr=%s -> %s",
            f1,
            threshold,
            previous_lr,
            lr,
        )

    def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
        self._apply_lr(optimizer)

    def _apply_lr(self, optimizer: Any | None) -> None:
        if optimizer is None or self.target_lr is None:
            return
        for group in optimizer.param_groups:
            group["lr"] = self.target_lr


class SaveBestModelCallback(TrainerCallback):
    def __init__(
            self,
            output_dir: str | Path,
            tokenizer: Any,
            *,
            patience: int,
            min_delta: float = 0.001,
            early_stop_warmup_epochs: int = 0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.tokenizer = tokenizer
        self.patience = patience
        self.min_delta = min_delta
        self.early_stop_warmup_epochs = early_stop_warmup_epochs
        self.best_f1 = -1.0
        self.best_threshold = 0.5
        self.bad_epochs = 0
        self.saved = False
        self.last_metrics: dict[str, float] = {}

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        if not metrics:
            return

        self.last_metrics = dict(metrics)
        f1 = metrics.get("eval_f1")
        if f1 is None:
            return

        epoch = float(state.epoch or 0.0)
        if epoch <= self.early_stop_warmup_epochs:
            logger.info(
                "[epoch %.0f] F1 ignored during early-stop warmup: current=%.4f, best=%.4f",
                epoch,
                f1,
                self.best_f1,
            )
            return

        if f1 > self.best_f1 + self.min_delta:
            previous_best = self.best_f1
            self.best_f1 = f1
            self.best_threshold = float(metrics.get("eval_threshold", self.best_threshold))
            self.bad_epochs = 0
            self._save(model or kwargs.get("model"), epoch)
            logger.info(
                "[epoch %.0f] saved best model to %s: f1=%.4f, threshold=%.4f, previous_best=%.4f",
                epoch,
                self.output_dir,
                f1,
                self.best_threshold,
                previous_best,
            )
            return

        self.bad_epochs += 1
        logger.info(
            "[epoch %.0f] F1 not improved: current=%.4f, best=%.4f, no_improve=%d/%d",
            epoch,
            f1,
            self.best_f1,
            self.bad_epochs,
            self.patience,
        )
        if self.patience > 0 and self.bad_epochs >= self.patience:
            control.should_training_stop = True

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if not self.saved:
            self._save(model or kwargs.get("model"), float(state.epoch or 0.0))
            logger.info("saved final model to %s", self.output_dir)

    def _save(self, model: Any, epoch: float) -> None:
        if model is None:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        unwrapped_model = model.module if hasattr(model, "module") else model
        unwrapped_model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        write_threshold_file(self.output_dir, self.best_threshold)
        (self.output_dir / "trainer_state.txt").write_text(
            f"best_f1={self.best_f1:.6f}\nbest_threshold={self.best_threshold:.6f}\nepoch={epoch:.0f}\n",
            encoding="utf-8",
        )
        self.saved = True


class FocalLossTrainer(Trainer):
    def __init__(
            self,
            *args,
            focal_alpha: torch.Tensor,
            focal_gamma: float = 2.0,
            **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.focal_alpha = focal_alpha.detach().float()
        self.focal_gamma = focal_gamma

    def compute_loss(
            self,
            model: torch.nn.Module,
            inputs: dict[str, torch.Tensor | Any],
            return_outputs: bool = False,
            num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs.get("labels")
        if labels is None:
            raise ValueError("FocalLossTrainer requires labels in the input batch")

        outputs = model(**inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
        labels = labels.to(logits.device).long()
        alpha = self.focal_alpha.to(logits.device)

        ce_loss = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_weight = alpha[labels] * torch.pow(1.0 - pt, self.focal_gamma)
        loss = (focal_weight * ce_loss).mean()

        return (loss, outputs) if return_outputs else loss


def _parse_metric_lr_rules(metric_lr_rules: str | None) -> list[tuple[float, float]]:
    if not metric_lr_rules:
        raise ValueError("--metric_lr_rules is required when --lr_scheduler_type custom")

    rules: list[tuple[float, float]] = []
    for raw_rule in metric_lr_rules.split(","):
        rule = raw_rule.strip()
        if not rule:
            continue

        try:
            raw_threshold, raw_lr = rule.split(":", maxsplit=1)
            threshold = float(raw_threshold.strip())
            lr = float(raw_lr.strip())
        except ValueError as exc:
            raise ValueError(
                "--metric_lr_rules must use comma-separated threshold:lr pairs, "
                "for example 0.88:5e-5,0.90:2e-5"
            ) from exc

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("--metric_lr_rules thresholds must be between 0 and 1")
        if lr <= 0.0:
            raise ValueError("--metric_lr_rules learning rates must be positive")

        rules.append((threshold, lr))

    if not rules:
        raise ValueError("--metric_lr_rules must contain at least one threshold:lr pair")

    return sorted(rules)


def _training_args_kwargs(args) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "output_dir": args.model_path,
        "learning_rate": args.lr,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size * 2,
        "num_train_epochs": args.epochs,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "optim": args.optimizer,
        "lr_scheduler_type": "constant_with_warmup" if args.lr_scheduler_type == "custom" else args.lr_scheduler_type,
        "eval_strategy": "epoch",
        "save_strategy": "no",
        "logging_strategy": "epoch",
        "report_to": "none",
        "dataloader_num_workers": args.dataloader_num_workers,
    }
    if args.loss_type == "cross_entropy":
        kwargs["label_smoothing_factor"] = 0.05

    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in parameters and "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")

    if args.device == "cpu":
        if "use_cpu" in parameters:
            kwargs["use_cpu"] = True
        elif "no_cuda" in parameters:
            kwargs["no_cuda"] = True

    return kwargs


def _label_counts(train_dataset) -> dict[int, int]:
    counts = {0: 0, 1: 0}
    raw_dataset = getattr(train_dataset, "dataset", train_dataset)
    samples = getattr(raw_dataset, "samples", None)

    if samples is not None:
        for _, label in samples:
            counts[int(label)] += 1
        return counts

    for item in train_dataset:
        label = item["labels"] if isinstance(item, dict) else item[1]
        counts[int(label)] += 1
    return counts


def _parse_focal_alpha(focal_alpha: str, label_counts: dict[int, int]) -> torch.Tensor:
    if focal_alpha == "auto":
        counts = [label_counts.get(label, 0) for label in (0, 1)]
        if any(count <= 0 for count in counts):
            raise ValueError(f"Cannot build automatic focal alpha from label counts: {label_counts}")

        inverse_counts = torch.tensor([1.0 / count for count in counts], dtype=torch.float)
        return inverse_counts / inverse_counts.sum()

    try:
        values = [float(part.strip()) for part in focal_alpha.split(",")]
    except ValueError as exc:
        raise ValueError("--focal_alpha must be 'auto' or two comma-separated floats") from exc

    if len(values) != 2:
        raise ValueError("--focal_alpha must contain exactly two values, for labels 0 and 1")
    if any(value < 0.0 for value in values):
        raise ValueError("--focal_alpha values must be non-negative")

    alpha = torch.tensor(values, dtype=torch.float)
    if alpha.sum().item() <= 0.0:
        raise ValueError("--focal_alpha values must not both be zero")
    return alpha


def find_best_positive_f1_threshold_from_logits(logits: Any, labels: Any) -> dict[str, float]:
    if isinstance(logits, tuple):
        logits = logits[0]

    probabilities = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    labels = np.asarray(labels)

    best_metrics = {
        "threshold": 0.5,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "accuracy": 0.0,
        "tp": 0.0,
        "fp": 0.0,
        "fn": 0.0,
        "tn": 0.0,
    }

    for threshold in (i / 1000 for i in range(1001)):
        predictions = (probabilities >= threshold).astype(int)
        tp = int(np.sum((predictions == 1) & (labels == 1)))
        fp = int(np.sum((predictions == 1) & (labels == 0)))
        fn = int(np.sum((predictions == 0) & (labels == 1)))
        tn = int(np.sum((predictions == 0) & (labels == 0)))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        denominator = precision + recall
        f1 = 2 * precision * recall / denominator if denominator else 0.0

        if f1 > best_metrics["f1"]:
            best_metrics = {
                "threshold": threshold,
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "accuracy": (tp + tn) / len(labels) if len(labels) else 0.0,
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "tn": float(tn),
            }

    return best_metrics


def write_threshold_file(model_path: str | Path, threshold: float) -> None:
    model_path = Path(model_path)
    model_path.mkdir(parents=True, exist_ok=True)
    threshold_data = {
        "default": 0.5,
        "global_f1": threshold,
        "positive_f1": threshold,
    }
    (model_path / "threshold.json").write_text(json.dumps(threshold_data, indent=2), encoding="utf-8")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    metrics = find_best_positive_f1_threshold_from_logits(logits, labels)
    return {
        "accuracy": metrics["accuracy"],
        "f1": metrics["f1"],
        "threshold": metrics["threshold"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "tp": metrics["tp"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tn": metrics["tn"],
    }


def build_trainer(args) -> tuple[Trainer, SaveBestModelCallback]:
    metric_lr_rules = None
    if args.lr_scheduler_type == "custom":
        metric_lr_rules = _parse_metric_lr_rules(args.metric_lr_rules)

    use_saved_model = args.validate or args.threshold_only
    model_source = args.model_path if use_saved_model else args.pretrained_model
    tokenizer_source = args.model_path if use_saved_model else args.pretrained_model

    tokenizer = load_tokenizer(tokenizer_source)
    train_dataset, val_dataset = load_train_val_datasets(tokenizer, max_length=args.max_length)
    model = load_sequence_classifier(model_source)

    save_best_callback = SaveBestModelCallback(
        output_dir=args.model_path,
        tokenizer=tokenizer,
        patience=args.patience,
        min_delta=args.min_delta,
        early_stop_warmup_epochs=args.early_stop_warmup_epochs,
    )
    callbacks: list[TrainerCallback] = [EvaluationLogCallback()]
    if metric_lr_rules is not None:
        logger.info("custom lr scheduler rules: %s", metric_lr_rules)
        if not args.validate and not args.threshold_only:
            callbacks.append(MetricLrCallback(metric_lr_rules))
    if not args.validate and not args.threshold_only:
        callbacks.append(save_best_callback)

    training_args = TrainingArguments(**_training_args_kwargs(args))
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "processing_class": tokenizer,
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": compute_metrics,
        "callbacks": callbacks,
    }

    if args.loss_type == "focal":
        counts = _label_counts(train_dataset)
        focal_alpha = _parse_focal_alpha(args.focal_alpha, counts)
        logger.info(
            "focal loss from train split: count_0=%d, count_1=%d, alpha_0=%.4f, alpha_1=%.4f, gamma=%.4f",
            counts[0],
            counts[1],
            focal_alpha[0].item(),
            focal_alpha[1].item(),
            args.focal_gamma,
        )
        trainer = FocalLossTrainer(
            **trainer_kwargs,
            focal_alpha=focal_alpha,
            focal_gamma=args.focal_gamma,
        )
    else:
        trainer = Trainer(**trainer_kwargs)
    trainer.remove_callback(PrinterCallback)
    trainer.remove_callback(ProgressCallback)
    return trainer, save_best_callback


def recompute_validation_threshold(trainer: Trainer, model_path: str | Path) -> dict[str, float]:
    model_path = Path(model_path)
    logger.info("finding best positive-F1 threshold on validation dataset...")

    predictions = trainer.predict(trainer.eval_dataset)
    metrics = find_best_positive_f1_threshold_from_logits(predictions.predictions, predictions.label_ids)
    best_threshold = metrics["threshold"]

    threshold_data = {
        "default": 0.5,
        "global_f1": best_threshold,
        "positive_f1": best_threshold,
    }

    write_threshold_file(model_path, best_threshold)
    logger.info(
        "positive_f1_threshold=%.4f, positive_f1=%.4f, precision=%.4f, recall=%.4f, "
        "tp=%d, fp=%d, fn=%d, saved to %s",
        best_threshold,
        metrics["f1"],
        metrics["precision"],
        metrics["recall"],
        int(metrics["tp"]),
        int(metrics["fp"]),
        int(metrics["fn"]),
        model_path / "threshold.json",
    )

    return threshold_data


def main():
    args = parse_args()
    logger.info(
        "batch_size=%d, lr=%s, warmup_ratio=%s, weight_decay=%s, max_length=%d, "
        "optimizer=%s, lr_scheduler_type=%s, metric_lr_rules=%s, "
        "loss_type=%s, focal_alpha=%s, focal_gamma=%s, "
        "min_delta=%s, epochs=%d, patience=%d, model_path=%s, pretrained_model=%s, device=%s",
        args.batch_size,
        args.lr,
        args.warmup_ratio,
        args.weight_decay,
        args.max_length,
        args.optimizer,
        args.lr_scheduler_type,
        args.metric_lr_rules,
        args.loss_type,
        args.focal_alpha,
        args.focal_gamma,
        args.min_delta,
        args.epochs,
        args.patience,
        args.model_path,
        args.pretrained_model,
        args.device,
    )

    trainer, save_best_callback = build_trainer(args)

    if args.threshold_only:
        threshold_data = recompute_validation_threshold(trainer, args.model_path)
        logger.info("threshold_data=%s", threshold_data)
        return

    if args.validate:
        metrics = trainer.evaluate()
        logger.info(
            "val_loss=%.4f, val_acc=%.4f, val_f1=%.4f, threshold=%.4f, precision=%.4f, recall=%.4f",
            metrics.get("eval_loss", 0.0),
            metrics.get("eval_accuracy", 0.0),
            metrics.get("eval_f1", 0.0),
            metrics.get("eval_threshold", 0.5),
            metrics.get("eval_precision", 0.0),
            metrics.get("eval_recall", 0.0),
        )
        return

    trainer.train()
    if save_best_callback.saved:
        logger.info(
            "best_val_positive_f1=%.4f, best_threshold=%.4f, saved Hugging Face model to %s",
            save_best_callback.best_f1,
            save_best_callback.best_threshold,
            args.model_path,
        )


if __name__ == "__main__":
    main()
