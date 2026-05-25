import argparse
import math
import os

import torch
from torch.nn import Module, DataParallel
from transformers import Adafactor, get_constant_schedule_with_warmup

from bytesafe.byte_safe import ByteSafe
from bytesafe_train.dataset import TrainDataset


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

    parser.add_argument(
        "--batch_size",
        type=int,
        default=env_default("BATCH_SIZE", 15, int),
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=env_default("LEARNING_RATE", 1e-4, float),
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=env_default("WARMUP_RATIO", 0.1, float),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=env_default("EPOCHS", 50, int),
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=env_default("PATIENCE", 5, int),
        help="stop training after this many consecutive epochs without validation F1 improvement",
    )
    parser.add_argument(
        "--min_delta",
        type=float,
        default=env_default("MIN_DELTA", 0.001, float),
        help="minimum improvement in validation F1 to be considered an improvement",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=os.getenv("DEVICE"),
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.getenv("MODEL_PATH", "model_save/bytesave.pt"),
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=env_flag("VALIDATE"),
        help="only run validation and print validation F1",
    )

    return parser.parse_args()


def build_class_weights(dataset: TrainDataset, device: torch.device) -> torch.Tensor:
    counts = {0: 0, 1: 0}
    for _, label in dataset.samples:
        counts[label] += 1

    total = sum(counts.values())
    num_classes = len(counts)
    # weights = [
    #     total / (num_classes * counts[label]) if counts[label] else 0.0
    #     for label in sorted(counts)
    # ]
    weights = [1.0, 2.0]

    print(
        "class weight from train split: "
        f"count_0={counts[0]}, count_1={counts[1]}, "
        f"weight_0={weights[0]:.4f}, weight_1={weights[1]:.4f}"
    )

    return torch.tensor(weights, dtype=torch.float, device=device)


def evaluate(
        model: Module,
        loader,
        device: torch.device,
) -> dict[str, float]:
    model.eval()

    val_loss = 0.0
    val_steps = 0
    correct = 0
    total = 0
    prediction_counts = {0: 0, 1: 0}
    confusion = {
        0: {"tp": 0, "fp": 0, "fn": 0},
        1: {"tp": 0, "fp": 0, "fn": 0},
    }

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )

            loss = outputs["loss"].mean()
            logits = outputs["logits"]
            predictions = logits.argmax(dim=1)
            labels = batch["labels"]

            val_loss += loss.item()
            val_steps += 1
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            prediction_counts[0] += (predictions == 0).sum().item()
            prediction_counts[1] += (predictions == 1).sum().item()

            for label in confusion:
                confusion[label]["tp"] += (
                    (predictions == label) & (labels == label)
                ).sum().item()
                confusion[label]["fp"] += (
                    (predictions == label) & (labels != label)
                ).sum().item()
                confusion[label]["fn"] += (
                    (predictions != label) & (labels == label)
                ).sum().item()

    counts = confusion[1]
    precision_denominator = counts["tp"] + counts["fp"]
    recall_denominator = counts["tp"] + counts["fn"]
    precision = counts["tp"] / precision_denominator if precision_denominator else 0.0
    recall = counts["tp"] / recall_denominator if recall_denominator else 0.0
    f1_denominator = precision + recall
    f1 = 2 * precision * recall / f1_denominator if f1_denominator else 0.0

    return {
        "loss": val_loss / val_steps if val_steps else math.inf,
        "accuracy": correct / total if total else 0.0,
        "f1": f1,
        "prediction_0": prediction_counts[0],
        "prediction_1": prediction_counts[1],
    }


def main():
    args = parse_args()

    # ===== device =====
    if args.device is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = args.device

    device = torch.device(device_str)

    print(
        f"device={device}, batch_size={args.batch_size}, lr={args.lr}, "
        f"warmup_ratio={args.warmup_ratio}, min_delta={args.min_delta}, "
        f"epochs={args.epochs}, patience={args.patience}, model_path={args.model_path}"
    )

    # ===== data =====
    train_loader = TrainDataset.loader(
        batch_size=args.batch_size,
        split="train",
        shuffle=True,
    )
    val_loader = TrainDataset.loader(
        batch_size=args.batch_size,
        split="val",
        shuffle=False,
    )

    # ===== model =====
    model = ByteSafe(model_path=args.model_path if args.validate else None).to(device)
    model = DataParallel(model)
    # model.freeze_encoder()

    if args.validate:
        val_metrics = evaluate(model, val_loader, device)
        print(
            f"val_loss={val_metrics['loss']:.4f}, "
            f"val_acc={val_metrics['accuracy']:.4f}, val_f1={val_metrics['f1']:.4f}, "
            f"val_pred_0={val_metrics['prediction_0']}, "
            f"val_pred_1={val_metrics['prediction_1']}"
        )
        return

    class_weights = build_class_weights(train_loader.dataset, device)  # ty:ignore[invalid-argument-type]
    model.loss_fn = torch.nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=0.05,
    )
    # model.loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = Adafactor(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.lr,
        scale_parameter=False,
        relative_step=False,
    )
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)

    # ===== training =====
    model.train()
    best_f1 = -math.inf
    epochs_without_improvement = 0
    saved = False

    for epoch in range(args.epochs):
        print(f"epoch {epoch + 1}/{args.epochs}")

        epoch_loss = 0.0
        epoch_steps = 0
        epoch_correct = 0
        epoch_samples = 0
        epoch_prediction_counts = {0: 0, 1: 0}

        model.train()

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )

            loss = outputs["loss"].mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_steps += 1

            predictions = outputs["logits"].argmax(dim=1)
            batch_correct = (predictions == batch["labels"]).sum().item()
            batch_samples = batch["labels"].size(0)
            batch_acc = batch_correct / batch_samples
            batch_pred_0 = (predictions == 0).sum().item()
            batch_pred_1 = (predictions == 1).sum().item()

            epoch_correct += batch_correct
            epoch_samples += batch_samples
            epoch_prediction_counts[0] += batch_pred_0
            epoch_prediction_counts[1] += batch_pred_1
            running_acc = epoch_correct / epoch_samples

            if step % 10 == 0:
                print(
                    f"step={step}, loss={loss.item():.4f}, "
                    f"batch_acc={batch_acc:.4f}, running_acc={running_acc:.4f}, "
                    f"batch_pred={batch_pred_0}/{batch_pred_1}, "
                    f"running_pred={epoch_prediction_counts[0]}/{epoch_prediction_counts[1]}"
                )

        if epoch_steps == 0:
            print("skip save: no training batches")
            continue

        avg_loss = epoch_loss / epoch_steps
        epoch_acc = epoch_correct / epoch_samples
        val_metrics = evaluate(model, val_loader, device)

        print(
            f"epoch_loss={avg_loss:.4f}, epoch_acc={epoch_acc:.4f}, "
            f"train_pred_0={epoch_prediction_counts[0]}, "
            f"train_pred_1={epoch_prediction_counts[1]}, "
            f"val_loss={val_metrics['loss']:.4f}, "
            f"val_acc={val_metrics['accuracy']:.4f}, val_f1={val_metrics['f1']:.4f}, "
            f"val_pred={val_metrics['prediction_0']}/{val_metrics['prediction_1']}, "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        scheduler.step()

        if val_metrics["f1"] > best_f1 + args.min_delta:
            best_f1 = val_metrics["f1"]
            epochs_without_improvement = 0
            model.module.save(args.model_path)
            saved = True
            print(f"saved model to {args.model_path}, best_f1={best_f1:.4f}")
        else:
            epochs_without_improvement += 1
            print(
                f"no val_f1 improvement for {epochs_without_improvement}/"
                f"{args.patience} epochs, best_f1={best_f1:.4f}"
            )

            if args.patience > 0 and epochs_without_improvement >= args.patience:
                print(f"early stopping: val_f1 did not improve for {args.patience} epochs")
                break

    if not saved:
        model.module.save(args.model_path)
        print(f"saved final model to {args.model_path}")


if __name__ == "__main__":
    main()
