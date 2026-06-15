from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from bytesafe import TEST_DATASET, TRAIN_DATASET
from bytesafe.byte_safe import DEFAULT_MODEL_DIR, ByteSafeClassifier
from utils.logger import get_logger
from bytesafe_infer.test_dataset import TestDataset
from bytesafe_train.dataset import TrainDataset


logger = get_logger(__name__)


def env_default(name: str, default, cast):
    val = os.getenv(name)
    return cast(val) if val is not None else default


def env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.lower() in {"1", "true", "yes", "y", "on"}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--batch_size", type=int, default=env_default("BATCH_SIZE", 200, int))
    parser.add_argument("--device", type=str, default=os.getenv("DEVICE", "auto"))
    parser.add_argument("--max_length", type=int, default=env_default("MAX_LENGTH", 768, int))
    parser.add_argument("--model_path", type=str, default=os.getenv("MODEL_PATH", DEFAULT_MODEL_DIR))
    parser.add_argument("--text", type=str, default=os.getenv("TEXT"), help="single text to classify")
    parser.add_argument(
        "--input_file",
        type=str,
        default=os.getenv("INPUT_FILE", str(TEST_DATASET)),
        help="CSV/TSV file with a comment column",
    )
    parser.add_argument("--output_file", type=str, default=os.getenv("OUTPUT_FILE", "outputs/sample.csv"))
    parser.add_argument(
        "--threshold",
        type=float,
        default=env_default("THRESHOLD", None, float),
        help="manual positive-class threshold; defaults to saved model thresholds when omitted",
    )
    parser.add_argument(
        "--positive_ratio",
        type=float,
        default=env_default("POSITIVE_RATIO", None, float),
        help="manual positive prediction ratio, e.g. 0.1511 marks the top 15.11%% probabilities positive",
    )
    parser.add_argument(
        "--quantize_encoder_int8",
        action="store_true",
        default=env_bool("QUANTIZE_ENCODER_INT8", False),
        help="deprecated; ignored because inference now uses the Transformers model directly",
    )
    parser.add_argument(
        "--use_train_dataset",
        action="store_true",
        default=env_bool("USE_TRAIN_DATASET", False),
        help="use training dataset instead of test dataset",
    )

    args = parser.parse_args()
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0.0 and 1.0")
    if args.positive_ratio is not None and not 0.0 <= args.positive_ratio <= 1.0:
        parser.error("--positive_ratio must be between 0.0 and 1.0")
    if args.threshold is not None and args.positive_ratio is not None:
        parser.error("--threshold and --positive_ratio cannot be used together")
    if args.text is not None and args.positive_ratio is not None:
        parser.error("--positive_ratio cannot be used with --text")

    return args


def apply_positive_ratio(rows: list[dict[str, int | str | float]], positive_ratio: float) -> None:
    rows.sort(key=lambda x: x["positive_probability"], reverse=True)
    positive_count = round(len(rows) * positive_ratio)
    for index, row in enumerate(rows):
        row["predicted_label"] = 1 if index < positive_count else 0


def save_sample(output_file: str, rows: list[dict[str, int | str | float]]) -> None:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "predicted_label", "positive_probability"])
        writer.writeheader()
        writer.writerows(rows)


def save_train_sample(output_file: str, rows: list[dict[str, int | float | str]]) -> None:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "true_label", "predicted_label", "positive_probability"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    logger.info(
        "device=%s, batch_size=%d, max_length=%d, model_path=%s, input_file=%s, output_file=%s, "
        "quantize_encoder_int8=%s, threshold=%s, positive_ratio=%s",
        args.device,
        args.batch_size,
        args.max_length,
        args.model_path,
        args.input_file,
        args.output_file,
        args.quantize_encoder_int8,
        args.threshold,
        args.positive_ratio,
    )

    classifier = ByteSafeClassifier(
        model_path=args.model_path,
        max_length=args.max_length,
        device=args.device,
    )

    if args.text is not None:
        result = classifier.invoke(args.text, threshold=args.threshold)
        logger.info("label=%s, positive_probability=%.6f", result["label"], result["positive_probability"])
        return

    if args.use_train_dataset:
        dataset = TrainDataset(file_path=TRAIN_DATASET, delimiter="\t", split="val")
        texts = [text for text, _ in dataset.samples]
        true_labels = [label for _, label in dataset.samples]
        positive_probs = classifier.positive_probabilities(texts, batch_size=args.batch_size)

        if args.threshold is not None or args.positive_ratio is not None:
            sample_rows = []
            for text, true_label, prob in zip(texts, true_labels, positive_probs, strict=True):
                sample_rows.append({
                    "text": text,
                    "true_label": true_label,
                    "predicted_label": 1 if args.threshold is not None and prob >= args.threshold else 0,
                    "positive_probability": prob,
                })
            if args.positive_ratio is not None:
                apply_positive_ratio(sample_rows, args.positive_ratio)
                decision_log = f"positive_ratio={args.positive_ratio:.4f}"
            else:
                sample_rows.sort(key=lambda x: x["positive_probability"], reverse=True)
                decision_log = f"threshold={args.threshold:.4f}"
            save_train_sample(args.output_file, sample_rows)
            positive_count = sum(1 for row in sample_rows if row["predicted_label"] == 1)
            total_count = len(sample_rows)
            positive_ratio = positive_count / total_count if total_count > 0 else 0
            logger.info("saved train-format predictions to %s (%s)", args.output_file, decision_log)
            logger.info(
                "  positive_count=%d, total=%d, ratio=%.4f (%.2f%%)",
                positive_count,
                total_count,
                positive_ratio,
                positive_ratio * 100,
            )
            return

        thresholds = {
            "default": classifier.default_threshold,
            "global_f1": classifier.global_f1_threshold,
            "positive_f1": classifier.positive_f1_threshold,
        }

        for name, threshold in thresholds.items():
            sample_rows = []
            for text, true_label, prob in zip(texts, true_labels, positive_probs, strict=True):
                sample_rows.append({
                    "text": text,
                    "true_label": true_label,
                    "predicted_label": 1 if prob >= threshold else 0,
                    "positive_probability": prob,
                })
            sample_rows.sort(key=lambda x: x["positive_probability"], reverse=True)
            output_file = args.output_file.replace(".csv", f"_{name}.csv")
            save_train_sample(output_file, sample_rows)
            positive_count = sum(1 for row in sample_rows if row["predicted_label"] == 1)
            total_count = len(sample_rows)
            positive_ratio = positive_count / total_count if total_count > 0 else 0
            logger.info("saved train-format predictions to %s (threshold=%.4f)", output_file, threshold)
            logger.info(
                "  positive_count=%d, total=%d, ratio=%.4f (%.2f%%)",
                positive_count,
                total_count,
                positive_ratio,
                positive_ratio * 100,
            )
    else:
        dataset = TestDataset(file_path=args.input_file, delimiter=",")
        ids = [row_id for row_id, _ in dataset.samples]
        texts = [text for _, text in dataset.samples]
        positive_probs = classifier.positive_probabilities(texts, batch_size=args.batch_size)

        if args.threshold is not None or args.positive_ratio is not None:
            sample_rows = []
            for row_id, prob in zip(ids, positive_probs, strict=True):
                sample_rows.append({
                    "id": row_id,
                    "predicted_label": 1 if args.threshold is not None and prob >= args.threshold else 0,
                    "positive_probability": prob,
                })
            if args.positive_ratio is not None:
                apply_positive_ratio(sample_rows, args.positive_ratio)
                decision_log = f"positive_ratio={args.positive_ratio:.4f}"
            else:
                sample_rows.sort(key=lambda x: x["positive_probability"], reverse=True)
                decision_log = f"threshold={args.threshold:.4f}"
            save_sample(args.output_file, sample_rows)
            positive_count = sum(1 for row in sample_rows if row["predicted_label"] == 1)
            total_count = len(sample_rows)
            positive_ratio = positive_count / total_count if total_count > 0 else 0
            logger.info("saved sample-format predictions to %s (%s)", args.output_file, decision_log)
            logger.info(
                "  positive_count=%d, total=%d, ratio=%.4f (%.2f%%)",
                positive_count,
                total_count,
                positive_ratio,
                positive_ratio * 100,
            )
            return

        thresholds = {
            "default": classifier.default_threshold,
            "global_f1": classifier.global_f1_threshold,
            "positive_f1": classifier.positive_f1_threshold,
        }

        for name, threshold in thresholds.items():
            sample_rows = []
            for row_id, prob in zip(ids, positive_probs, strict=True):
                sample_rows.append({
                    "id": row_id,
                    "predicted_label": 1 if prob >= threshold else 0,
                    "positive_probability": prob,
                })
            sample_rows.sort(key=lambda x: x["positive_probability"], reverse=True)
            output_file = args.output_file.replace(".csv", f"_{name}.csv")
            save_sample(output_file, sample_rows)
            positive_count = sum(1 for row in sample_rows if row["predicted_label"] == 1)
            total_count = len(sample_rows)
            positive_ratio = positive_count / total_count if total_count > 0 else 0
            logger.info("saved sample-format predictions to %s (threshold=%.4f)", output_file, threshold)
            logger.info(
                "  positive_count=%d, total=%d, ratio=%.4f (%.2f%%)",
                positive_count,
                total_count,
                positive_ratio,
                positive_ratio * 100,
            )


if __name__ == "__main__":
    main()
