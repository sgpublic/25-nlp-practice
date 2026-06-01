import argparse
import csv

import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, f1_score

from utils.logger import get_logger


logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="outputs/val.csv")
    parser.add_argument("--output", type=str, default="outputs/auc.png")
    return parser.parse_args()


def main():
    args = parse_args()

    true_labels = []
    positive_probs = []

    with open(args.input, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            true_labels.append(int(row["true_label"]))
            positive_probs.append(float(row["positive_probability"]))

    auc = roc_auc_score(true_labels, positive_probs)

    thresholds = [i / 1000 for i in range(1000)]
    best_f1 = 0.0
    best_threshold = 0.0

    for t in thresholds:
        preds = [1 if p >= t else 0 for p in positive_probs]
        f1 = f1_score(true_labels, preds, pos_label=1)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    fpr, tpr, _ = roc_curve(true_labels, positive_probs)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(args.output, dpi=150)

    logger.info("AUC: %.4f", auc)
    logger.info("Best threshold: %.3f", best_threshold)
    logger.info("Best F1 (positive class): %.4f", best_f1)
    logger.info("Saved ROC curve to %s", args.output)


if __name__ == "__main__":
    main()
