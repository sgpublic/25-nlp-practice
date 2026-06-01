from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Tuple

from torch.utils.data import Dataset
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from bytesafe import ROOT, TRAIN_DATASET


SPLIT_SEED = 13145
TRAIN_SIZE = 8000
SEED_FILE = ROOT / "seed.txt"


def save_split_seed(seed: int = SPLIT_SEED) -> None:
    SEED_FILE.write_text(f"{seed}\n", encoding="utf-8")


def stratified_split(
        samples: list[Tuple[str, int]],
        train_size: int = TRAIN_SIZE,
        seed: int = SPLIT_SEED,
) -> tuple[list[Tuple[str, int]], list[Tuple[str, int]]]:
    total = len(samples)
    train_size = min(train_size, total)
    holdout_size = total - train_size

    if holdout_size == 0:
        return samples, []

    label_to_indices = defaultdict(list)
    for index, (_, label) in enumerate(samples):
        label_to_indices[label].append(index)

    rng = random.Random(seed)
    label_holdout_counts = {}
    remainders = []
    assigned = 0

    for label, indices in label_to_indices.items():
        rng.shuffle(indices)
        exact_count = len(indices) * holdout_size / total
        holdout_count = math.floor(exact_count)
        label_holdout_counts[label] = holdout_count
        assigned += holdout_count
        remainders.append((exact_count - holdout_count, label))

    for _, label in sorted(remainders, reverse=True)[:holdout_size - assigned]:
        label_holdout_counts[label] += 1

    holdout_indices = set()
    for label, indices in label_to_indices.items():
        holdout_indices.update(indices[:label_holdout_counts[label]])

    train_samples = [
        sample for index, sample in enumerate(samples)
        if index not in holdout_indices
    ]
    holdout_samples = [
        sample for index, sample in enumerate(samples)
        if index in holdout_indices
    ]

    rng.shuffle(train_samples)
    rng.shuffle(holdout_samples)
    return train_samples, holdout_samples


class TrainDataset(Dataset[tuple[str, int]]):
    def __init__(
            self,
            file_path: Path = TRAIN_DATASET,
            delimiter: str = "	",
            split: str = "train",
    ):
        samples = []

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                text = row["comment"]
                label = int(row["label"])
                samples.append((text, label))

        save_split_seed()
        train_samples, holdout_samples = stratified_split(samples)
        self.samples = train_samples if split == "train" else holdout_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[str, int]:
        return self.samples[index]


class TokenizedTrainDataset(Dataset[dict[str, Any]]):
    def __init__(
            self,
            dataset: TrainDataset,
            tokenizer: PreTrainedTokenizerBase,
            max_length: int = 512,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        text, label = self.dataset[index]
        encoded = self.tokenizer(text, truncation=True, max_length=self.max_length)
        encoded["labels"] = label
        return encoded


def load_train_val_datasets(
        tokenizer: PreTrainedTokenizerBase,
        file_path: Path = TRAIN_DATASET,
        delimiter: str = "	",
        max_length: int = 512,
) -> tuple[TokenizedTrainDataset, TokenizedTrainDataset]:
    train_dataset = TrainDataset(file_path=file_path, delimiter=delimiter, split="train")
    val_dataset = TrainDataset(file_path=file_path, delimiter=delimiter, split="val")
    return (
        TokenizedTrainDataset(train_dataset, tokenizer, max_length=max_length),
        TokenizedTrainDataset(val_dataset, tokenizer, max_length=max_length),
    )
