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
TRAIN_RATIO = 0.90
VAL_RATIO = 0.10
SEED_FILE = ROOT / "seed.txt"


def save_split_seed(seed: int = SPLIT_SEED) -> None:
    SEED_FILE.write_text(f"{seed}\n", encoding="utf-8")


def stratified_split(
        samples: list[Tuple[str, int]],
        train_ratio: float = TRAIN_RATIO,
        val_ratio: float = VAL_RATIO,
        seed: int = SPLIT_SEED,
) -> tuple[list[Tuple[str, int]], list[Tuple[str, int]]]:
    total = len(samples)
    train_size = int(total * train_ratio)
    if not math.isclose(train_ratio + val_ratio, 1.0):
        raise ValueError("train_ratio and val_ratio must sum to 1.0")

    label_to_indices = defaultdict(list)
    for index, (_, label) in enumerate(samples):
        label_to_indices[label].append(index)

    rng = random.Random(seed)
    label_train_counts = {}
    train_remainders = []

    for label, indices in label_to_indices.items():
        rng.shuffle(indices)
        n = len(indices)
        exact_train = n * train_ratio

        train_count = math.floor(exact_train)

        label_train_counts[label] = train_count

        train_remainders.append((exact_train - train_count, label))

    remaining_train = train_size - sum(label_train_counts.values())
    for _, label in sorted(train_remainders, reverse=True)[:remaining_train]:
        label_train_counts[label] += 1

    train_indices = set()
    val_indices = set()

    for label, indices in label_to_indices.items():
        offset = 0
        train_count = label_train_counts[label]

        train_indices.update(indices[offset:offset + train_count])
        offset += train_count
        val_indices.update(indices[offset:])

    train_samples = [sample for index, sample in enumerate(samples) if index in train_indices]
    val_samples = [sample for index, sample in enumerate(samples) if index in val_indices]

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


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
        train_samples, val_samples = stratified_split(samples)
        if split == "train":
            self.samples = train_samples
        elif split == "val":
            self.samples = val_samples
        else:
            raise ValueError(f"Unknown split: {split}")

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
