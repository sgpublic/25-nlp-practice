from pathlib import Path
import csv
import math
import random
from collections import defaultdict
from typing import Tuple

from torch.utils.data import Dataset, DataLoader

from bytesafe import ROOT, TRAIN_DATASET
from bytesafe.byte_safe import ByteSafe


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


class TrainDataset(Dataset):
    def __init__(
            self,
            file_path: Path,
            delimiter: str = ",",
            split: str = "train",
    ):
        self.samples = []

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                text = row["comment"]
                label = int(row["label"])
                self.samples.append((text, label))

        save_split_seed()
        train_samples, holdout_samples = stratified_split(self.samples)
        self.samples = train_samples if split == "train" else holdout_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    @classmethod
    def collate_fn(cls, batch: list[Tuple[str, int]]):
        texts = [x[0] for x in batch]
        labels = [x[1] == 1 for x in batch]

        batch_data = ByteSafe.batchify(texts, labels)

        return batch_data

    @classmethod
    def loader(
            cls,
            batch_size: int = 32,
            split: str = "train",
            shuffle: bool = True,
    ) -> DataLoader:
        loaded_dataset = TrainDataset(
            file_path=TRAIN_DATASET,
            delimiter="\t",
            split=split,
        )
        return DataLoader(
            loaded_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=cls.collate_fn,
        )
