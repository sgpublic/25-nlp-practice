import csv
from typing import Tuple

from torch.utils.data import Dataset, DataLoader

from bytesafe import TRAIN_DATASET
from bytesafe.ByteSafe import ByteSafe


class TrainDataset(Dataset):
    def __init__(
            self,
            file_path: str,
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

        self.samples = self.samples[:8000] if split == "train" else self.samples[8000:]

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
