import csv
from typing import Tuple, Optional

from torch.utils.data import Dataset, DataLoader

from bytesafe import ByteSafe, TRAIN_DATASET, TEST_DATASET
from bytesafe.ByteSafe import ByteSave


class CSVDataset(Dataset):
    def __init__(self, file_path: str, delimiter: str = ","):
        self.samples = []

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                text = row["comment"]
                label = int(row["label"])
                self.samples.append((text, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

    @classmethod
    def collate_fn(cls, batch: list[Tuple[str, int]]):
        texts = [x[0] for x in batch]
        labels = [x[1] == 1 for x in batch]

        batch_data = ByteSave.batchify(texts, labels)

        return batch_data

    @classmethod
    def loader(cls, batch_size: int = 32) -> DataLoader:
        loaded_dataset = CSVDataset(
            file_path=TRAIN_DATASET,
            delimiter="\t",
        )
        return DataLoader(
            loaded_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=cls.collate_fn,
        )