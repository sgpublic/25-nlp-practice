import csv

from torch.utils.data import Dataset


class TestDataset(Dataset[tuple[str, str]]):
    def __init__(self, file_path: str, delimiter: str = ","):
        self.samples = []

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                row_id = row["id"]
                text = row["comment"]
                self.samples.append((row_id, text))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[str, str]:
        return self.samples[index]
