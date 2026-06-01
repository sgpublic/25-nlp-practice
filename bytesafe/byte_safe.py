from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


MODEL_NAME = "google/byt5-small"
NUM_LABELS = 2
ID2LABEL = {0: "LABEL_0", 1: "LABEL_1"}
LABEL2ID = {label: idx for idx, label in ID2LABEL.items()}
DEFAULT_MODEL_DIR = "model_save/bytesafe-hf"


def load_tokenizer(model_name_or_path: str | Path = MODEL_NAME) -> PreTrainedTokenizerBase:
    return cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(str(model_name_or_path)))


def load_sequence_classifier(
        model_name_or_path: str | Path = MODEL_NAME,
        *,
        num_labels: int = NUM_LABELS,
) -> Any:
    return AutoModelForSequenceClassification.from_pretrained(
        str(model_name_or_path),
        num_labels=num_labels,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )


class ByteSafeClassifier:
    """Single-model inference wrapper for trained ByteSafe classifiers."""

    def __init__(
            self,
            model_path: str | Path = DEFAULT_MODEL_DIR,
            *,
            max_length: int = 512,
            device: str = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.max_length = max_length
        self.device = self._resolve_device(device)
        self.tokenizer = load_tokenizer(self.model_path)
        self.model = load_sequence_classifier(self.model_path)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def process(
            self,
            texts: str | list[str],
            *,
            batch_size: int = 32,
            threshold: float = 0.5,
    ) -> list[dict[str, float | int | str]]:
        batch = [texts] if isinstance(texts, str) else texts
        probabilities = self.positive_probabilities(batch, batch_size=batch_size)
        return [
            {
                "text": text,
                "label": 1 if probability >= threshold else 0,
                "positive_probability": probability,
            }
            for text, probability in zip(batch, probabilities, strict=True)
        ]

    def predict(
            self,
            texts: str | list[str],
            *,
            batch_size: int = 32,
            threshold: float = 0.5,
    ) -> list[dict[str, float | int | str]]:
        return self.process(texts, batch_size=batch_size, threshold=threshold)

    def invoke(self, text: str, *, threshold: float = 0.5) -> dict[str, float | int | str]:
        return self.process(text, threshold=threshold)[0]

    @torch.no_grad()
    def positive_probabilities(self, texts: list[str], *, batch_size: int = 32) -> list[float]:
        probabilities: list[float] = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            model_inputs = {key: value.to(self.device) for key, value in encoded.items()}
            logits = self.model(**model_inputs).logits
            batch_probabilities = F.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()
            probabilities.extend(float(probability) for probability in batch_probabilities)
        return probabilities
