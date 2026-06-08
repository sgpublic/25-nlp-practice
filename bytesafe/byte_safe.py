from __future__ import annotations

import json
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
    return cast(
        PreTrainedTokenizerBase,
        AutoTokenizer.from_pretrained(
            str(model_name_or_path),
            use_safetensors=True,
        ),
    )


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
        use_safetensors=True,
        dtype=torch.float32,
    )


class ByteSafeClassifier:
    """Single-model inference wrapper for trained ByteSafe classifiers."""

    DEFAULT_THRESHOLD = 0.5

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
        threshold_data = self._load_thresholds(self.model_path)
        self.default_threshold = threshold_data["default"]
        self.global_f1_threshold = threshold_data["global_f1"]
        self.positive_f1_threshold = threshold_data["positive_f1"]
        self.threshold = self.positive_f1_threshold

    @staticmethod
    def _load_thresholds(model_path: Path) -> dict[str, float]:
        threshold_file = model_path / "threshold.json"
        if not threshold_file.exists():
            return {
                "default": ByteSafeClassifier.DEFAULT_THRESHOLD,
                "global_f1": ByteSafeClassifier.DEFAULT_THRESHOLD,
                "positive_f1": ByteSafeClassifier.DEFAULT_THRESHOLD,
            }
        try:
            content = threshold_file.read_text(encoding="utf-8")
            data = json.loads(content)
            return {
                "default": data.get("default", ByteSafeClassifier.DEFAULT_THRESHOLD),
                "global_f1": data.get("global_f1", ByteSafeClassifier.DEFAULT_THRESHOLD),
                "positive_f1": data.get("positive_f1", ByteSafeClassifier.DEFAULT_THRESHOLD),
            }
        except (ValueError, OSError, json.JSONDecodeError):
            return {
                "default": ByteSafeClassifier.DEFAULT_THRESHOLD,
                "global_f1": ByteSafeClassifier.DEFAULT_THRESHOLD,
                "positive_f1": ByteSafeClassifier.DEFAULT_THRESHOLD,
            }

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
            threshold: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        if threshold is None:
            threshold = self.threshold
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
            threshold: float | None = None,
    ) -> list[dict[str, float | int | str]]:
        return self.process(texts, batch_size=batch_size, threshold=threshold)

    def invoke(self, text: str, *, threshold: float | None = None) -> dict[str, float | int | str]:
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
