from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from huggingface_hub import snapshot_download
from torch import nn
from torch.ao.quantization import quantize_dynamic
from transformers import T5EncoderModel

from bytesafe import ROOT


class ByteSafe(nn.Module):
    PRETRAINED_MODEL_NAME = "google/byt5-small"
    PAD_TOKEN_ID = 0
    NUM_LABELS = 2

    def __init__(
            self,
            model_path: Optional[str | Path] = None,
            device: Optional[torch.device | str] = None,
    ):
        super().__init__()

        self._encoder_frozen = False
        self.encoder = self._build_encoder()
        self.classifier = self._build_classifier()

        self.loss_fn = nn.CrossEntropyLoss()
        self._load_weights(model_path)

        if device is not None:
            self.to(device)

    def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
    ) -> dict[str, Optional[torch.Tensor]]:
        outputs = self._encode(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(hidden)

        return {
            "loss": self._loss(logits, labels),
            "logits": logits,
        }

    def train(self, mode: bool = True) -> "ByteSafe":
        super().train(mode)
        if self._encoder_frozen:
            self.encoder.eval()
        return self

    def freeze_encoder(self) -> None:
        self._encoder_frozen = True
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

    def save(self, model_path: str | Path) -> None:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "encoder": self.encoder.state_dict(),
                "classifier": self.classifier.state_dict(),
                "pretrained_model_name": self.PRETRAINED_MODEL_NAME,
                "num_labels": self.NUM_LABELS,
            },
            model_path,
        )

    def quantize_encoder_int8(self) -> None:
        if self._encoder_device().type != "cpu":
            raise ValueError("int8 dynamic quantization for the encoder requires CPU inference")

        self.encoder = quantize_dynamic(
            self.encoder,
            {nn.Linear},
            dtype=torch.qint8,
        )

    @classmethod
    def load(
            cls,
            model_path: str | Path,
            device: Optional[torch.device | str] = None,
    ) -> "ByteSafe":
        return cls(model_path=model_path, device=device)

    @classmethod
    def load_for_inference(
            cls,
            model_path: str | Path,
            quantize_encoder_int8: bool = True,
    ) -> "ByteSafe":
        model = cls(model_path=model_path, device="cpu")
        if quantize_encoder_int8:
            model.quantize_encoder_int8()
        model.eval()
        return model

    @classmethod
    def _build_encoder(cls) -> T5EncoderModel:
        snapshot_download(cls.PRETRAINED_MODEL_NAME)
        return T5EncoderModel.from_pretrained(cls.PRETRAINED_MODEL_NAME)

    def _build_classifier(self) -> nn.Linear:
        return nn.Linear(
            in_features=self.encoder.config.d_model,
            out_features=self.NUM_LABELS,
        )

    def _load_weights(self, model_path: Optional[str | Path]) -> None:
        if model_path is None:
            return

        model_path = ROOT / str(model_path)
        if not model_path.is_file():
            return

        checkpoint = torch.load(model_path, map_location="cpu")
        if "encoder" in checkpoint:
            self.encoder.load_state_dict(checkpoint["encoder"])
        self.classifier.load_state_dict(checkpoint["classifier"])

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        if not self._encoder_frozen:
            return self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        with torch.no_grad():
            return self.encoder(input_ids=input_ids, attention_mask=attention_mask)

    def _loss(
            self,
            logits: torch.Tensor,
            labels: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if labels is None:
            return None
        return self.loss_fn(logits, labels)

    def _encoder_device(self) -> torch.device:
        try:
            return next(self.encoder.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @classmethod
    def tensor_of_input(cls, text: str) -> torch.Tensor:
        return torch.tensor(cls._raw_tensor_of_input(text), dtype=torch.long)

    @classmethod
    def tensor_of_label(cls, label: bool) -> torch.Tensor:
        return torch.tensor(cls._raw_tensor_of_label(label), dtype=torch.long)

    @classmethod
    def tensor_of_labels(cls, labels: list[bool]) -> torch.Tensor:
        return torch.tensor(
            [cls._raw_tensor_of_label(label) for label in labels],
            dtype=torch.long,
        )

    @classmethod
    def _raw_tensor_of_input(cls, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @classmethod
    def _raw_tensor_of_label(cls, label: bool) -> int:
        return 1 if label else 0

    @classmethod
    def label_of(cls, logits: torch.Tensor) -> bool:
        assert logits.dim() == 1
        idx = logits.argmax().item()
        return idx == 1

    @classmethod
    def labels_of(cls, logits: torch.Tensor) -> list[bool]:
        assert logits.dim() == 2
        indices = logits.argmax(dim=1).tolist()
        return [idx == 1 for idx in indices]

    @classmethod
    def batchify(
            cls,
            texts: list[str],
            labels: Optional[list[bool]] = None,
    ) -> dict[str, torch.Tensor]:
        """
        把变长字符串批量转成:
        - input_ids: [batch, seq_len]
        - attention_mask: [batch, seq_len]
        - labels: [batch] (可选)
        """
        raw_inputs = [cls._raw_tensor_of_input(text) for text in texts]
        max_len = max(len(x) for x in raw_inputs) if raw_inputs else 0

        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []

        for ids in raw_inputs:
            pad_len = max_len - len(ids)
            input_ids.append(ids + [cls.PAD_TOKEN_ID] * pad_len)
            attention_mask.append([1] * len(ids) + [0] * pad_len)

        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

        if labels is not None:
            batch["labels"] = cls.tensor_of_labels(labels)

        return batch
