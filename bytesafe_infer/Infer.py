import argparse
import csv
import os
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader

from bytesafe import TEST_DATASET
from bytesafe.ByteSafe import ByteSafe
from bytesafe_infer.TestDataset import TestDataset


def env_default(name: str, default, cast):
    val = os.getenv(name)
    return cast(val) if val is not None else default


def env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.lower() in {"1", "true", "yes", "y", "on"}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch_size",
        type=int,
        default=env_default("BATCH_SIZE", 200, int),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=os.getenv("DEVICE"),
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.getenv("MODEL_PATH", "model_save/bytesave.pt"),
    )
    parser.add_argument(
        "--text",
        type=str,
        default=os.getenv("TEXT"),
        help="single text to classify",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=os.getenv("INPUT_FILE", str(TEST_DATASET)),
        help="CSV/TSV file with a comment column",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=os.getenv("OUTPUT_FILE", "outputs/sample.csv"),
    )
    parser.add_argument(
        "--quantize_encoder_int8",
        action="store_true",
        default=env_bool("QUANTIZE_ENCODER_INT8", False),
        help="use int8 dynamic quantization for CPU inference",
    )

    return parser.parse_args()


def load_model(args, device: torch.device) -> ByteSafe:
    model = ByteSafe.load(args.model_path, device=device)
    if args.quantize_encoder_int8:
        model.quantize_encoder_int8()
    model.eval()
    return model


def _collate_fn(batch: list[Tuple[str, str]]):
    ids = [x[0] for x in batch]
    texts = [x[1] for x in batch]

    batch_data = ByteSafe.batchify(texts)

    return ids, batch_data


def save_sample(output_file: str, rows: list[dict[str, int | str]]) -> None:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    # ===== device =====
    if args.device is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = args.device

    device = torch.device(device_str)

    print(
        f"device={device}, batch_size={args.batch_size}, "
        f"model_path={args.model_path}, input_file={args.input_file}, "
        f"output_file={args.output_file}, quantize_encoder_int8={args.quantize_encoder_int8}"
    )

    # ===== model =====
    model = load_model(args, device)

    # ===== inference =====
    if args.text is not None:
        batch = ByteSafe.batchify([args.text])
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.no_grad():
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            label = outputs["logits"].argmax(dim=1).item()

        print(f"label={label}")
        return

    dataset = TestDataset(
        file_path=args.input_file,
        delimiter=",",
    )
    loader = DataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=_collate_fn,
    )

    sample_rows = []

    for step, (ids, batch) in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.no_grad():
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            labels = outputs["logits"].argmax(dim=1).cpu().tolist()

        for row_id, label in zip(ids, labels):
            sample_rows.append({
                "id": row_id,
                "label": label,
            })

        print(f"predicted {min((step + 1) * args.batch_size, len(dataset))}/{len(dataset)}")

    save_sample(args.output_file, sample_rows)
    print(f"saved sample-format predictions to {args.output_file}")


if __name__ == "__main__":
    main()
