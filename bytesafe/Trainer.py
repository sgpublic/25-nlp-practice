import argparse
import math
import os

import torch

from bytesafe.ByteSafe import ByteSave
from bytesafe.Dataset import CSVDataset


def env_default(name: str, default, cast):
    val = os.getenv(name)
    return cast(val) if val is not None else default


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch_size",
        type=int,
        default=env_default("BATCH_SIZE", 25, int),
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=env_default("LEARNING_RATE", 1e-4, float),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=env_default("EPOCHS", 3, int),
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

    return parser.parse_args()


def main():
    args = parse_args()

    # ===== device =====
    if args.device is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = args.device

    device = torch.device(device_str)

    print(
        f"device={device}, batch_size={args.batch_size}, lr={args.lr}, "
        f"epochs={args.epochs}, model_path={args.model_path}"
    )

    # ===== data =====
    loader = CSVDataset.loader(batch_size=args.batch_size)

    # ===== model =====
    model = ByteSave().to(device)
    model.freeze_encoder()
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.lr)

    # ===== training =====
    model.train()
    best_loss = math.inf
    saved = False

    for epoch in range(args.epochs):
        print(f"epoch {epoch + 1}/{args.epochs}")

        epoch_loss = 0.0
        epoch_steps = 0
        epoch_correct = 0
        epoch_samples = 0

        for step, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )

            loss = outputs["loss"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_steps += 1

            predictions = outputs["logits"].argmax(dim=1)
            batch_correct = (predictions == batch["labels"]).sum().item()
            batch_samples = batch["labels"].size(0)
            batch_acc = batch_correct / batch_samples

            epoch_correct += batch_correct
            epoch_samples += batch_samples
            running_acc = epoch_correct / epoch_samples

            if step % 10 == 0:
                print(
                    f"step={step}, loss={loss.item():.4f}, "
                    f"batch_acc={batch_acc:.4f}, running_acc={running_acc:.4f}"
                )

        if epoch_steps == 0:
            print("skip save: no training batches")
            continue

        avg_loss = epoch_loss / epoch_steps
        epoch_acc = epoch_correct / epoch_samples
        print(f"epoch_loss={avg_loss:.4f}, epoch_acc={epoch_acc:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            model.save(args.model_path)
            saved = True
            print(f"saved model to {args.model_path}")

    if not saved:
        model.save(args.model_path)
        print(f"saved final model to {args.model_path}")


if __name__ == "__main__":
    main()
