"""Leakage-aware HAM10000 multimodal training entry point.

Run from the repository root:
    python -m aurascan.train --config configs/config.example.yaml

This trains an educational research model. Outputs are not clinical diagnoses.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
import yaml

from .config import HAM10000_CLASSES, METADATA_FEATURE_DIM, NUM_CLASSES
from .data import HAM10000Dataset, load_metadata, split_by_lesion
from .metrics import classification_metrics
from .model import AuraScanModel


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def calculate_training_class_weights(
    labels: pd.Series, num_classes: int = NUM_CLASSES
) -> torch.Tensor:
    """Inverse-frequency weights calculated exclusively from training labels.

    Classes absent from the training partition receive zero weight and are
    reported in the split summary; they cannot be learned from this partition.
    """
    counts = np.bincount(labels.astype(int).to_numpy(), minlength=num_classes)
    weights = np.zeros(num_classes, dtype=np.float32)
    present = counts > 0
    if not present.any():
        raise ValueError("The training partition contains no labelled examples.")
    weights[present] = len(labels) / (present.sum() * counts[present])
    weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


def _move_batch(batch: dict[str, Any], device: torch.device):
    images = batch["image"].to(device, non_blocking=True)
    metadata = batch["metadata"].to(device, non_blocking=True).float()
    labels = batch["label"].to(device, non_blocking=True).long()
    return images, metadata, labels


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    grad_clip: float = 1.0,
) -> tuple[float, float]:
    model.train()
    loss_total = 0.0
    samples = 0
    predictions: list[int] = []
    targets: list[int] = []

    for step, batch in enumerate(loader, start=1):
        images, metadata, labels = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        batch_size = labels.size(0)
        loss_total += loss.item() * batch_size
        samples += batch_size
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
        targets.extend(labels.detach().cpu().tolist())

        if step % 20 == 0:
            print(f"  epoch {epoch}: batch {step}/{len(loader)} loss={loss.item():.4f}")

    if samples == 0:
        raise ValueError("Training loader is empty.")
    return loss_total / samples, float(balanced_accuracy_score(targets, predictions))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, Any], list[int], list[int]]:
    model.eval()
    loss_total = 0.0
    samples = 0
    predictions: list[int] = []
    targets: list[int] = []

    for batch in loader:
        images, metadata, labels = _move_batch(batch, device)
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        batch_size = labels.size(0)
        loss_total += loss.item() * batch_size
        samples += batch_size
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        targets.extend(labels.cpu().tolist())

    if samples == 0:
        raise ValueError("Evaluation loader is empty.")
    metrics = classification_metrics(targets, predictions, list(HAM10000_CLASSES))
    return loss_total / samples, metrics, predictions, targets


def _print_split_support(name: str, frame: pd.DataFrame) -> None:
    counts = frame["dx"].value_counts().reindex(HAM10000_CLASSES, fill_value=0)
    print(f"{name} split: {len(frame)} images")
    print("  class counts:", counts.to_dict())
    absent = counts[counts == 0].index.tolist()
    if absent:
        print(f"  WARNING: classes absent from {name} split: {absent}")


def build_loaders(config: dict[str, Any]):
    data_cfg = config["data"]
    train_cfg = config["training"]
    metadata = load_metadata(data_cfg["metadata_csv"])
    train_frame, val_frame, test_frame = split_by_lesion(
        metadata,
        val_split=float(train_cfg.get("validation_fraction", 0.15)),
        test_split=float(train_cfg.get("test_fraction", 0.10)),
        seed=int(config.get("project", {}).get("seed", 42)),
    )

    for name, frame in (("Train", train_frame), ("Validation", val_frame), ("Test", test_frame)):
        _print_split_support(name, frame)

    image_dirs = data_cfg["image_dirs"]
    image_size = int(data_cfg.get("image_size", 224))
    train_ds = HAM10000Dataset(train_frame, image_dirs, image_size=(image_size, image_size))
    val_ds = HAM10000Dataset(val_frame, image_dirs, image_size=(image_size, image_size))
    test_ds = HAM10000Dataset(test_frame, image_dirs, image_size=(image_size, image_size))

    workers = int(data_cfg.get("num_workers", 0))
    batch_size = int(train_cfg.get("batch_size", 32))
    loader_options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": workers > 0,
    }
    generator = torch.Generator().manual_seed(int(config.get("project", {}).get("seed", 42)))
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_options)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_options)

    # Labels and weights are derived from the training partition only.
    train_labels = train_frame["dx"].map(HAM10000_CLASSES)
    if train_labels.isna().any():
        raise ValueError("Training partition contains labels outside HAM10000_CLASSES.")
    class_weights = calculate_training_class_weights(train_labels)
    return train_loader, val_loader, test_loader, class_weights, train_frame


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)
    device = select_device(config.get("project", {}).get("device", "auto"))
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, class_weights, train_frame = build_loaders(config)
    train_cfg = config["training"]
    backbone = train_cfg.get("backbone", "efficientnet_b3")
    num_classes = int(train_cfg.get("num_classes", NUM_CLASSES))
    if num_classes != NUM_CLASSES:
        raise ValueError(f"This dataset configuration requires {NUM_CLASSES} classes.")

    model = AuraScanModel(
        backbone=backbone,
        pretrained=bool(train_cfg.get("pretrained", True)),
        meta_input_dim=METADATA_FEATURE_DIM,
        num_classes=NUM_CLASSES,
    ).to(device)
    print("Model parameters:", model.count_parameters())

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    epochs = int(train_cfg.get("epochs", 20))
    warmup_epochs = min(int(train_cfg.get("warmup_epochs", 5)), max(epochs - 1, 0))
    step_size = int(train_cfg.get("scheduler_step", 10))
    gamma = float(train_cfg.get("scheduler_gamma", 0.1))
    scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)
    patience = int(train_cfg.get("early_stopping_patience", 7))
    min_delta = float(train_cfg.get("min_delta", 0.0))

    model.freeze_backbone()
    best_val_balanced_accuracy = -1.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, Any]] = []

    output_dir = Path(train_cfg.get("output_dir", "artifacts"))
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pth"

    for epoch in range(1, epochs + 1):
        if epoch == warmup_epochs + 1:
            model.unfreeze_backbone()
            # Keep the fine-tuning learning rate lower after unfreezing.
            fine_tune_lr = float(train_cfg.get("learning_rate", 1e-4)) * float(
                train_cfg.get("unfreeze_lr_factor", 0.1)
            )
            for group in optimizer.param_groups:
                group["lr"] = fine_tune_lr
            scheduler.base_lrs = [fine_tune_lr for _ in optimizer.param_groups]
            print(f"Backbone unfrozen; fine-tuning LR={fine_tune_lr:.2e}")

        start = time.time()
        train_loss, train_bal_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        val_loss, val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        val_bal_acc = float(val_metrics["balanced_accuracy"])
        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = time.time() - start

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_balanced_accuracy": train_bal_acc,
            "val_loss": val_loss,
            "val_balanced_accuracy": val_bal_acc,
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "learning_rate": current_lr,
            "seconds": elapsed,
        }
        history.append(record)
        print(
            f"Epoch {epoch:03d}/{epochs} | {elapsed:.1f}s | "
            f"train loss {train_loss:.4f} bal_acc {train_bal_acc:.4f} | "
            f"val loss {val_loss:.4f} bal_acc {val_bal_acc:.4f} "
            f"macro_f1 {val_metrics['macro_f1']:.4f}"
        )

        if val_bal_acc > best_val_balanced_accuracy + min_delta:
            best_val_balanced_accuracy = val_bal_acc
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_balanced_accuracy": val_bal_acc,
                    "val_acc": val_bal_acc,  # compatibility with existing export scripts
                    "val_loss": val_loss,
                    "backbone": backbone,
                    "num_classes": NUM_CLASSES,
                    "num_metadata_features": METADATA_FEATURE_DIM,
                    "class_names": list(HAM10000_CLASSES),
                    "seed": seed,
                },
                checkpoint_path,
            )
            print(f"  saved best checkpoint: {checkpoint_path}")
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping: no validation improvement for {patience} epochs.")
                break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training ended without producing a best-model checkpoint.")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_metrics, _, _ = evaluate(model, test_loader, criterion, device)

    results = {
        "best_epoch": best_epoch,
        "best_validation_balanced_accuracy": best_val_balanced_accuracy,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "training_class_weights": class_weights.tolist(),
        "training_class_counts": train_frame["dx"].value_counts().to_dict(),
        "history": history,
        "checkpoint": str(checkpoint_path),
        "note": "Research evaluation only; not a clinical diagnostic result.",
    }
    with (output_dir / "training_history.json").open("w", encoding="utf-8") as stream:
        json.dump(history, stream, indent=2)
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
    print(f"Test balanced accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    return results


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("The YAML configuration must contain a mapping.")
    for required in ("data", "training"):
        if required not in config:
            raise ValueError(f"Configuration is missing the {required!r} section.")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AuraScan multimodal research model")
    parser.add_argument("--config", default="configs/config.example.yaml")
    args = parser.parse_args()
    run_training(load_config(args.config))


if __name__ == "__main__":
    main()
