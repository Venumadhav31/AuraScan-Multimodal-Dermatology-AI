"""Compare PyTorch, FP32 ONNX and INT8 ONNX on the same held-out lesions.

Run from the repository root:
    python -m aurascan.evaluate_onnx --config configs/config.example.yaml \
        --checkpoint models/aurascan_best.pth --fp32-onnx artifacts/aurascan.onnx \
        --int8-onnx artifacts/aurascan_int8.onnx

The config must match the one used for training (especially split fractions,
seed, image directories and image size). This is research evaluation only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import CLASS_NAMES, IMAGE_SIZE
from .data import HAM10000Dataset, load_metadata, split_by_lesion
from .metrics import classification_metrics
from .onnx_export import _load_checkpoint
from .train import load_config


def prediction_agreement(reference: list[int], candidate: list[int]) -> float:
    """Return the fraction of identical class predictions."""
    if len(reference) != len(candidate):
        raise ValueError("Prediction lists must have the same length")
    if not reference:
        raise ValueError("Prediction lists must not be empty")
    return float(np.mean(np.asarray(reference) == np.asarray(candidate)))


def _check_onnx_inputs(session: Any, model_path: str) -> tuple[str, str, str]:
    inputs = {item.name for item in session.get_inputs()}
    if not {"image", "metadata"}.issubset(inputs):
        raise ValueError(
            f"{model_path} must expose image and metadata inputs; found {sorted(inputs)}"
        )
    outputs = session.get_outputs()
    if not outputs:
        raise ValueError(f"{model_path} has no output")
    return "image", "metadata", outputs[0].name


@torch.inference_mode()
def _collect_predictions(
    model: torch.nn.Module,
    fp32_session: Any,
    int8_session: Any,
    loader: DataLoader,
) -> tuple[list[int], list[int], list[int], list[int]]:
    model.eval()
    image_name, metadata_name, fp32_output = _check_onnx_inputs(
        fp32_session, "FP32 ONNX"
    )
    int8_image_name, int8_metadata_name, int8_output = _check_onnx_inputs(
        int8_session, "INT8 ONNX"
    )

    targets: list[int] = []
    pytorch_predictions: list[int] = []
    fp32_predictions: list[int] = []
    int8_predictions: list[int] = []

    for batch in loader:
        images = batch["image"].to(dtype=torch.float32, device="cpu")
        metadata = batch["metadata"].to(dtype=torch.float32, device="cpu")
        labels = batch["label"].to(dtype=torch.long, device="cpu")

        torch_logits = model(images, metadata).cpu().numpy()
        image_array = images.contiguous().numpy()
        metadata_array = metadata.contiguous().numpy()

        fp32_logits = fp32_session.run(
            [fp32_output], {image_name: image_array, metadata_name: metadata_array}
        )[0]
        int8_logits = int8_session.run(
            [int8_output],
            {int8_image_name: image_array, int8_metadata_name: metadata_array},
        )[0]

        expected_shape = (len(labels), len(CLASS_NAMES))
        for name, logits in (
            ("PyTorch", torch_logits),
            ("FP32 ONNX", fp32_logits),
            ("INT8 ONNX", int8_logits),
        ):
            if logits.shape != expected_shape:
                raise ValueError(
                    f"{name} returned shape {logits.shape}; expected {expected_shape}"
                )
            if not np.isfinite(logits).all():
                raise ValueError(f"{name} returned non-finite logits")

        targets.extend(labels.tolist())
        pytorch_predictions.extend(torch_logits.argmax(axis=1).tolist())
        fp32_predictions.extend(fp32_logits.argmax(axis=1).tolist())
        int8_predictions.extend(int8_logits.argmax(axis=1).tolist())

    if not targets:
        raise ValueError("The held-out test dataset is empty")
    return targets, pytorch_predictions, fp32_predictions, int8_predictions


def evaluate_onnx_models(
    config_path: str | Path,
    checkpoint_path: str | Path,
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    output_path: str | Path = "artifacts/onnx_test_comparison.json",
) -> dict[str, Any]:
    """Evaluate three model formats against the reproducible lesion-held-out test set."""
    for path in (checkpoint_path, fp32_onnx_path, int8_onnx_path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Required model/config file not found: {path}")

    config = load_config(config_path)
    seed = int(config.get("project", {}).get("seed", 42))
    checkpoint, model = _load_checkpoint(checkpoint_path, torch.device("cpu"))
    checkpoint_seed = checkpoint.get("seed")
    if checkpoint_seed is not None and int(checkpoint_seed) != seed:
        raise ValueError(
            f"Config seed ({seed}) differs from checkpoint training seed "
            f"({checkpoint_seed}). Use the training config to reproduce the test split."
        )

    training = config["training"]
    validation_fraction = float(training.get("validation_fraction", 0.15))
    test_fraction = float(training.get("test_fraction", 0.10))
    metadata = load_metadata(config["data"]["metadata_csv"])
    train_frame, val_frame, test_frame = split_by_lesion(
        metadata,
        val_split=validation_fraction,
        test_split=test_fraction,
        seed=seed,
    )

    # Explicitly guard against lesion overlap in the evaluated partition.
    train_lesions = set(train_frame["lesion_id"].astype(str))
    val_lesions = set(val_frame["lesion_id"].astype(str))
    test_lesions = set(test_frame["lesion_id"].astype(str))
    if (
        train_lesions & test_lesions
        or val_lesions & test_lesions
        or train_lesions & val_lesions
    ):
        raise RuntimeError("Lesion leakage detected while rebuilding the data split")

    image_size = int(config["data"].get("image_size", IMAGE_SIZE[0]))
    test_dataset = HAM10000Dataset(
        test_frame,
        config["data"]["image_dirs"],
        image_size=(image_size, image_size),
    )
    workers = int(config["data"].get("num_workers", 0))
    batch_size = int(training.get("batch_size", 32))
    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=workers > 0,
    )

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "Install ONNX Runtime with: python -m pip install onnxruntime"
        ) from exc

    fp32_session = ort.InferenceSession(
        str(fp32_onnx_path), providers=["CPUExecutionProvider"]
    )
    int8_session = ort.InferenceSession(
        str(int8_onnx_path), providers=["CPUExecutionProvider"]
    )

    targets, torch_preds, fp32_preds, int8_preds = _collect_predictions(
        model, fp32_session, int8_session, loader
    )
    result = {
        "evaluation": "lesion-aware held-out test split",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "test_fraction": test_fraction,
        "test_images": len(targets),
        "test_lesions": len(test_lesions),
        "class_names": CLASS_NAMES,
        "metrics": {
            "pytorch": classification_metrics(targets, torch_preds, CLASS_NAMES),
            "onnx_fp32": classification_metrics(targets, fp32_preds, CLASS_NAMES),
            "onnx_int8": classification_metrics(targets, int8_preds, CLASS_NAMES),
        },
        "prediction_agreement_with_pytorch": {
            "onnx_fp32": prediction_agreement(torch_preds, fp32_preds),
            "onnx_int8": prediction_agreement(torch_preds, int8_preds),
        },
        "model_files": {
            "checkpoint": str(checkpoint_path),
            "onnx_fp32": str(fp32_onnx_path),
            "onnx_int8": str(int8_onnx_path),
        },
        "note": (
            "Research-only comparison on a lesion-held-out dataset. "
            "Not clinical validation or evidence of diagnostic performance."
        ),
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved comparison report: {destination}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare AuraScan PyTorch, FP32 ONNX and INT8 ONNX on held-out data"
    )
    parser.add_argument("--config", required=True, help="The exact training YAML config")
    parser.add_argument("--checkpoint", required=True, help="Trained PyTorch checkpoint")
    parser.add_argument("--fp32-onnx", required=True, help="FP32 ONNX model path")
    parser.add_argument("--int8-onnx", required=True, help="INT8 ONNX model path")
    parser.add_argument(
        "--output", default="artifacts/onnx_test_comparison.json",
        help="Path for the JSON comparison report",
    )
    args = parser.parse_args()
    evaluate_onnx_models(
        args.config, args.checkpoint, args.fp32_onnx, args.int8_onnx, args.output
    )


if __name__ == "__main__":
    main()
