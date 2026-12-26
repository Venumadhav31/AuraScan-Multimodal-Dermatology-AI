"""Training entry point placeholder.

Implement leakage-aware splitting, training-only preprocessing, checkpointing,
and experiment logging before running full training.
"""
import argparse
from pathlib import Path

import yaml


def load_config(path: str) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def main() -> None:
    parser = argparse.ArgumentParser(description="AuraScan research training")
    parser.add_argument("--config", default="configs/config.example.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    print("Configuration loaded. Training pipeline is not yet implemented.")
    print(f"Project: {config.get('project', {}).get('name', 'AuraScan')}")
    print("Before training, implement patient/lesion-aware data splits and preprocessing.")


if __name__ == "__main__":
    main()
