"""Dataset validation and exploratory summaries for HAM10000.

This module only inspects local files and metadata. It does not train a model
or provide medical advice.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REQUIRED_COLUMNS = {
    "lesion_id", "image_id", "dx", "dx_type",
    "age", "sex", "localization",
}
VALID_LABELS = {"akiec", "bcc", "bkl", "df", "nv", "mel", "vasc"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def validate_metadata(frame: pd.DataFrame) -> list[str]:
    """Return validation issues; an empty list means required checks passed."""
    issues: list[str] = []
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        issues.append(f"Missing required columns: {sorted(missing)}")
        return issues
    if frame["image_id"].isna().any():
        issues.append("image_id contains missing values")
    if frame["image_id"].duplicated().any():
        issues.append("image_id contains duplicate values")
    unknown = set(frame["dx"].dropna().unique()) - VALID_LABELS
    if unknown:
        issues.append(f"Unexpected diagnosis labels: {sorted(unknown)}")
    if frame["dx"].isna().any():
        issues.append("dx contains missing labels")
    return issues


def build_image_index(image_dirs: list[Path]) -> dict[str, Path]:
    """Index images by stem; fail on ambiguous duplicate image IDs."""
    index: dict[str, Path] = {}
    for directory in image_dirs:
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {directory}")
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                if path.stem in index:
                    raise ValueError(f"Duplicate image file stem: {path.stem}")
                index[path.stem] = path
    return index


def run_eda(metadata_csv: Path, image_dirs: list[Path], output_dir: Path) -> dict:
    """Validate metadata/images and write reproducible EDA tables and plots."""
    frame = pd.read_csv(metadata_csv)
    issues = validate_metadata(frame)
    if issues:
        raise ValueError("\n".join(issues))

    image_index = build_image_index(image_dirs)
    metadata_ids = set(frame["image_id"].astype(str))
    image_ids = set(image_index)
    missing_images = sorted(metadata_ids - image_ids)
    unreferenced_images = sorted(image_ids - metadata_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    class_counts = frame["dx"].value_counts().sort_values(ascending=False)
    class_counts.rename_axis("diagnosis").to_csv(output_dir / "class_distribution.csv")
    frame.groupby("dx")["age"].agg(["count", "mean", "median"]).to_csv(
        output_dir / "age_by_diagnosis.csv"
    )
    frame.groupby(["dx", "sex"], dropna=False).size().rename("count").to_csv(
        output_dir / "diagnosis_by_sex.csv"
    )
    frame.groupby(["dx", "localization"], dropna=False).size().rename("count").to_csv(
        output_dir / "diagnosis_by_localization.csv"
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    class_counts.plot(kind="bar", ax=ax)
    ax.set_title("HAM10000 image count by diagnosis")
    ax.set_xlabel("Diagnosis label")
    ax.set_ylabel("Number of images")
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=160)
    plt.close(fig)

    age = pd.to_numeric(frame["age"], errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(age, bins=20)
    ax.set_title("Age distribution (available metadata only)")
    ax.set_xlabel("Age")
    ax.set_ylabel("Number of records")
    fig.tight_layout()
    fig.savefig(output_dir / "age_distribution.png", dpi=160)
    plt.close(fig)

    summary = {
        "metadata_rows": int(len(frame)),
        "unique_lesions": int(frame["lesion_id"].nunique()),
        "unique_image_ids": int(frame["image_id"].nunique()),
        "image_files_found": int(len(image_index)),
        "metadata_images_without_file": len(missing_images),
        "files_without_metadata": len(unreferenced_images),
        "missing_age": int(frame["age"].isna().sum()),
        "missing_sex": int(frame["sex"].isna().sum()),
        "missing_localization": int(frame["localization"].isna().sum()),
        "diagnosis_counts": {str(k): int(v) for k, v in class_counts.items()},
    }
    pd.Series({k: v for k, v in summary.items() if k != "diagnosis_counts"}).to_json(
        output_dir / "dataset_summary.json", indent=2
    )
    pd.DataFrame(
        [{"diagnosis": k, "count": v} for k, v in summary["diagnosis_counts"].items()]
    ).to_csv(output_dir / "class_distribution.csv", index=False)
    pd.Series(missing_images, name="image_id").to_csv(
        output_dir / "missing_image_ids.csv", index=False
    )
    pd.Series(unreferenced_images, name="image_id").to_csv(
        output_dir / "unreferenced_image_ids.csv", index=False
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate HAM10000 and generate EDA outputs")
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/HAM10000_metadata.csv"))
    parser.add_argument(
        "--image-dir", type=Path, action="append",
        help="Image directory; repeat for multiple extracted image folders.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/eda"))
    args = parser.parse_args()
    image_dirs = args.image_dir or [
        Path("data/raw/HAM10000_images_part_1"),
        Path("data/raw/HAM10000_images_part_2"),
    ]
    summary = run_eda(args.metadata, image_dirs, args.output_dir)
    print(pd.Series(summary).to_string())
    if summary["metadata_images_without_file"]:
        print("\nWARNING: Some metadata rows do not have a matching image file.")
    if summary["files_without_metadata"]:
        print("\nWARNING: Some image files are not referenced by metadata.")


if __name__ == "__main__":
    main()
