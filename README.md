# AuraScan — Multimodal Dermatology AI Research

AuraScan is an educational research project exploring multimodal skin-lesion image classification using dermoscopic images and structured metadata. The planned pipeline combines an EfficientNet image encoder with a metadata MLP, evaluates class-imbalance strategies, and provides explainability and model-export experiments.

> **Important medical disclaimer:** AuraScan is not a medical device and is not intended to diagnose, screen, treat, or prevent any condition. It must not be used to make clinical decisions. Model outputs and Grad-CAM visualizations are research artifacts, not clinical evidence. Do not upload identifiable patient information.

## Project status

This repository contains the initial, reproducible project scaffold. No trained model, validated performance results, or clinical validation is claimed. Those will be added only after experiments have been run and documented.

## Planned capabilities

- HAM10000 data ingestion and exploratory analysis
- Patient/lesion-aware train, validation, and test splitting where identifiers permit
- Image preprocessing and augmentation
- EfficientNet image encoder + structured-metadata branch
- Imbalance-aware training experiments
- Macro-F1, balanced accuracy, per-class metrics, confusion matrix, and calibration evaluation
- Grad-CAM visual explanations with limitations clearly stated
- ONNX export and ONNX Runtime benchmarking
- Streamlit research demo using non-identifiable sample data
- Optional draft-only clinical-documentation experiment with strict no-invention rules

## Dataset

The intended research dataset is HAM10000. Obtain it from its official hosting/source and review its licence, terms, and accompanying publication before use. This repository does not redistribute the dataset. Place downloaded files under `data/raw/`; this directory is ignored by Git.

Expected layout (adapt the paths to the downloaded archive):

```text
data/
  raw/
    images/
    HAM10000_metadata.csv
  processed/
  splits/
```

## Quick start

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Copy and edit the configuration if needed:

```bash
cp configs/config.example.yaml configs/config.yaml
```

Run the starter checks:

```bash
python -m pytest
```

The data and training modules are deliberately conservative scaffolding. Review the dataset schema and complete the TODOs before starting experiments.

## Repository structure

```text
app/                 Streamlit research interface
configs/             Example experiment configuration
src/aurascan/        Data, model, training and evaluation modules
tests/               Basic unit tests
data/                Local datasets (not committed)
artifacts/            Local checkpoints and reports (not committed)
```

## Responsible research checklist

- Split by patient/lesion identity where available; never let near-duplicate images leak across splits.
- Fit preprocessing and class weights using training data only.
- Report per-class metrics and uncertainty; do not rely on accuracy alone.
- Keep a record of dataset version, random seed, configuration, and software versions.
- Do not interpret attention maps as proof of clinical reasoning.
- Do not store real patient data in the demo or repository.
- Clearly distinguish model predictions from any generated text. Documentation generation must be draft-only and must not invent symptoms, history, examination findings, or recommendations.

## Roadmap

1. Verify dataset provenance, labels, and metadata.
2. Add exploratory data analysis and leakage-aware splits.
3. Establish an image-only baseline.
4. Add metadata fusion and compare against the baseline.
5. Evaluate calibration, subgroup performance, and failure cases.
6. Add Grad-CAM, ONNX export, and latency benchmarks.
7. Build a safe Streamlit research demo and automated tests.

## License

No licence has been selected yet. Until a licence is added, all rights are reserved by the repository owner. Check the dataset's separate licence and terms before use.
