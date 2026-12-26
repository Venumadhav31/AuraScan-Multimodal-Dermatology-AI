# HAM10000 dataset setup and Stage 1 EDA

## 1. Obtain the data

Use the original HAM10000 dataset hosted through Harvard Dataverse (DOI: [10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T)) or the ISIC archive's HAM10000/2018 challenge resources. Read the current source-page terms and any included licence file before downloading, using, or redistributing the data. Do not commit the image archive or metadata to this GitHub repository.

Research paper: Tschandl, P., Rosendahl, C. and Kittler, H. (2018), *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*, Scientific Data 5, 180161. https://doi.org/10.1038/sdata.2018.161

## 2. Extract locally

Create this layout (folder names can vary; pass the actual paths to the script):

```text
data/
  raw/
    HAM10000_metadata.csv
    HAM10000_images_part_1/
      ISIC_....jpg
    HAM10000_images_part_2/
      ISIC_....jpg
```

The expected metadata fields are `lesion_id`, `image_id`, `dx`, `dx_type`, `age`, `sex`, and `localization`. The seven label codes are `akiec`, `bcc`, `bkl`, `df`, `nv`, `mel`, and `vasc`.

## 3. Install and inspect

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e .
pip install -r requirements.txt

python -m aurascan.eda \
  --metadata data/raw/HAM10000_metadata.csv \
  --image-dir data/raw/HAM10000_images_part_1 \
  --image-dir data/raw/HAM10000_images_part_2 \
  --output-dir reports/eda
```

Outputs include class counts, age summaries, diagnosis-by-sex and diagnosis-by-localization tables, class/age plots, missing-image IDs, unreferenced-image IDs, and a JSON dataset summary.

## 4. Important checks before modeling

- Confirm that every metadata image ID maps to exactly one image.
- Investigate duplicated image IDs and lesion IDs rather than silently dropping them.
- Inspect missing age/sex/localization values; do not fill them using information from validation or test data.
- The dataset is imbalanced. Record the original class counts before considering weighted loss or sampling.
- Multiple images may belong to one lesion. Use `lesion_id` to keep images from the same lesion together when creating splits; do not randomly split individual image rows.
- Do not treat the seven labels as a substitute for a clinical diagnosis or infer that all labels have the same confirmation strength.

## 5. Medical and dataset limitations

HAM10000 is a curated dermatoscopic image dataset, not a representative sample of all skin lesions, cameras, populations, or care settings. It cannot establish real-world clinical performance. AuraScan is for education and research only, not patient triage or clinical decision-making.
