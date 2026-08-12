# TCGA-LUAD mutation prediction

Predict TP53, PIK3CA, and NTRK3 status from whole-slide images using
Prov-GigaPath, classical models, and MIL models.

## Files

- `data/mutations/`: cBioPortal mutation labels
- `data/slides/`: GDC slide metadata and downloaded slides
- `data/cohorts/`: the 343- and 471-patient datasets
- `data/processed/`: tile bags and embeddings
- `results/`: one directory per training run

## Setup

```bash
python -m pip install -r requirements.txt

git clone https://github.com/prov-gigapath/prov-gigapath.git ../prov-gigapath
git -C ../prov-gigapath checkout --detach 3505f87e197d167522be491bb3f18fb5a08ca584
git -C ../prov-gigapath apply \
  "$PWD/third_party_patches/prov-gigapath-lambda-local-edits.patch"
python -m pip install --no-deps -e ../prov-gigapath

export HF_TOKEN="<your Hugging Face token>"
```

## Pipeline

The checked-in data is ready to validate. To refresh it from the APIs first:

```bash
python scripts/download_mutations.py
python scripts/download_slides.py --manifest-only
python scripts/build_data.py
```

Validate the data:

```bash
python scripts/validate_data.py
```

Download the 343-patient slide set:

```bash
python scripts/download_slides.py \
  --use-existing \
  --cohort data/cohorts/cohort_343.csv
```

Create tile bags and embeddings on a GPU:

```bash
python scripts/extract_embeddings.py --preflight
python scripts/extract_embeddings.py --device cuda --resume
```

Train and analyze:

```bash
RUN_ID="cohort_343_$(date +%Y%m%d)"
RUN_DIR="results/$RUN_ID"
EMBEDDINGS="data/processed/cohort_343"

python scripts/create_run.py "$RUN_ID"
python scripts/train_classical.py --run-dir "$RUN_DIR" \
  --method LongNet --embeddings "$EMBEDDINGS/LongNet_embeddings.csv"
python scripts/train_classical.py --run-dir "$RUN_DIR" \
  --method MeanPool --embeddings "$EMBEDDINGS/MeanPool_embeddings.csv"
python scripts/train_mil.py --run-dir "$RUN_DIR" \
  --extraction-dir "$EMBEDDINGS" --device cuda
python scripts/validate_run.py "$RUN_DIR" --allow-draft
python scripts/analyze_results.py --run-dir "$RUN_DIR"
python scripts/validate_run.py "$RUN_DIR"
```

Use `data/cohorts/cohort_471.csv` and `data/processed/cohort_471` for the
471-patient run. Scientific runs require a committed, clean working tree.
