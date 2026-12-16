# Data processing and independent test evaluation

This document describes how the **Figure 5** cell-level benchmarks were prepared, and which artifacts are shipped under `scAutoFM/public_data/`.

## Evaluation protocol (do not change)

| Split | Role |
|-------|------|
| `train` | Supernet training and subnet retraining (parameter updates) |
| `valid` | Evolutionary search, validation metrics, checkpoint / architecture selection |
| `test` | **Independent final reporting only** — never used for search, tuning, or checkpoint selection |

`supernet_train.py` and `evolution.py` continue to load **train + valid** only.  
Final manuscript numbers come from:

```bash
python evaluation.py ... --dataset_dir=<data_dir> --eval_split=test --resume=<checkpoint>
```

If `test.dataset` is missing, evaluation raises `FileNotFoundError` and does **not** fall back to `valid`.

## Shipped public artifacts

```text
scAutoFM/public_data/
  aorta_with_test/
    split_manifest.json          # donor assignment + counts
    split_statistics.csv
    aorta_with_test_id_class_dict.pkl
    train.dataset/ valid.dataset/ test.dataset/   # tokenized HF datasets (ready for training/eval)
  human_dcm_hcm/
    split_manifest.json
    human_dcm_hcm_id_class_dict.pkl
    test.dataset/                                  # independent test tokens (18023 cells)
```

`evaluation.py` loads HuggingFace `*.dataset` directories (not `.h5ad`). Shipping the tokenized test splits is enough to reproduce independent test metrics.

Raw `.h5ad` matrices (including `test/test.h5ad`) remain on the author machine under `scAutoFM/out/...` because they are hundreds of MB–GB and exceeded the upload bandwidth available to Git LFS from the release host. Rebuild scripts below regenerate them when the private source AnnData is present.

## Aorta (`aorta_with_test`) — donor-level split

**Script:** `scAutoFM/scripts/build_donor_splits.py`  
**Source:** local `out/aorta/aorta.h5ad` (not shipped)  
**Donor column:** `patient`  
**Label column:** `celltype` → integer `label` via the shared id↔class dict  

Fixed donor assignment (no donor appears in more than one split):

| Split | Donors | Cells (approx.) |
|-------|--------|-----------------|
| train | `affected_1,2,5,6,7,8`, `control_3` | 6758 |
| valid | `affected_3`, `control_1` | 1379 |
| test | `affected_4`, `control_2` | 1488 |

Processing steps in the script:

1. Load the full AnnData and the legacy class mapping.
2. Slice cells by the fixed donor lists into `train/valid/test` AnnData objects and write `{split}/{split}.h5ad`.
3. Run Geneformer `TranscriptomeTokenizer` on each split.
4. Map string labels to contiguous integers; keep columns `input_ids`, `label`, `length`.
5. Save `train.dataset` / `valid.dataset` / `test.dataset` and write `split_manifest.json`.
6. Assert donor disjointness across splits and row-count consistency.

Rebuild (requires the private source h5ad under `out/aorta/`):

```bash
cd scAutoFM
python scripts/build_donor_splits.py --datasets aorta
# writes out/aorta_with_test/  (script refuses to overwrite an existing target)
```

For runs that match the manuscript paths, either point `--dataset_dir` at `./public_data/aorta_with_test` or copy/symlink that folder to `./out/aorta_with_test`.

## Human cardiomyopathy (`human_dcm_hcm`) — donor-level split

**Donor column:** `donor_id`  
**Label column:** `disease` (`NF` / `DCM` / `HCM`, 3 classes)  

| Split | #donors | Cells |
|-------|---------|------:|
| train | 14 | 104033 |
| valid | 5 | 23036 |
| test | 5 | 18023 |

**Test donors (held out):** `P1437`, `P1516`, `P1602`, `P1685`, `P1718`  

This split was prepared with the same protocol as `prepare_data.py` / `split_h5ad_by_id` using a fixed donor id dictionary (donor-disjoint). The public release includes **`test/test.h5ad`** and **`test.dataset`** so independent test evaluation is reproducible without uploading the multi‑GB train matrix.

To tokenize a local test h5ad yourself:

```bash
cd scAutoFM
python - <<'PY'
from pathlib import Path
from Geneformer.tokenizer import TranscriptomeTokenizer
# Place raw test cells at public_data/human_dcm_hcm/test/test.h5ad (already shipped),
# then tokenize into a temporary prefix and rename to test.dataset if regenerating.
print('See scripts/build_donor_splits.py::tokenize_split for the exact column contract.')
PY
```

## Figure 5 reproduction commands

Working directory: `scAutoFM/`.

**Aorta — final test evaluation of a selected subnet checkpoint:**

```bash
CUDA_VISIBLE_DEVICES=0 python evaluation.py \
  --cfg="./experiments/scAutoFM/subnet/aorta.yaml" \
  --mode=retrain \
  --task_type=cell \
  --custom-dataset \
  --dataset_dir="./public_data/aorta_with_test" \
  --eval_split=test \
  --nb_classes=12 \
  --resume="./saves/<your_subnet_run>/checkpoint.pth" \
  --eval --amp
```

**Human cardiomyopathy — independent test only:**

```bash
CUDA_VISIBLE_DEVICES=0 python evaluation.py \
  --cfg="./experiments/scAutoFM/subnet/human.yaml" \
  --mode=retrain \
  --task_type=cell \
  --custom-dataset \
  --dataset_dir="./public_data/human_dcm_hcm" \
  --eval_split=test \
  --nb_classes=3 \
  --resume="./saves/<your_subnet_run>/checkpoint.pth" \
  --eval --amp
```

Note: human `train.dataset` / `valid.dataset` are not in this public tree; training/search for D4 still requires your local `out/human_dcm_hcm/{train,valid}.dataset`. The shipped `test.dataset` is sufficient to re-run **final** evaluation on a published checkpoint.

## Optional: publish raw test `.h5ad` later

If you later upload `test/test.h5ad` (e.g. GitHub Release or LFS from a faster network), place them at:

- `scAutoFM/public_data/aorta_with_test/test/test.h5ad`
- `scAutoFM/public_data/human_dcm_hcm/test/test.h5ad`

They are **not** required for `evaluation.py --eval_split=test`.
