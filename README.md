# scAutoFM

Parameter-efficient **prompt supernet** fine-tuning and evolutionary architecture search on top of [Geneformer](https://huggingface.co/ctheodoris/Geneformer) for single-cell **cell-type / disease** classification and **gene property** prediction.

**Repository:** https://github.com/LaSiRy/scAutoFM

This repository ships **code + experiment YAML configs + Geneformer tokenizer sources**.  
Raw scRNA-seq data and model checkpoints are **not** included; selected tokenized datasets and evaluation artifacts for Figure 5 are provided under `scAutoFM/public_data/` (see Section 2 and [`docs/data_processing.md`](docs/data_processing.md)). Other figures, logs, and baseline trees remain local (see `.gitignore`). You must still prepare pretrained Geneformer weights locally before training.

## Quick start (after `git clone`)

```bash
git clone https://github.com/LaSiRy/scAutoFM.git
cd scAutoFM

# 1) Python env (pick one)
## Option A — fresh venv
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
## Option B — existing conda env used in this project
#   conda env: hologenomnics
cd scAutoFM && source ./env_hologenomnics.sh

# 2) Always run training / search from the inner package directory
cd scAutoFM   # if not already there
```

All relative paths below (`../Geneformer/`, `./out/…`, `./experiments/…`) assume **cwd = `scAutoFM/`**.

## Environment & dependencies

| Item | Requirement |
|------|-------------|
| OS | Linux (CUDA GPU recommended) |
| Python | 3.10+ (tested with 3.10 in `hologenomnics`) |
| PyTorch | ≥ 2.0 with CUDA matching your driver |
| Key libs | `transformers` (<4.41), `datasets`, `timm`, `easydict`, `mmengine`, `anndata`, `scanpy`, `peft`, `pyyaml` |

Install from the repo root:

```bash
pip install -r requirements.txt
```

**hologenomnics tip:** `source ./env_hologenomnics.sh` sets `PYTHONNOUSERSITE=1` so `~/.local` packages do not break `timm` / `wandb` / NumPy. Entry scripts also load `lib/numpy_compat.py` as a NumPy 2.x shim for older wandb.

## Directory layout (after setup)

```
scAutoFM/                          # git clone root
├── README.md
├── LICENSE
├── requirements.txt
├── docs/baselines.md
├── Geneformer/                    # YOU create (pretrained weights; gitignored)
│   ├── gf-12L-30M-i2048/          # HF checkpoint (config.json + weights)
│   ├── geneformer/                # official package dicts (*.pkl)
│   └── token_dictionary_gc30M.pkl
└── scAutoFM/                      # code package (cwd for all commands)
    ├── Geneformer/                # tokenizer source (tracked)
    ├── experiments/scAutoFM/      # supernet + subnet YAMLs
    ├── experiments/{LoRA,Prefix,P_Adapter,S_Adapter}/
    ├── model/  lib/
    ├── out/<cell_dataset>/        # YOU create (cell tasks; gitignored)
    ├── data/gene/<gene_task>/     # YOU create (gene tasks; gitignored)
    └── saves/                     # checkpoints (gitignored)
```

## 1. Pretrained Geneformer weights

Download the **30M / 12-layer** Geneformer checkpoint used by this codebase (`gf-12L-30M-i2048`) from:

- https://huggingface.co/ctheodoris/Geneformer

Place it at the **repo root** (sibling of the inner `scAutoFM/` folder):

```text
Geneformer/gf-12L-30M-i2048/{config.json, pytorch_model.bin, ...}
Geneformer/geneformer/token_dictionary_gc30M.pkl
Geneformer/geneformer/gene_median_dictionary_gc30M.pkl
Geneformer/geneformer/gene_name_id_dict_gc30M.pkl
Geneformer/geneformer/ensembl_mapping_dict_gc30M.pkl
```

Training code loads weights via `../Geneformer/gf-12L-30M-i2048` and token dicts via `../Geneformer/geneformer/*.pkl`.  
The tracked package `scAutoFM/Geneformer/` resolves dictionary pickles from that same root install when local copies are absent.

Sanity check from `scAutoFM/`:

```bash
python -c "
from pathlib import Path
from Geneformer.tokenizer import TranscriptomeTokenizer
assert Path('../Geneformer/gf-12L-30M-i2048/config.json').exists()
assert Path('../Geneformer/geneformer/token_dictionary_gc30M.pkl').exists()
print('Geneformer OK', TranscriptomeTokenizer)
"
```

## 2. Datasets

Most raw scRNA-seq matrices stay **out of git**. For **Figure 5 independent test evaluation**, this repository ships ready-to-use artifacts under `scAutoFM/public_data/` (see [`docs/data_processing.md`](docs/data_processing.md)):

| Public path | What is included | Notes |
|-------------|------------------|-------|
| `public_data/aorta_with_test/` | `train/valid/test.dataset` + donor manifest / class dict | Donor-disjoint aorta cell-type task used for reported test ACC |
| `public_data/human_dcm_hcm/` | `test.dataset` + donor manifest / class dict | Independent disease test split (18023 cells); train/valid stay local (multi‑GB) |

These are the **tokenized** splits that `evaluation.py` / training loaders consume. Raw `.h5ad` sources are documented in [`docs/data_processing.md`](docs/data_processing.md) and rebuilt with `scripts/build_donor_splits.py` when needed. Other cell/gene tasks are still prepared locally under `scAutoFM/out/` or `scAutoFM/data/gene/`.

### 2.1 Cell classification tasks

Expected layout for each dataset directory passed to `--dataset_dir` / `--dataset_path`:

```text
out/<name>/   # or public_data/<name>/
  train.dataset/     # training and subnet retraining
  valid.dataset/     # architecture search and model selection
  test.dataset/      # independent final evaluation
  *_id_class_dict.pkl
```

Each split must contain at least columns: **`input_ids`**, **`label`**, **`length`**.

**Data partitioning and evaluation protocol.**

For cell-level prediction tasks, the dataset is organized into three mutually exclusive partitions: `train.dataset`, `valid.dataset`, and `test.dataset`.

- `train.dataset` is used for supernet training and subnet retraining.
- `valid.dataset` is used for evolutionary architecture search, validation, and model/checkpoint selection.
- `test.dataset` is held out from the entire model development process and used exclusively for final performance evaluation.

The independent test set must not be used for architecture search, hyperparameter tuning, checkpoint selection, or model training. The test results reported in the manuscript are obtained by evaluating the selected subnet checkpoint on this independent test partition (`evaluation.py --eval_split=test`).

| Dataset dir | Task | Label field (when preparing) | `--nb_classes` | Example sizes (train / valid / **test**) |
|-------------|------|------------------------------|----------------|------------------------------------------|
| `./public_data/aorta_with_test` | cell type (donor-split) | `label` | **12** | 6758 / 1379 / **1488** |
| `./public_data/human_dcm_hcm` | disease (donor-split) | `label` | **3** (NF / DCM / HCM) | (local) / (local) / **18023** |
| `./out/liver` | cell type | `cell_type` | **24** | ~17771 / ~2221 / (prepare locally) |
| `./out/kidney` | cell type | `cell_type` | **13** | ~9100 / ~1138 / (prepare locally) |
| `./out/kidney_balance` | cell type (balanced) | `cell_type` | **13** | ~2704 / ~338 / (prepare locally) |

**Do not use** legacy `./out/aorta` (train/valid only, no independent `test.dataset`) for manuscript test numbers.

**Prepare from `.h5ad`** (Ensembl IDs required):

1. Ensure `adata.var` has `ensembl_id` (or `gene_ids`) and cells have raw counts; set `adata.obs["n_counts"]`.
2. Prefer **donor-level** splits for held-out test (see `scripts/build_donor_splits.py` and `docs/data_processing.md`).
3. Use `prepare_data.py` / Geneformer `TranscriptomeTokenizer` to write tokenized HuggingFace datasets as `train.dataset` + `valid.dataset` + `test.dataset`.
4. Keep an `*_id_class_dict.pkl` mapping `{id: class_name}`; set `--nb_classes` to `len(dict)`.

Minimal check:

```bash
python -c "
from datasets import load_from_disk
d = load_from_disk('./public_data/aorta_with_test/test.dataset')
print(len(d), d.features)
"
```

### 2.2 Gene classification tasks (5-fold)

Expected layout for `--dataset_dir` / `--dataset_path`:

```text
data/gene/<task>/
  train_gene_labeled_ksplit{1..5}.dataset/
  valid_gene_labeled_ksplit{1..5}.dataset/
  test_gene_labeled_ksplit{1..5}.dataset/
```

| Task dir | Description | Classes | Select fold |
|----------|-------------|---------|-------------|
| `./data/gene/dosage_sensitivity` | Dosage-sensitive TF classification | 2 | `--dataset_id 1` … `5` |
| `./data/gene/bivalent_vs_lys4_only` | Bivalent vs H3K4me1-only | 2 | `--dataset_id …` |
| `./data/gene/bivalent_vs_no_methyl` | Bivalent vs no methylation | 2 | `--dataset_id …` |

Gene loaders use `*_ksplit{dataset_id}.dataset` (default `--dataset_id 1`).  
Binary gene tasks use `--task_type gene` (model sets `nb_classes=2` for token classification).

These labeled folds typically come from the Geneformer gene-classifier preprocessing pipeline (see official Geneformer docs / classifier utilities). Place the resulting `.dataset` folders under `data/gene/<task>/` as above.

## 3. Configs

| Path | Role |
|------|------|
| `experiments/scAutoFM/supernet/supernet-B_prompt.yaml` | Default prompt supernet search space (cell + gene) |
| `experiments/scAutoFM/supernet/supernet-A_prompt.yaml` | Alternate supernet space (used in some search runs) |
| `experiments/scAutoFM/subnet/<dataset>.yaml` | Fixed subnet for `--mode retrain` (contains `RETRAIN:` dims) |
| `experiments/LoRA|Prefix|P_Adapter|S_Adapter/*.yaml` | Ablations |

YAML keys: `SUPERNET` (max dims / depth), `SEARCH_SPACE` (candidate dims), optional `RETRAIN` (per-layer dims for subnet training).

## 4. Pipeline (supernet → search → subnet)

Working directory: **`scAutoFM/`**.

### 4.1 Train prompt supernet

**Cell (aorta example):**

```bash
CUDA_VISIBLE_DEVICES=0 python supernet_train.py \
  --cfg="./experiments/scAutoFM/supernet/supernet-B_prompt.yaml" \
  --mode=super \
  --task_type=cell \
  --custom-dataset \
  --dataset_dir="./out/aorta" \
  --label_name=cell_type \
  --nb_classes=12 \
  --batch-size=4 --lr=2e-4 --weight-decay=0.0001 \
  --epochs=50 --amp \
  --output_dir="./saves/supernet_aorta"
```

Other cell datasets (change dir / classes / label):

```bash
# liver — 24 cell types
--dataset_dir=./out/liver --nb_classes=24 --label_name=cell_type --output_dir=./saves/supernet_liver

# kidney_balance — 13 cell types
--dataset_dir=./out/kidney_balance --nb_classes=13 --label_name=cell_type --output_dir=./saves/supernet_kidney

# human DCM/HCM — 3 disease classes
--dataset_dir=./out/human_dcm_hcm --nb_classes=3 --label_name=disease --output_dir=./saves/supernet_human
```

**Gene (dosage sensitivity, fold 1):**

```bash
CUDA_VISIBLE_DEVICES=0 python supernet_train.py \
  --cfg="./experiments/scAutoFM/supernet/supernet-B_prompt.yaml" \
  --mode=super \
  --task_type=gene \
  --dataset_dir="./data/gene/dosage_sensitivity" \
  --dataset_id=1 \
  --lr=4e-4 --epochs=20 --amp \
  --output_dir="./saves/supernet_dosage_sensitivity_split1"
```

Checkpoint: `./saves/<run>/checkpoint.pth`.

### 4.2 Evolutionary search

Cell search loads **`valid.dataset`** from `--dataset_path` and needs a trained supernet `--resume`:

```bash
CUDA_VISIBLE_DEVICES=0 python evolution.py \
  --cfg="./experiments/scAutoFM/supernet/supernet-A_prompt.yaml" \
  --mode=search \
  --task_type=cell \
  --dataset_path="./out/liver" \
  --nb_classes=24 \
  --resume="./saves/supernet_liver/checkpoint.pth" \
  --batch-size=24 --param-limits=5.0 \
  --max-epochs=20 --assessment=acc \
  --output_dir="./saves/search_liver"
```

Gene search example:

```bash
CUDA_VISIBLE_DEVICES=0 python evolution.py \
  --cfg="./experiments/scAutoFM/supernet/supernet-B_prompt.yaml" \
  --mode=search \
  --task_type=gene \
  --dataset_path="./data/gene/dosage_sensitivity" \
  --dataset_id=1 \
  --resume="./saves/supernet_dosage_sensitivity_split1/checkpoint.pth" \
  --assessment=auc \
  --output_dir="./saves/search_dosage_sensitivity_split1"
```

Copy the discovered architecture into a subnet YAML under `experiments/scAutoFM/subnet/` (`RETRAIN:` block), or use an existing one (e.g. `aorta.yaml`, `liver.yaml`, `dosage.yaml`).

### 4.2.1 Export optimal subnet YAML

After search finishes, `evolution.py` writes `checkpoint-<epoch>.pth.tar` under `--output_dir`. Export the best architecture:

```bash
python get_optimal_subnet.py \
  --checkpoint_path="./saves/search_liver/checkpoint-20.pth.tar" \
  --assessment=acc \
  --template_cfg="./experiments/scAutoFM/supernet/supernet-A_prompt.yaml" \
  --output_cfg="./experiments/scAutoFM/subnet/liver_searched.yaml"
```

Then retrain with `--cfg=./experiments/scAutoFM/subnet/liver_searched.yaml --mode=retrain`.

### 4.3 Retrain / evaluate subnet

Retraining still uses `valid.dataset` for periodic validation and checkpoint selection.
Final evaluation uses `test.dataset` via `--eval_split=test`.
Both stages may share the same `--dataset_dir` parent path; they load different splits.
Use `./public_data/aorta_with_test` (not legacy `./out/aorta`) so a real independent test split is present.

```bash
# retrain discovered aorta subnet
# (train.dataset for updates; valid.dataset for validation / checkpoint selection)
CUDA_VISIBLE_DEVICES=0 python supernet_train.py \
  --cfg="./experiments/scAutoFM/subnet/aorta.yaml" \
  --mode=retrain \
  --task_type=cell \
  --custom-dataset \
  --dataset_dir="./public_data/aorta_with_test" \
  --nb_classes=12 \
  --batch-size=4 --lr=2e-4 --epochs=50 --amp \
  --output_dir="./saves/subnet_aorta"

# independent final evaluation on test.dataset
CUDA_VISIBLE_DEVICES=0 python evaluation.py \
  --cfg="./experiments/scAutoFM/subnet/aorta.yaml" \
  --mode=retrain \
  --task_type=cell \
  --custom-dataset \
  --dataset_dir="./public_data/aorta_with_test" \
  --eval_split=test \
  --nb_classes=12 \
  --resume="./saves/subnet_aorta/checkpoint.pth" \
  --eval --amp
```

Gene subnet example:

```bash
CUDA_VISIBLE_DEVICES=0 python supernet_train.py \
  --cfg="./experiments/scAutoFM/subnet/dosage.yaml" \
  --mode=retrain \
  --task_type=gene \
  --dataset_dir="./data/gene/dosage_sensitivity" \
  --dataset_id=1 \
  --epochs=20 --amp \
  --output_dir="./saves/subnet_dosage_split1"
```

### 4.4 Independent Test Evaluation for Figure 5

The Aorta example above illustrates the standard training and validation workflow. For reproducing the final test performance reported in Figure 5, the selected subnet checkpoint is evaluated on the independent `test.dataset`, rather than the `valid.dataset` used during architecture search and model selection.

Donor-split artifacts and processing details: [`docs/data_processing.md`](docs/data_processing.md).

From the `scAutoFM/` directory, run:

```bash
# Aorta (12 classes) — shipped under public_data/aorta_with_test
CUDA_VISIBLE_DEVICES=0 python evaluation.py \
  --cfg="./experiments/scAutoFM/subnet/aorta.yaml" \
  --mode=retrain \
  --task_type=cell \
  --custom-dataset \
  --dataset_dir="./public_data/aorta_with_test" \
  --eval_split=test \
  --nb_classes=12 \
  --resume="./saves/subnet_aorta/checkpoint.pth" \
  --eval --amp

# Human DCM/HCM (3 classes) — shipped test split under public_data/human_dcm_hcm
CUDA_VISIBLE_DEVICES=0 python evaluation.py \
  --cfg="./experiments/scAutoFM/subnet/human.yaml" \
  --mode=retrain \
  --task_type=cell \
  --custom-dataset \
  --dataset_dir="./public_data/human_dcm_hcm" \
  --eval_split=test \
  --nb_classes=3 \
  --resume="./saves/subnet_human/checkpoint.pth" \
  --eval --amp
```

The evaluation script loads the selected checkpoint without further parameter updates and reports the performance on `test.dataset`. The validation set remains reserved for model development and selection. Replace checkpoint paths with your saved subnet run if different.

## 5. Checklist: “pull → runnable”

1. [ ] Clone repo; `cd scAutoFM` (inner) for all commands  
2. [ ] Install `requirements.txt` (or `source ./env_hologenomnics.sh`)  
3. [ ] Place Geneformer `gf-12L-30M-i2048` + `geneformer/*.pkl` under repo-root `Geneformer/`  
4. [ ] Use `public_data/aorta_with_test` (or prepare `out/<name>/{train,valid,test}.dataset`) / gene folds under `data/gene/<task>/`  
5. [ ] Run the Geneformer sanity `python -c …` above  
6. [ ] Train supernet → search → retrain (**valid** only for selection)  
7. [ ] Final reported metrics: `evaluation.py --eval_split=test` (never silent fallback to valid)  

If imports fail with NumPy / wandb errors, use `PYTHONNOUSERSITE=1` or `env_hologenomnics.sh`.

## License

MIT — see [LICENSE](LICENSE).

## Citation

Please cite Geneformer and the scAutoFM paper when available. Baseline method pointers: [docs/baselines.md](docs/baselines.md).
