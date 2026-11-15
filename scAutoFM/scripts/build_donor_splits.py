#!/usr/bin/env python3
"""Build the approved donor-disjoint D1/D2 revision datasets.

This script refuses to overwrite an existing target. It writes to a sibling
staging directory, validates every artifact, and only then atomically renames
the staging directory to the requested ``*_with_test`` target.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import anndata as ad
from datasets import Value, load_from_disk

from Geneformer.tokenizer import TranscriptomeTokenizer


# Resolve paths relative to this file so the script works after clone.
SCAUTOFM_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SCAUTOFM_ROOT.parent
OUT_ROOT = SCAUTOFM_ROOT / "out"

SPECS = {
    "aorta": {
        "source": OUT_ROOT / "aorta" / "aorta.h5ad",
        "target": OUT_ROOT / "aorta_with_test",
        "target_source_name": "aorta_with_test.h5ad",
        "donor_col": "patient",
        "label_col": "celltype",
        "legacy_mapping": OUT_ROOT / "aorta" / "aorta_id_class_dict.pkl",
        "mapping_name": "aorta_with_test_id_class_dict.pkl",
        "splits": {
            "train": [
                "affected_1",
                "affected_2",
                "affected_5",
                "affected_6",
                "affected_7",
                "affected_8",
                "control_3",
            ],
            "valid": ["affected_3", "control_1"],
            "test": ["affected_4", "control_2"],
        },
    },
    "liver": {
        "source": OUT_ROOT / "liver" / "liver.h5ad",
        "target": OUT_ROOT / "liver_with_test",
        "target_source_name": "liver_with_test.h5ad",
        "donor_col": "donor_id",
        "label_col": "cell_type",
        "legacy_mapping": OUT_ROOT / "liver" / "liver_id_class_dict.pkl",
        "mapping_name": "liver_with_test_id_class_dict.pkl",
        "splits": {
            "train": ["TSP6", "TSP19"],
            "valid": ["TSP17"],
            "test": ["TSP14"],
        },
    },
}


def load_mapping(path: Path) -> tuple[dict[int, str], dict[str, int]]:
    with path.open("rb") as handle:
        id_to_class = pickle.load(handle)
    id_to_class = {int(key): str(value) for key, value in id_to_class.items()}
    if sorted(id_to_class) != list(range(len(id_to_class))):
        raise ValueError(f"Non-contiguous class IDs in {path}: {sorted(id_to_class)}")
    class_to_id = {value: key for key, value in id_to_class.items()}
    if len(class_to_id) != len(id_to_class):
        raise ValueError(f"Duplicate class names in {path}")
    return id_to_class, class_to_id


def tokenize_split(
    split_h5ad: Path,
    output_dataset: Path,
    label_col: str,
    class_to_id: dict[str, int],
    expected_rows: int,
) -> None:
    with tempfile.TemporaryDirectory(prefix="scautofm_tokenize_") as temp_name:
        temp_root = Path(temp_name)
        input_dir = temp_root / "input"
        output_dir = temp_root / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        os.symlink(split_h5ad, input_dir / split_h5ad.name)

        tokenizer = TranscriptomeTokenizer(
            custom_attr_name_dict={label_col: "label"},
            model_input_size=2048,
            special_token=False,
            nproc=4,
        )
        tokenizer.tokenize_data(
            file_format="h5ad",
            data_directory=input_dir,
            output_directory=output_dir,
            output_prefix=split_h5ad.stem,
        )

        raw_dataset = output_dir / f"{split_h5ad.stem}.dataset"
        dataset = load_from_disk(str(raw_dataset))
        if len(dataset) != expected_rows:
            raise ValueError(
                f"Tokenizer row count mismatch for {split_h5ad}: "
                f"{len(dataset)} != {expected_rows}"
            )
        unknown = sorted(set(dataset["label"]) - set(class_to_id))
        if unknown:
            raise ValueError(f"Labels absent from the shared mapping: {unknown}")

        dataset = dataset.map(
            lambda row: {"label": class_to_id[row["label"]]},
            num_proc=1,
            desc=f"Encoding {split_h5ad.stem} labels",
        )
        dataset = dataset.cast_column("label", Value("int64"))
        keep = {"input_ids", "label", "length"}
        missing = keep - set(dataset.column_names)
        if missing:
            raise ValueError(f"Missing token columns for {split_h5ad}: {sorted(missing)}")
        extras = [name for name in dataset.column_names if name not in keep]
        if extras:
            dataset = dataset.remove_columns(extras)
        dataset.save_to_disk(str(output_dataset))


def build_dataset(name: str, spec: dict) -> dict:
    source = Path(spec["source"])
    target = Path(spec["target"])
    staging = target.with_name(f".{target.name}.building")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite target: {target}")
    if staging.exists():
        raise FileExistsError(f"Refusing to overwrite staging directory: {staging}")
    if not source.is_file():
        raise FileNotFoundError(source)

    id_to_class, class_to_id = load_mapping(Path(spec["legacy_mapping"]))
    adata = ad.read_h5ad(source)
    donor_col = spec["donor_col"]
    label_col = spec["label_col"]
    for column in (donor_col, label_col, "n_counts"):
        if column not in adata.obs.columns:
            raise ValueError(f"{source} lacks obs[{column!r}]")
    if "ensembl_id" not in adata.var.columns:
        raise ValueError(f"{source} lacks var['ensembl_id']")

    source_donors = set(map(str, adata.obs[donor_col]))
    assigned = [donor for values in spec["splits"].values() for donor in values]
    if len(assigned) != len(set(assigned)):
        raise ValueError(f"A donor is assigned to multiple splits for {name}")
    if set(assigned) != source_donors:
        raise ValueError(
            f"Donor assignment differs from source for {name}: "
            f"missing={sorted(source_donors - set(assigned))}, "
            f"extra={sorted(set(assigned) - source_donors)}"
        )

    source_labels = set(map(str, adata.obs[label_col]))
    if source_labels - set(class_to_id):
        raise ValueError(
            f"Source labels missing from legacy mapping: {sorted(source_labels - set(class_to_id))}"
        )

    statistics: list[dict] = []
    staging.mkdir(parents=False)
    try:
        shutil.copy2(source, staging / spec["target_source_name"])
        with (staging / spec["mapping_name"]).open("wb") as handle:
            pickle.dump(id_to_class, handle)

        for split in ("train", "valid", "test"):
            donors = list(spec["splits"][split])
            mask = adata.obs[donor_col].astype(str).isin(donors).to_numpy()
            split_adata = adata[mask].copy()
            observed_donors = set(map(str, split_adata.obs[donor_col]))
            if observed_donors != set(donors):
                raise ValueError(
                    f"Observed donors mismatch for {name}/{split}: "
                    f"{sorted(observed_donors)} != {sorted(donors)}"
                )
            split_dir = staging / split
            split_dir.mkdir()
            split_h5ad = split_dir / f"{split}.h5ad"
            split_adata.write_h5ad(split_h5ad)

            tokenize_split(
                split_h5ad=split_h5ad,
                output_dataset=staging / f"{split}.dataset",
                label_col=label_col,
                class_to_id=class_to_id,
                expected_rows=split_adata.n_obs,
            )

            class_counts = Counter(map(str, split_adata.obs[label_col]))
            donor_counts = Counter(map(str, split_adata.obs[donor_col]))
            statistics.append(
                {
                    "dataset": name,
                    "split": split,
                    "n_cells": int(split_adata.n_obs),
                    "n_donors": len(donor_counts),
                    "n_classes_observed": len(class_counts),
                    "donors": dict(sorted(donor_counts.items())),
                    "class_counts": dict(sorted(class_counts.items())),
                }
            )

        if sum(row["n_cells"] for row in statistics) != adata.n_obs:
            raise ValueError(f"Split rows do not sum to source rows for {name}")
        donor_sets = {
            row["split"]: set(row["donors"])
            for row in statistics
        }
        for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
            overlap = donor_sets[left] & donor_sets[right]
            if overlap:
                raise ValueError(f"Donor leakage in {name}: {left}/{right}={sorted(overlap)}")

        manifest = {
            "status": "complete",
            "protocol": "fixed donor-level split; train for fitting, valid for selection, test for final reporting",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_h5ad": str(source),
            "source_n_cells": int(adata.n_obs),
            "donor_column": donor_col,
            "label_column": label_col,
            "id_to_class": id_to_class,
            "splits": statistics,
            "token_dataset_columns": ["input_ids", "label", "length"],
            "geneformer": {
                "model_series": "30M",
                "model_input_size": 2048,
                "special_token": False,
            },
        }
        (staging / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        with (staging / "split_statistics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["dataset", "split", "n_cells", "n_donors", "n_classes_observed", "donors", "class_counts"],
            )
            writer.writeheader()
            for row in statistics:
                out_row = dict(row)
                out_row["donors"] = json.dumps(row["donors"], ensure_ascii=False, sort_keys=True)
                out_row["class_counts"] = json.dumps(row["class_counts"], ensure_ascii=False, sort_keys=True)
                writer.writerow(out_row)

        # Reload every final artifact before publishing the staging directory.
        for row in statistics:
            split = row["split"]
            reloaded_h5ad = ad.read_h5ad(staging / split / f"{split}.h5ad", backed="r")
            if reloaded_h5ad.n_obs != row["n_cells"]:
                raise ValueError(f"Reloaded h5ad count mismatch for {name}/{split}")
            reloaded_h5ad.file.close()
            reloaded_dataset = load_from_disk(str(staging / f"{split}.dataset"))
            if len(reloaded_dataset) != row["n_cells"]:
                raise ValueError(f"Reloaded dataset count mismatch for {name}/{split}")
            if reloaded_dataset.column_names != ["input_ids", "label", "length"]:
                raise ValueError(
                    f"Unexpected columns for {name}/{split}: {reloaded_dataset.column_names}"
                )
            if not set(reloaded_dataset["label"]).issubset(set(id_to_class)):
                raise ValueError(f"Invalid numeric labels for {name}/{split}")

        os.replace(staging, target)
        return manifest
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    finally:
        if getattr(adata, "file", None) is not None:
            try:
                adata.file.close()
            except Exception:
                pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=sorted(SPECS),
        default=sorted(SPECS),
    )
    args = parser.parse_args()

    for name in args.datasets:
        print(f"START {name}", flush=True)
        manifest = build_dataset(name, SPECS[name])
        print(json.dumps(manifest, ensure_ascii=False, sort_keys=True), flush=True)
        print(f"COMPLETE {name}: {SPECS[name]['target']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
