# Public evaluation datasets

Artifacts used for the **independent test** numbers in the manuscript (Figure 5).

| Path | Contents |
|------|----------|
| `aorta_with_test/` | Donor-disjoint aorta cell-type task: tokenized `train/valid/test.dataset` (+ manifests) |
| `human_dcm_hcm/` | Donor-disjoint disease task: tokenized `test.dataset` (+ manifest) |

Raw `test.h5ad` files are intentionally not in git; see `docs/data_processing.md`.
Full processing notes: [`docs/data_processing.md`](../../docs/data_processing.md).

**Protocol:** train → fit; valid → search / checkpoint selection; test → final `evaluation.py --eval_split=test` only.
