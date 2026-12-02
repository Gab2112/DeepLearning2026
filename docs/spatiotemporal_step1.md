# Step 1 — Internal spatiotemporal partition

Base reviewed: `Gab2112/DeepLearning2026`, main `3268bab94e34f437e567b3cccc1788efed42ce72`.

## Installation

Copy only the new files from this package into their corresponding paths in the repository. No existing source file needs replacement. Run from the repository root:

```bash
python -m unittest discover -s tests -p test_spatiotemporal_split.py -v
python -m src.data.spatiotemporal_split --data-dir DATA/train_multi_output_clear_sky --output runs/spatiotemporal/split.json --num-val-tiles 14 --split-seed 42 --fit-start 2017-01-01 --cutoff 2019-01-01 --validation-end 2020-01-01 --embargo-days 30
```

Compare the manifest SHA-256 with the value reported below. A different data version or tile allocation can legitimately change it; investigate discrepancies rather than overriding them. Run using a trusted local dataset: object-array NPZ timestamp fields require NumPy `allow_pickle=True`.

## Protocol

Reuse the existing climate-stratified 70/14 geographic tile allocation with a fixed **split seed** of 42 (independent of future model-training seeds). Each row is identified by its tile stem and its original zero-based window index. Use actual history, future, and target timestamp arrays, not target-year labels or JSON future-start metadata (which refers to the first target acquisition). A window is assigned only if its full temporal support lies inside its period. Dates are midnight boundaries. Fitting/spatial periods start on 2017-01-01 and end before 2019-01-01. The 30-day embargo spans 2019-01-01 through 2019-01-30; temporal/combined periods start on 2019-01-31 and end before 2020-01-01. Windows wholly from 2020 onward go to reserve. Crossing windows and those within the embargo are excluded from selection but remain in the manifest. Any tile in the nominal fitting group without eligible fitting windows cannot contribute to a pure temporal holdout; its late windows are excluded, not relabeled.

The manifest is deterministic and includes parameters, geographic allocation, index lists, per-tile counts, timestamp-order hashes, counts and exclusion reasons, and a canonical manifest hash. The SHA-256 field is computed over the compact sorted-key JSON before adding the hash field. Timestamp hashes bind each tile's manifest to the ordered three timestamp arrays, not to all weather/vegetation values. Every original training row belongs to one partition. No data are rewritten. Only the official train folder is used.

## Actual run on supplied DATA(1).zip (train only)

| Partition | Tiles with eligible rows | Windows |
|---|---:|---:|
| fitting | 69 | 46086 |
| val_spatial | 13 | 12306 |
| val_temporal | 60 | 30517 |
| val_combined | 12 | 5728 |
| reserve | 28 | 1467 |
| excluded | 40 | 8595 |
| total | 84 unique | 104699 |

Exclusions: 7342 cutoff/embargo, 664 crossing the 2020 boundary, 589 from tile 34TFP (no eligible fitting rows). Tile 30UUA has no eligible early spatial validation windows. Nominal geographic groups are still 70/14. Tiles may appear in multiple temporal partitions, so tile counts are not additive. Manifest hash: `e9d06842e2fe6127602b77b6deb00cb2926c7121229e2ac5188ba2eb76cfc0c8`.

Verification: six targeted unit tests passed using NumPy 2.3.5 and a local reproduction of the existing geographic splitter's algorithm; two full manifest generations on the supplied data were byte-identical. This is not a full repository test run. The remote code was reviewed but not cloned into this environment, and the package has not been committed or pushed. Re-run the tests in the real checkout. No models, scalers, training scripts or existing default split behavior have been changed. The new manifest is not yet consumed by those components; that integration belongs to later steps. Full cross-partition timestamp/minicube overlap audit is explicitly deferred to Step 2.
