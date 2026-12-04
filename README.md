# TerraSafe — Project Log

Lightweight hazard classification (safe/caution/hazard) for Mars rovers using NASA's AI4Mars dataset (Curiosity Navcam subset). Recall-optimized, benchmarked against real rover hardware constraints (RAD750: 200MHz, 256MB RAM). CS6140 final project.

## Authors
Darshan Konnur, Tanushree Thakkar

## Status: Week 1 — Data and patches

### Dataset
- Source: NASA JPL's AI4Mars dataset, v0.6 (Zenodo)
- Scope: Curiosity Navcam subset only (`msl/ncam`), chosen to keep image resolution and camera source consistent across the comparison
- Training: 16,064 images, folder `msl/ncam/labels/train`
- Test: 322 expert-labeled images, folder `msl/ncam/labels/test/masked-gold-min3-100agree` (the strictest, 100%-agreement merge variant)

### Class mapping
- Big Rock → Hazard
- Sand, Bedrock → Caution
- Soil → Safe

### Pixel-level class distribution (Curiosity-only, training set)
Verified via full pixel count across all 16,064 training label masks:
- NULL: 44.44%
- Soil: 20.69%
- Bedrock: 27.67%
- Sand: 6.69%
- Big Rock: 0.51%

### Patch extraction
- Patch size: 128×128, non-overlapping
- Drop rule: patch dropped if <50% of its pixels are labeled (non-NULL)
- Hazard rule: patch labeled Hazard if ≥20% of its *labeled* pixels are Big Rock (10%/30% to be tested as sensitivity variants); otherwise majority-vote among labeled pixels, mapped to the 3-tier scheme

### Finding: Hazard class is severely underrepresented in the test set
Running the extraction pipeline on the 322-image expert test set produced:
- Safe: 3,770 patches
- Caution: 3,385 patches
- **Hazard: 7 patches**

This is far below the ≥500/class requirement.

### Training set patch counts (confirmed)
- Safe: 218,368
- Caution: 366,370
- Hazard: 6,471

All three classes comfortably clear the ≥500/class threshold. No changes needed to the training set — the Hazard shortage is isolated to the test set only.

### Test-set fix: MER pooling
Supplementing the Hazard class specifically with Big Rock-labeled patches from MER's expert-labeled test set (Spirit + Opportunity combined test set — M2020/Perseverance has no comparable expert-labeled test split, so it isn't used), while keeping Safe/Caution patches sourced only from Curiosity. MER's test set contributes 37 additional Hazard patches, bringing the combined total to 44 — still short of 500. Flagged to the course instructor (via email) and discussed with a senior, who endorsed this approach; proceeding with it while awaiting instructor confirmation. This is a targeted fix for one underrepresented class in one split, not a change in overall dataset scope.

### Sol-aware train/validation split
MSL filenames don't expose a clean sol number directly (only a raw SCLK spacecraft-clock timestamp). Implemented a sol-aware split by sorting all training images chronologically by SCLK, dividing the sorted timeline into 40 windows (clusters of temporally-close images), and randomly assigning whole windows to train or validation (80/20) — never splitting a single window's images across both. This avoids leakage from overlapping same-day images while still giving validation a representative sample across the full mission timeline.

Two bugs found and fixed during implementation:
- SCLK regex initially missed 37 right-camera (`NR`) filenames, only matching left-camera (`NL`) ones — fixed by widening the pattern to `N[LR][AB]_`
- Window division using integer floor division initially dropped a small remainder of images — fixed by redistributing leftover images across the first few windows instead of discarding them

Final split: 12,852 training images / 3,212 validation images (16,064 total, fully accounted for, zero image overlap between splits).

### Train/validation patch extraction — verified
Ran patch extraction on the sol-aware split. Confirmed zero image overlap between train and validation, and confirmed combined counts exactly match the full-dataset totals (no patches lost or duplicated):
- Train: Safe 162,496 / Caution 299,823 / Hazard 5,778
- Validation: Safe 55,872 / Caution 66,547 / Hazard 693


## Setup

```bash
pip install -r requirements.txt
python scripts/fetch_msl_ncam.py     # 5.6 GB: Curiosity Navcam labels, the images that have a label, MER test set
python -m pytest tests -q            # tests use a synthetic mini-dataset, no download needed
```

`fetch_msl_ncam.py` reads the table of contents of the 16.2 GB Zenodo archive and downloads only the byte ranges that hold the files we use. Every file is checked against the CRC stored in the archive, and a second run resumes. `--what labels` fetches the label masks alone (90 MB). Data lands in `ai4mars_data/` (gitignored).

## Status: Week 1 (continued): saved patch dataset

The output of patch extraction and of the sol-aware split is saved in `artifacts/patch_dataset/` (5.6 MB, in git), so no session has to run extraction again.

- `patch_index.parquet`: one row per kept patch (601,829 rows). Image, row and column of the patch, labeled-pixel counts for the four terrain classes, tier label, split (`train` / `val` / `test` / `test_mer`), time window, spacecraft clock and rover position (site, drive).
- `images.csv`: one row per label image (16,590), including the 163 training masks that are entirely unlabeled.
- `manifest.json`: parameters, per-split counts and a fingerprint of the content.

```python
import sys; sys.path.insert(0, "src")
from patch_index import load_index, relabel, expert_test_rows

index, images, manifest = load_index("artifacts/patch_dataset")   # well under a second
train = index[index.split == "train"]
y_at_30 = relabel(index, 0.30)        # tier labels under a 30% hazard rule
```

Checked against `src/patch_extraction.py` patch for patch with `python scripts/verify_patch_dataset.py --against-reference`: 0 differences in all four splits, and every count in this README reproduces. Rebuilding takes about 20 seconds (`python scripts/build_patch_dataset.py`).

Two things the table makes cheap:

- **Hazard-rule variants.** The index keeps pixel counts per class, and the set of kept patches does not depend on the hazard rule, so the 10% and 30% variants are a relabel of the table. Hazard patches at 10 / 20 / 30%: train 6,417 / 5,778 / 5,295, validation 809 / 693 / 597.
- **MER pooling.** The MER expert test set is indexed as split `test_mer` (3,458 patches, 37 hazard, matching the count above). `expert_test_rows(index)` returns the Curiosity test patches plus the MER hazard patches.

### Data audit

`python scripts/audit_dataset.py` writes the tables in `results/audit/`. What it found:

- **Split boundaries.** No image is in both train and validation, and no left/right stereo pair is separated. The 40 windows are cut by image count, though, not at gaps in time: all 10 boundaries between a training and a validation window fall inside an imaging sequence (images 24 s to 24 min apart), and at 8 of them the rover had not moved. 92 of 3,212 validation images (2.9%; 3,269 patches, 8 of them hazard) were taken at a rover stop that also supplied training images. The split is unchanged; validation results are reported on all patches and on a strict subset without those images (`patch_index.at_seen_position`).
- **Hazard over time.** Hazard patches per window range from 0 to 780, and 4 windows have none. The validation windows hold 693 of 6,471. `patch_index.window_folds` groups the same 40 windows into 5 folds, with fold 0 equal to the validation split, for cross-validation over all hazard patches.
- **Expert test labels.** All 7 hazard test patches come from one image. The `min3` merge keeps 35% of pixels but only 20% of the big-rock pixels that `min1` has.

  | Merge | Curiosity images with big rock | Curiosity hazard patches | MER hazard patches | Pooled |
  |---|---|---|---|---|
  | min3 (current) | 5 | 7 | 37 | 44 |
  | min2 | 20 | 12 | 48 | 60 |
  | min1 | 53 | 30 | 98 | 128 |

  No option reaches 500. With 44 patches, a model that caught 90% of them would have a 95% interval of 79 to 96% even if the patches were independent. MER patches also come from other rovers and cameras, so recall on them measures transfer across missions and should be reported separately from Curiosity.
- **Test and training scenes.** 171 of the 322 test images were taken at a rover stop that also has training images. That is how AI4Mars sampled its test set.
- **Labelling rule.** 1 patch of 591,209 has an exact tie between classes, and for 10 a majority over tiers instead of terrain classes would differ.

## Next steps
- [x] Confirm Hazard patch count in the training set — confirmed sufficient (6,471), no action needed
- [x] Pull supplementary Big Rock patches from MER test set and merge into test-set Hazard class: indexed as split `test_mer`, pooled by `expert_test_rows` (final evaluation still to run, once)
- [x] Save finalized patch dataset and metadata, with reusable loading: `artifacts/patch_dataset/`, `patch_index.load_index`
- [x] Implement sol-based train/validation split — done, verified leak-free
- [ ] Begin Week 2 (handcrafted features, Logistic Regression, Random Forest)
