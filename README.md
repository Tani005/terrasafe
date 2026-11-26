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


## Next steps
- [x] Confirm Hazard patch count in the training set — confirmed sufficient (6,471), no action needed
- [ ] Pull supplementary Big Rock patches from MER test set and merge into test-set Hazard class (approach decided, code not yet written)
- [x] Implement sol-based train/validation split — done, verified leak-free
- [ ] Begin Week 2 (handcrafted features, Logistic Regression, Random Forest)
