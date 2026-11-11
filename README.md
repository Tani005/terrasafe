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

### Planned fix
Supplement the Hazard class specifically with Big Rock-labeled patches drawn from the other missions' test sets (MER, M2020), while keeping Safe/Caution patches sourced only from Curiosity. **This supplementing is needed only for the test set** — the training set already has sufficient Hazard patches (6,471) and requires no changes. This is a targeted fix for one underrepresented class in one split, not a change in overall dataset scope — already anticipated as a backup option in the project proposal's prepared Q&A.

## Next steps
- [x] Confirm Hazard patch count in the training set — confirmed sufficient (6,471), no action needed
- [ ] Pull supplementary Big Rock patches from MER/M2020 **test sets only** to bring test-set Hazard up to ≥500
- [ ] Implement sol-based train/validation split
- [ ] Begin Week 2 (handcrafted features, Logistic Regression, Random Forest)
