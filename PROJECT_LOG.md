# TerraSafe — Project Log

Lightweight hazard classification (safe/caution/hazard) for Mars rovers using NASA's AI4Mars dataset (Curiosity Navcam subset). Recall-optimized, benchmarked against real rover hardware constraints (RAD750: 200MHz, 256MB RAM). CS6140 final project.

## Authors
Darshan Ravindra Konnur, Tanushree Thakkar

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

`fetch_msl_ncam.py` reads the table of contents of the 16.2 GB Zenodo archive and downloads only the byte ranges that hold the files we use: about 6.0 GB transferred for 5.6 GB on disk. Every file is checked against the CRC stored in the archive, a second run resumes where the first stopped, and `--verify` re-checks the files already on disk. `--what labels` fetches the label masks alone (86 MB to download, 116 MB on disk); that is enough to rebuild the patch dataset and run the audit, and only features, pixels and the patch gallery need the images. Data lands in `ai4mars_data/` (gitignored). To keep it somewhere else, set `TERRASAFE_DATA` or pass `--dest`; the other scripts look in the same place.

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

- **Split boundaries.** No image is in both train and validation, and none of the 37 left/right stereo pairs is separated. The 40 windows are cut by image count, though, not at pauses in imaging. At all 10 boundaries between a training and a validation window the images on either side were taken 24 s to 24 min apart: 5 boundaries cut through a single Navcam sequence, 3 separate two sequences taken at the same rover stop, and 2 separate consecutive stops of one drive. So 92 of 3,212 validation images (2.9%; 3,269 patches, 8 of them hazard) were taken at a rover stop that also supplied training images. The split is unchanged; validation results are reported on all patches and on a strict subset without those images (`patch_index.at_seen_position`).
- **Hazard over time.** The 6,471 hazard patches sit in 1,238 images at 395 of 1,493 rover stops. Hazard patches per window range from 0 to 780, and 4 windows have none. The validation windows hold 693, a hazard-poor draw: only 7% of random draws of 8 windows hold as few (median 1,258), and hazard is 0.56% of validation patches against 1.23% in training. `patch_index.window_folds` groups the same 40 windows into 5 folds (693 / 1,512 / 1,072 / 1,450 / 1,744 hazard patches), with fold 0 equal to the validation split, for cross-validation over all hazard patches. Fold boundaries cut through rover stops too: 745 images (4.6%, 219 hazard patches) share a stop with the folds their model is fit on.
- **Expert test labels.** All 7 hazard test patches come from one image. The `min3` merge is one reason: it keeps 60% of the pixels that `min1` labels but only 20% of its big-rock pixels. The other is the test set itself: at the training hazard rate its 322 images would yield roughly 78 to 135 hazard patches, and big rock is rarer in the test images (0.11% of pixels under `min1`) than in training (0.51%).

  | Merge | Curiosity hazard patches (images) | MER hazard patches (images) | Pooled |
  |---|---|---|---|
  | min3 (current) | 7 (1) | 37 (3) | 44 (4) |
  | min2 | 12 (5) | 48 (6) | 60 (11) |
  | min1 | 30 (16) | 98 (15) | 128 (31) |

  No option reaches 500. With 44 patches, a model that caught 90% of them would have a 95% interval of 79 to 96% if the patches were independent, and they come from 4 images. MER patches also come from other rovers and cameras, so recall on them measures transfer across missions and is better reported separately from Curiosity.
- **Test and training scenes.** No test image was taken within an hour of a training or validation image, so the test set looks held out by imaging day. But the rover often stays at one stop for days: 171 of the 322 test images were taken at a stop that also has training or validation images (137 for the training split alone), including the one image that holds the hazard patches.
- **Labeling rule.** Big rock is already the most common class in 4,994 of the 6,471 hazard patches; the 20% rule adds the other 1,477. 2,989 patches hold some big rock but stay below the rule. 1 patch of 591,209 has an exact tie between classes, and for 10 a majority over tiers instead of terrain classes would differ.
- **A defect in the archive.** `NLB_617390820EDR_F0762792NCAM00385M1.JPG` is a byte-identical copy of `NLB_570254431EDR_F0673136NCAM00286M1.JPG` (same size and CRC in the archive's table of contents), so its 64 training patches, all safe, pair a mask with the wrong picture. Left in place.

## Status: Week 2: classical models

```bash
python scripts/train_classical.py                      # fit on train, score on validation
python scripts/train_classical.py --protocol cv        # 5-fold cross-validation over the 40 time windows
python scripts/train_classical.py --protocol forward   # fit on the earliest windows, score the latest
```

The first run computes the 42 handcrafted features of all 601,829 patches (about 3 minutes on 8 cores) and caches them in `artifacts/cache/`. Each run writes one JSON file per model to `results/classical/`.

| File | What it holds |
|---|---|
| `src/features.py` | The feature set of the proposal: 16-bin intensity histogram, four intensity moments, Sobel and Canny statistics, uniform LBP histogram, GLCM properties at two distances. 42 numbers per patch. |
| `src/metrics.py` | Confusion matrices, the hazard precision-recall curve, operating points, bootstrap intervals, paired comparison of two models. |
| `src/classical.py` | Logistic regression and random forest with class weighting, the three evaluation protocols, model size. |
| `scripts/train_classical.py` | Command line for the above. `--level tier`, `--feature-groups`, `--cap-per-image` and `--set KEY=VALUE` run variants; give a variant a `--tag` so that it gets its own result file. A run whose settings differ from an existing result file of the same name is refused before anything is fitted, unless `--overwrite` is given. |
| `scripts/compare_models.py` | Paired comparison of two models from their stored held-out predictions. |

### How models are scored

Hazard is the positive class, and the hazard score is the predicted probability of big rock. Three decisions shape every number below.

- **Two operating points.** The safety setting is the threshold that catches 95% of the hazard patches. Its recall is fixed by construction, so what it tells us is its cost: the share of all patches flagged. To compare models we use hazard recall at a fixed alert budget, with 5%, 10% or 20% of all patches flagged.
- **Transferred thresholds.** A threshold chosen and scored on the same patches reaches its target by definition. The recall we report comes from a threshold chosen on other time windows.
- **Cross-validation over mission time.** The validation split holds 693 hazard patches at half the hazard rate of the rest of the data (see Data audit), so its precision does not carry over. `--protocol cv` groups the 40 windows into 5 folds, with fold 0 equal to the validation split, fits on four and scores the fifth. All 6,471 hazard patches are then scored by a model that never saw their window. Intervals come from resampling whole windows, with thresholds chosen again in every replicate.

None of this touches the expert test sets. Their one evaluation is in the final section below.

### Results

Cross-validated over 591,209 patches; 95% intervals in brackets.

| Model | AUPRC | Hazard recall at 5% flagged | at 10% | at 20% | Flagged to catch 95% | Precision there |
|---|---|---|---|---|---|---|
| Logistic regression (256 stored numbers) | 0.194 [0.132, 0.269] | 56% [49, 64] | 71% [64, 78] | 84% [79, 89] | 42% [32, 48] | 2.5% |
| Random forest (300 trees) | 0.203 [0.152, 0.291] | 58% [52, 65] | 74% [68, 79] | 86% [82, 90] | 41% [33, 48] | 2.5% |

- **The forest ranks slightly better.** On the same resampled windows it is ahead by 2.9 points of recall at 10% flagged [+0.9, +5.1]. That lead is resolved at this budget only: not at 5% or 20% flagged, nor in AUPRC. At the 95% operating point the two cannot be told apart.
- **95% recall is expensive.** Either model has to flag about four patches in ten, and 2.5% of the flagged patches are hazard.
- **The average hides weak stretches.** Pooled over the five folds, thresholds chosen on the other four deliver 94.9% and 94.7% recall. That is close to the target almost by construction, since each threshold is chosen on four fifths of the same scores. Window by window it looks different: of the 29 windows with at least 40 hazard patches, logistic regression is below 90% in 5 (worst 64%) and the forest in 4 (worst 74%). For logistic regression the share flagged ranges from 3% to 84% across all 40 windows.
- **The latest windows are hard under either protocol.** Fitted on windows 0 to 23 with the threshold from 24 to 31, recall on windows 32 to 39 is 91% (logistic regression) and 84% (forest) against the target of 95%. Cross-validation, where the models have also seen later terrain, gives 85% and 85% on the same windows, but its thresholds flag fewer patches there (20% and 26%, against 27% and 29% forward), so the two pairs of recalls are not at one operating point. At an equal budget, with 10% of these patches flagged, the forward models catch 72% and 66% and the cross-validated ones 72% and 69% (`scripts/score_windows.py`, `results/forward_windows/`): most of the shortfall belongs to that stretch of terrain. The forward models were also fitted on fewer windows (24 against 32), so what gap remains is not evidence about the direction of time. 505 of its 717 hazard patches sit in one window, so there is no interval.
- **Shared rover stops do not matter.** Dropping the 25,707 patches taken at a stop their model also trained on changes recall by 0.1 points.
- **Size.** Logistic regression is 1 kB. The forest as fitted has 13.8 million nodes, 221 MB at 16 bytes per node. A compact forest (100 trees, depth at most 12, at least 50 patches per leaf) has 0.26 million nodes, 4.1 MB, and loses 1.4 points of recall at 10% flagged [-3.3, +0.1] and 0.016 AUPRC [-0.030, -0.005].
- **Features.** The four intensity moments alone reach 62% recall at 10% flagged, against 71% for all 42 features. Local binary patterns are the group whose removal costs the most: 3.2 points of recall at 10% flagged [-5.4, -0.8] and 0.057 AUPRC [-0.096, -0.024], both resolved. Results of all variants are in `results/ablations/`.

## Status: Week 3: hazard-rule sensitivity

```bash
python scripts/run_sensitivity.py      # cross-validated by default; per model: 3 rules x 5 folds = 15 fits
```

`src/sensitivity.py` fits a model with labels under each hazard rule (10%, 20%, 30% big rock) and scores its held-out predictions against the labels under every rule. Nothing is extracted again: the kept patches do not depend on the rule, so each variant is a relabel of the saved index (755 patches change label at 10%, 579 at 30%). The harness takes any function from (rows to fit on, their labels, rows to score) to probabilities, so the CNN goes through the same grid.

Trained and scored under the same rule, cross-validated. The last column here is the share flagged at the threshold chosen on the scored patches themselves, so it reads slightly lower than in the Week 2 table, where the threshold comes from other folds:

| Model | Hazard rule | Hazard patches | AUPRC | Hazard recall at 10% flagged | Flagged to catch 95% (tuned) |
|---|---|---|---|---|---|
| Logistic regression | 10% | 7,226 | 0.187 | 68% | 45% |
| Logistic regression | 20% | 6,471 | 0.194 | 71% | 41% |
| Logistic regression | 30% | 5,892 | 0.195 | 73% | 40% |
| Random forest | 10% | 7,226 | 0.201 | 71% | 44% |
| Random forest | 20% | 6,471 | 0.203 | 74% | 41% |
| Random forest | 30% | 5,892 | 0.204 | 75% | 40% |

- **The rule used for training hardly matters.** Scored against the 20% labels, recall at 10% flagged moves by 0.7 points (logistic regression) and 0.5 points (forest) across the three training rules.
- **A stricter rule is an easier task.** Fewer and larger rocks are left, and both models find them more easily: recall at 10% flagged rises by 4 to 5 points from the 10% rule to the 30% rule, and the share flagged falls. AUPRC rises a little for logistic regression and stays flat for the forest.
- **No conclusion changes.** Each estimate moves by 4 to 5 points, inside its own interval, and the forest stays slightly ahead in recall at 10% flagged under every rule. The full 3 x 3 grids are in `results/sensitivity/`. The CNN's grid is in the CNN section below.

## Status: Week 4: compute, figures and report draft

```bash
python scripts/benchmark_classical.py     # time features and prediction on one thread (idle machine, about 4 minutes)
python scripts/make_figures.py            # every figure whose inputs exist, into report/figures/
python scripts/make_report_inputs.py      # the report's numbers and tables, and results/README.md
cd report && tectonic main.tex            # or pdflatex main.tex
```

- **[`results/README.md`](results/README.md)** is the place to read results: generated tables and figures for everything above.
- **[`report/main.pdf`](report/main.pdf)** is the final report (9 pages and references).
- No result in the report is typed by hand. `make_report_inputs.py` turns the files under `results/` into LaTeX macros and tables, and it checks the report's qualitative sentences against the numbers (for example "the difference is not resolved"): it exits with an error when one of them stops being true.

### Size and speed

One thread of a laptop (Apple M4) with nothing else running, scikit-image features and scikit-learn models, one Navcam frame (64 patches) at a time; the fastest of three passes. Recall is the cross-validated hazard recall at 10% flagged.

| Model | Features used | Size | Feature extraction | Prediction | Total per frame | Recall |
|---|---|---|---|---|---|---|
| Logistic regression | 42 | 1.0 kB | 83.6 ms | 0.10 ms | 83.7 ms | 71% |
| ... without gradient features | 38 | 0.9 kB | 40.0 ms | 0.11 ms | 40.1 ms | 71% |
| ... histogram, moments, co-occurrence only | 28 | 0.7 kB | 11.7 ms | 0.10 ms | 11.8 ms | 67% |
| Random forest | 42 | 221 MB | 83.6 ms | 13.0 ms | 96.5 ms | 74% |
| Compact forest | 42 | 4.1 MB | 83.6 ms | 2.0 ms | 85.5 ms | 72% |

- **The features are the cost, not the classifier.** Feature extraction is 99.9% of the time logistic regression needs for a frame.
- **Half of that cost buys almost nothing.** The gradient and edge features take 51% of the extraction time; without them recall at 10% flagged changes by -0.2 points [-0.6, +0.5] and AUPRC by -0.007 [-0.011, -0.002].
- **A 7 times faster variant costs 3.6 points.** The three cheapest feature groups alone run in 12 ms per frame, for -3.6 points of recall at 10% flagged [-5.6, -1.1] and -0.061 AUPRC [-0.103, -0.026].

These timings rank the models on one machine and one implementation. They do not predict a RAD750.

## Status: final: the CNN, the expert test sets, the report

```bash
python scripts/train_cnn.py --protocol cv       # also --protocol split and --protocol forward; about 10 minutes per training
python scripts/compare_models.py rf cnn --out results/cnn
python scripts/benchmark_cnn.py                 # parameters, multiply-accumulates, single-thread latency
python scripts/run_cnn_sensitivity.py           # the 10% / 20% / 30% hazard rule: 15 trainings
python scripts/run_hyperparameters.py           # one setting of each model changed at a time: 13 variants, same cross-validation
python scripts/evaluate_test.py                 # the one evaluation on the expert test sets; refuses to run twice
```

`src/cnn.py` is a compact CNN on raw pixels behind the same `fit` / `predict_proba` interface as the classical models, so it goes through the same folds, transferred thresholds, bootstrap and paired comparisons. It needs PyTorch (`pip install torch`) and the pixel file `artifacts/cache/pixels.npy` (9.9 GB, written once by the first run).

- **Architecture.** Four blocks of 3x3 convolution, batch normalization and ReLU with 32, 64, 128 and 128 channels. The first convolution has stride 2 and each later block starts with 2x2 max pooling; then a global average and one linear layer. 241,124 parameters, 241,828 stored numbers with the batch-normalization statistics (967 kB), 48.4 million multiply-accumulates per patch.
- **Training.** From scratch for 8 epochs: AdamW (weight decay 1e-4) with a one-cycle learning rate that peaks at 2e-3, batches of 256, each batch mirrored left to right with probability one half. Hazard patches are drawn 5 times as often as the others, and the loss weights each class by the inverse square root of its frequency under that sampling. A network is fitted on every hazard patch and at most 20 other patches per image (about 240,000 patches per fold) and scored on all patches of its held-out fold. This is the first configuration trained in full. It was not tuned; the hyperparameter study (`make hyperparameters`, results in `results/README.md`) changes its width; the variant with a lower learning rate is in the grid but was not run to the end, so its result is not in git.

### Results with all three models

Cross-validated over 591,209 patches; 95% intervals in brackets. Latency is one 64-patch frame on one laptop core.

| Model | AUPRC | Hazard recall at 5% flagged | at 10% | at 20% | Flagged to catch 95% | Size | Latency |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.194 [0.132, 0.269] | 56% [49, 64] | 71% [64, 78] | 84% [79, 89] | 42% [32, 48] | 1.0 kB | 83.7 ms |
| Random forest | 0.203 [0.152, 0.291] | 58% [52, 65] | 74% [68, 79] | 86% [82, 90] | 41% [33, 48] | 221 MB | 96.5 ms |
| CNN | 0.356 [0.282, 0.441] | 70% [63, 77] | 81% [75, 87] | 91% [86, 94] | 31% [22, 41] | 0.97 MB | 89.5 ms |

- **Pooled over the mission, the CNN ranks hazard patches best at every alert budget.** On the same resampled windows it is ahead of the forest by 7.8 points of recall at 10% flagged [+5.7, +10.0] and by 0.152 AUPRC [+0.117, +0.181]; against either classical model its lead is resolved in AUPRC and at 5%, 10% and 20% flagged.
- **95% recall gets cheaper, not cheap.** The CNN flags 31% of the patches where the classical models flag about 41%. On paired replicates with thresholds tuned on the pooled scores it flags 10.3 points fewer than the forest (-10.3 [-15.2, -3.9]). Of the patches it flags, 3.4% are hazard.
- **It has weak stretches too.** Of the 29 windows with at least 40 hazard patches the CNN is below 90% recall in 4, and its worst window reaches 74%. Its transferred threshold lands between 87% and 98% recall from fold to fold.
- **On the latest fifth of the mission the CNN has no lead in recall.** Forward in time it catches 83% of the hazard patches of windows 32 to 39 against the 95% target, as short of it as the forest. With 10% of those patches flagged it catches 67% forward and 72% under cross-validation, against 72% and 72% for logistic regression; it keeps the highest AUPRC there (0.153 forward, against 0.098 and 0.109). To reach 95% recall on that stretch it would have to flag 65% of the patches against 34% for logistic regression (forward, thresholds tuned on those windows). Its worst window, 34, holds 505 of the 717 hazard patches of that stretch.
- **The hazard rule does not change the picture.** Trained and scored under the 10%, 20% and 30% rule, the CNN's recall at 10% flagged is 80%, 81% and 83%, its AUPRC 0.343, 0.356 and 0.357, and it has to flag 35%, 31% and 29% of the patches for 95% recall. Scored against the 20% labels, the rule used for training moves its recall at 10% flagged by 0.8 points. Under every rule it stays ahead of the forest, and the forest ahead of logistic regression, in recall at 10% flagged. The grid's cell at the 20% rule reproduces the main run digit for digit, so a refit with the same seed gives the same network on this machine (`results/sensitivity/cnn__sensitivity.json`).
- **One training run per fold.** The intervals resample windows with the fitted networks held fixed, so they leave out the variation between training runs. A second training on the validation split with another seed gives AUPRC 0.272 instead of 0.277 and 88% instead of 87% recall at 10% flagged (`results/ablations/cnn-seed1__split.json`). That is little next to the CNN's lead there (the forest: 0.138 and 77%), but it is one repetition.
- **On a laptop core, extracting the handcrafted features takes as long as running the CNN.** One forward pass per frame takes 89.5 ms on one core, against 83.6 ms for extracting the 42 handcrafted features. This compares implementations as much as models: PyTorch's convolutions are heavily optimized and the feature code is not. Without its gradient features logistic regression keeps its recall at 40.1 ms, less than half the CNN's time, and on the three cheapest feature groups it is about 7.6 times faster than the CNN at 67% recall instead of 71%. What a flight computer would pay is the operation count, 3.1 billion multiply-accumulates per frame for the CNN (about 15 s at 200 MHz and one operation per clock cycle). We did not count the operations of the handcrafted features, so equal laptop latency is not equal cost on a flight processor.

### The expert test sets, once

One evaluation, on Dec 16, 2026, after every other result but the hyperparameter study was in git. Each model was refitted on all 591,209 training and validation patches (the CNN on 299,180 of them, under its per-image cap) and scored at the threshold its cross-validation had fixed for 95% recall. Accuracy and the recall of safe and caution patches are at the default decision; hazard is the number of hazard patches caught at the threshold, and flagged the share of all patches flagged at it.

| Model | Curiosity: accuracy | safe | caution | hazard caught | flagged | MER: accuracy | safe | caution | hazard caught | flagged |
|---|---|---|---|---|---|---|---|---|---|---|
| Logistic regression | 86% | 86% | 87% | 7 of 7 | 17% | 70% | 61% | 78% | 2 of 37 | 12% |
| Random forest | 94% | 91% | 96% | 7 of 7 | 20% | 73% | 55% | 87% | 34 of 37 | 40% |
| CNN | 97% | 96% | 97% | 7 of 7 | 14% | 84% | 83% | 86% | 31 of 37 | 32% |

- **Curiosity (7,162 patches).** The models keep the order cross-validation gave them, and each is more accurate than on the crowd-labeled held-out patches (78%, 89% and 91% there). Every model catches all 7 hazard patches at its threshold; by the default decision the forest catches 3 and the other two all 7. These are counts, not estimates of recall: the 7 patches are one image, at a rover stop that also has training or validation images.
- **MER (3,458 patches from Spirit and Opportunity).** Every model is less accurate, the CNN losing least, and by the default decision no model labels any of the 37 hazard patches (from 3 images) hazard. Logistic regression's threshold does not carry over: it flags 12% of the patches and catches 2 of the 37. The forest's and the CNN's flag 40% and 32%, about what they flag in cross-validation (41% and 31%), and catch 34 and 31; three images cannot show whether that holds.
- **It is not meant to be repeated.** `scripts/evaluate_test.py` refuses to run while `results/test/` holds a result, and the scores of every test patch are stored next to the results (`results/test/*__test.npz`), so a later question can be answered without scoring the test sets again. Do not pass `--overwrite` or another `--out`.

Read [`results/README.md`](results/README.md) for every table and figure, and [`report/main.pdf`](report/main.pdf) for the report.

### Running or changing the CNN

- **The result is named `cnn`.** That name is what puts it into the tables. Experiments get a `--tag` and their own `--out`; a run whose settings differ from an existing result of the same name is refused before anything is trained, unless `--overwrite` is given.
- **Regenerate, then commit.** After saving a result, run `make_figures.py` and `make_report_inputs.py` and commit what they write (`report/figures/`, `report/generated/`, `results/README.md`) together with the result. The test suite compares the generated files with the results and fails when they are out of step.
- **Memory.** Each fit reads its rows from the memory-mapped pixel file into memory: about 3.9 GB per cross-validation fit with the per-image cap, 4.9 GB for the final fit on all training and validation patches.
- **macOS.** Anaconda's scikit-learn and the PyTorch wheel each bring their own OpenMP runtime, and a multi-threaded PyTorch CPU operation then crashes the interpreter. `cnn.keep_cpu_safe` limits PyTorch to one CPU thread when both are loaded. Training on the GPU is not affected.
- **Any other model** with `fit(X, y)`, `predict_proba(X)` and `classes_` goes through the same protocols: `classical.run_cv(Model, X, index, name=..., fit_positions=...)`, where `X` is any array aligned with the index.

`notebooks/quickstart.ipynb` walks through loading the data, looking at patches and a quick baseline, on Colab or a laptop.

## Reproducing everything

`make help` lists one target per step. From a fresh clone:

```bash
pip install -r requirements.txt
make test          # the test suite, on a synthetic mini-dataset; no download needed
make data          # 5.6 GB slice of AI4Mars, about 10 minutes
make all           # dataset, audit, classical models, variants, sensitivity, timing, figures, report: about an hour on 10 cores
make cnn           # the CNN: validation split, cross-validation, forward check, a second seed, comparisons, timing (8 trainings)
make cnn-sensitivity   # the CNN under the 10% / 20% / 30% hazard rule (15 trainings)
make hyperparameters   # one setting of each model changed at a time (11 classical variants, 10 CNN trainings)
make figures report    # again after any of the three targets above: figures, tables and PDF from the new results
```

- `make all` leaves the CNN out, because it needs PyTorch and a GPU to finish in reasonable time; its results are in git, so figures and report build without it. `make test-set` is the one evaluation on the expert test sets. Its results go into git, and it refuses to run a second time.

- `make hyperparameters` skips every variant whose result file is in `results/hyperparameters/`, and ours are in git: on a clone it trains only what is missing there (the CNN's lower learning rate). To run the whole study again, delete the folder first (`rm -r results/hyperparameters`; `git checkout results/hyperparameters` brings ours back), then `make hyperparameters && make report`.
- `make` calls `python3`; pass `PY=python` where the interpreter has that name. The data folder is `$TERRASAFE_DATA` if set, else `ai4mars_data/`.
- `make report` compiles the PDF with tectonic (`brew install tectonic`, or `conda install -c conda-forge tectonic`). Any LaTeX does, run twice so that the cross-references resolve: `cd report && pdflatex main.tex && pdflatex main.tex`.
- On Windows the Makefile needs Git Bash or WSL; the python commands it runs work anywhere.
- Rerunning a model on another machine rewrites its result files with that machine's numbers (timings at least). To try something without touching the committed results, give the run a `--tag` and `--out` of its own.
- `make all` times the classical models on your machine, and `make report` then checks the sentences of the report against the new numbers. It stops with `NO LONGER HOLDS` (exit status 2) when one of them is not true on your hardware, for example that the CNN takes about as long per frame as extracting the features (the CNN's timing in git is from an Apple M4). The numbers and tables are written before that check. To build the PDF with our timings: `git checkout results/compute results/recall_vs_compute.csv && make report`. To build it with yours: `python3 scripts/make_report_inputs.py --allow-stale-claims && cd report && tectonic main.tex`.

Everything that takes long is cached or saved: the patch dataset, all results and the reference predictions are in git; features and pixel arrays are cached under `artifacts/cache/` (gitignored).

## Repository layout

```
src/patch_extraction.py, sol_split.py   patch rule and time-window split (Week 1)
src/labels.py, patch_index.py           label conventions; the saved patch dataset and how to load it
src/patch_store.py                      pixels and cached features for rows of the patch dataset
src/features.py                         the 42 handcrafted features
src/metrics.py                          evaluation: curves, operating points, intervals, paired comparison
src/classical.py                        logistic regression, random forest, the evaluation protocols
src/cnn.py                              the compact CNN, behind the same fit / predict_proba interface
src/sensitivity.py                      hazard-rule sensitivity
src/figures.py                          one function per figure
scripts/                                command lines for each step (see the Makefile)
tests/                                  tests on a synthetic mini-dataset
artifacts/patch_dataset/                the saved patch dataset (5.6 MB)
results/                                audit tables, model results, held-out predictions, timings; README.md is the generated summary
report/                                 the report, generated numbers and tables, figures
notebooks/quickstart.ipynb              guided tour
```

## Next steps
- [x] Confirm Hazard patch count in the training set — confirmed sufficient (6,471), no action needed
- [x] Pull supplementary Big Rock patches from MER test set and merge into test-set Hazard class: indexed as split `test_mer`, pooled by `expert_test_rows` (evaluated once, on Dec 16, 2026; Curiosity and MER are reported separately)
- [x] Save finalized patch dataset and metadata, with reusable loading: `artifacts/patch_dataset/`, `patch_index.load_index`
- [x] Implement sol-based train/validation split — done, no image shared between the splits (rover-stop overlap at window boundaries: see Data audit)
- [x] Week 2: handcrafted features, logistic regression and random forest with class weighting, evaluation code and protocols
- [x] Week 3 (classical models): hazard-rule sensitivity at 10% / 20% / 30%
- [x] Week 3: CNN, through the same protocols (`classical.run_cv`, `sensitivity.run_sensitivity`): `src/cnn.py`, `results/cnn/`, `results/sensitivity/cnn__sensitivity.json`
- [x] Week 4 (classical models): size and single-thread latency; report structure, methods, limitations; figure templates
- [x] CNN efficiency (parameters, multiply-accumulates, latency measured the same way): `results/compute/cnn.json`
- [x] Evaluate once on the expert test set: Curiosity and MER hazard results separately, as counts: done on Dec 16, 2026, `results/test/`
- [x] Report: CNN sections, final numbers, conclusion: `report/main.pdf`
- [x] Effect of the hyperparameters, under the same cross-validation: `scripts/run_hyperparameters.py`, `results/hyperparameters/` (12 of the grid's 13 variants: the penalty of logistic regression; trees, leaf size and depth of the forest; the width of the CNN. Not run to the end: the CNN's lower learning rate)
