# TerraSafe

**Lightweight hazard classification for Mars rovers.**

Mars rovers judge terrain by geometry: stereo cameras find slopes and obstacles, and the onboard software does not ask what the ground is made of. TerraSafe asks how much of that gap a model small enough for a rover computer can close. It labels 128×128 patches of Curiosity Navcam images from NASA's AI4Mars dataset as **safe**, **caution** or **hazard**, and compares logistic regression and a random forest on 42 handcrafted features with a compact CNN on raw pixels. The metric is hazard recall, not accuracy: a model that is 97% accurate but misses a quarter of the big rocks is worse for a rover than a less accurate one that misses almost none.

[**Report (PDF)**](report/main.pdf) · [**All results**](results/README.md) · [**Quickstart notebook**](notebooks/quickstart.ipynb) · [**Project log**](PROJECT_LOG.md)

CS6140 final project · Darshan Ravindra Konnur, Tanushree Thakkar

<p align="center">
  <img src="report/figures/patch_gallery.png" width="860" alt="Eighteen 128 by 128 Navcam patches in three rows: safe, caution and hazard">
</p>
<p align="center"><em>Navcam patches by risk level. A patch is a hazard when at least 20% of its labeled pixels are big rock.</em></p>

**Jump to:** [Results at a glance](#results-at-a-glance) · [What we found](#what-we-found) · [Quickstart](#quickstart) · [How it works](#how-it-works) · [Results in detail](#results-in-detail) · [Hyperparameters](#hyperparameters) · [Test sets](#the-expert-test-sets-once) · [Limitations](#limitations) · [Reproducing everything](#reproducing-everything) · [Repository layout](#repository-layout)

## Results at a glance

Blocked 5-fold cross-validation over mission time: 591,209 patches, 6,471 of them hazard (1.09%). The images are cut into 40 windows of consecutive mission time, and every patch is scored by a model that never saw its window. A patch is *flagged* when its hazard score reaches the threshold in use. AUPRC is the area under the precision-recall curve of that score (a random score: about 0.011). Brackets are 95% intervals from resampling whole windows. Bold marks a lead over both other models that is *resolved*: on the same resampled windows, the 95% interval of the difference excludes zero. In the flagged row that difference is the one at thresholds tuned on the scored patches (CNN minus forest -10.3 points [-15.2, -3.9], CNN minus logistic regression -10.4 [-15.8, -3.4]).

| | Logistic regression | Random forest | CNN |
|---|---|---|---|
| Input | 42 handcrafted features | 42 handcrafted features | raw pixels |
| Hazard recall with 10% of the patches flagged | 71%&nbsp;[64,&nbsp;78] | 74%&nbsp;[68,&nbsp;79] | **81%&nbsp;[75,&nbsp;87]** |
| Patches flagged to catch 95% of the hazard patches | 42%&nbsp;[32,&nbsp;48] | 41%&nbsp;[33,&nbsp;48] | **31%&nbsp;[22,&nbsp;41]** |
| AUPRC | 0.194 | 0.203 | **0.356** |
| Model size | 1.0&nbsp;kB | 221&nbsp;MB | 0.97&nbsp;MB |
| Latency per 64-patch frame, one laptop core | 83.7&nbsp;ms | 96.5&nbsp;ms | 89.5&nbsp;ms |
| Expert test set (Curiosity), accuracy over the three risk levels | 86% | 94% | 97% |

<p align="center">
  <img src="report/figures/hazard_pr_cv5.png" width="760" alt="Precision-recall curves for hazard patches: the CNN's curve lies above those of logistic regression and the random forest">
</p>

## What we found

- **Pooled over the mission, learning the features pays off.** A CNN with 241,124 parameters catches 81% of the hazard patches when 10% of all patches may be flagged, against 74% for the forest and 71% for logistic regression. On the same resampled windows it is ahead of the forest by 7.8 points [+5.7, +10.0], and its lead over either classical model is resolved in AUPRC and whether 5%, 10% or 20% of the patches may be flagged.
- **No model is a safety filter.** Catching 95% of the hazard patches means flagging about four patches in ten with the classical models and about three with the CNN, and only 2.5% to 3.4% of the flagged patches are hazard patches. Even then recall is not uniform: of the 29 windows with at least 40 hazard patches, it falls below 90% in 5 (logistic regression), 4 (forest) and 4 (CNN).
- **On the latest fifth of the mission the CNN has no lead in recall.** Trained on earlier windows only, it catches 83% of the hazard patches there against a target of 95%; the forest catches 84% and logistic regression 91%. This rests on 717 hazard patches, 505 of them in one window, so it comes without an interval.
- **For the classical models the features are the cost, not the classifier.** Feature extraction is 99.9% of the time logistic regression needs for a frame, and half of that time goes to gradient features that buy almost nothing. On a laptop core the CNN takes about as long per frame (89.5 ms) as extracting the handcrafted features (83.6 ms).
- **The expert test set cannot measure hazard recall.** The Curiosity test set holds 7 hazard patches, all from one image. So recall is estimated by cross-validation over mission time, and the two expert test sets (Curiosity, and Spirit and Opportunity) were each evaluated exactly once, for what they can measure.
- **No hyperparameter we changed puts a classical model ahead of the CNN.** Thirteen variants, one setting changed at a time under the same cross-validation: both CNN variants (half the width, a quarter of the learning rate) stay at 80% recall at 10% flagged, above every classical variant (74% at best).

What a model of this size offers a planner is a ranking of where to look, not a decision about where to drive.

## Quickstart

```bash
git clone https://github.com/Tani005/terrasafe.git && cd terrasafe
python3 -m pip install -r requirements.txt   # Python 3.9 or newer
make test      # 415 tests on a synthetic mini-dataset, about 20 s; no download
make report    # numbers, tables and report/main.pdf from the results in git (needs tectonic)
# optional, 5.6 GB, for the notebook and for retraining (not for the steps above): make data
```

- **Just looking?** [`results/README.md`](results/README.md) has every table and figure, and [`report/main.pdf`](report/main.pdf) is the report (9 pages and references). All results, the saved patch dataset and the held-out predictions of the three reference models are in git, so the tables and the report rebuild without any training.
- **Want to poke at the data?** [`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) loads the patch dataset, shows patches and fits a quick baseline, on Colab or a laptop. On its first run it downloads the 5.6 GB of data (about 10 minutes).
- **Want everything from scratch?** See [Reproducing everything](#reproducing-everything).

The saved patch dataset loads in well under a second, without the download:

```python
import sys; sys.path.insert(0, "src")
from patch_index import load_index, relabel

index, images, manifest = load_index("artifacts/patch_dataset")   # one row per patch, 601,829 rows
train = index[index.split == "train"]
y_at_30 = relabel(index, 0.30)        # risk levels (0 safe, 1 caution, 2 hazard) under a 30% rule
```

## How it works

```mermaid
flowchart LR
    A["AI4Mars v0.6<br/>Curiosity Navcam<br/>16,064 labeled images"] --> B["128×128 patches<br/>safe / caution / hazard<br/>591,209 kept"]
    B --> C["40 windows of mission time<br/>5 blocked folds"]
    C --> D["42 handcrafted features"]
    C --> E["raw pixels"]
    D --> F["Logistic regression"]
    D --> G["Random forest"]
    E --> H["Compact CNN<br/>241,124 parameters"]
    F --> I["Hazard recall at fixed alert budgets,<br/>95% threshold from the other folds,<br/>paired bootstrap over windows"]
    G --> I
    H --> I
    I --> J["Expert test sets<br/>evaluated once"]
```

- **Data.** NASA JPL's AI4Mars dataset, v0.6 (Zenodo). Training and validation use the Curiosity Navcam subset only: 16,064 crowd-labeled images. There are two expert-labeled test sets, both in the strictest merge (`min3-100agree`): 322 Curiosity Navcam images, and 204 images from Spirit and Opportunity (MER), other rovers and cameras, used only to check transfer.
- **Labels.** Non-overlapping 128×128 patches. A patch is dropped when less than half of its pixels are labeled. It is a **hazard** when at least 20% of its labeled pixels are big rock; otherwise its most common terrain class decides: soil is **safe**, sand and bedrock are **caution**.

  | Split | Safe | Caution | Hazard |
  |---|---|---|---|
  | Train (12,852 images) | 162,496 | 299,823 | 5,778 |
  | Validation (3,212 images) | 55,872 | 66,547 | 693 |
  | Expert test, Curiosity (322 images) | 3,770 | 3,385 | 7 |
  | Expert test, MER (204 images) | 1,473 | 1,948 | 37 |

- **Split over mission time.** Images are sorted by spacecraft clock and cut into 40 windows; whole windows go to training or validation, so no image and no stereo pair is split. The windows are cut by image count, not at pauses: 92 of the 3,212 validation images (2.9%) were taken at a rover stop that also supplied training images. Under cross-validation, leaving out the 25,707 patches taken at a stop their model also trained on lowers recall at the 95% threshold by 0.1 to 0.2 points (94.9% to 94.8%, 94.7% to 94.6%, 94.5% to 94.3%; see [`results/README.md`](results/README.md)). The same windows form 5 folds for cross-validation, with fold 0 equal to the validation split.
- **Models.** Logistic regression (256 stored numbers) and a random forest (300 trees) on 42 handcrafted features (`src/classical.py`, `src/features.py`): intensity histogram and moments, Sobel and Canny statistics, local binary patterns, co-occurrence properties. The deep network is a compact CNN (`src/cnn.py`, trained by `scripts/train_cnn.py`): four blocks of 3×3 convolution, batch normalization and ReLU with 32, 64, 128 and 128 channels, then a global average and one linear layer; it trains from scratch for 8 epochs.
- **Scoring.** Hazard is the positive class. Models are compared on hazard recall at a fixed *alert budget* (the highest-scoring 5%, 10% or 20% of the held-out patches are flagged, pooled over the folds) and on the share of patches that must be flagged to catch 95% of the hazard patches. The 95% threshold of a fold is chosen on the other four folds, so its recall can land above or below the target. Intervals come from resampling whole windows, and two models are compared on the same resampled windows.
- **No number in the report is typed by hand.** `scripts/make_report_inputs.py` turns the files under `results/` into the report's numbers and tables and into `results/README.md`, and it checks the report's qualitative sentences against the numbers: it exits with an error when one of them stops being true. The test suite fails when generated files and results are out of step. The numbers on this page are copied from `results/README.md` and the report.

## Results in detail

Everything below is cross-validated unless it says otherwise. The full tables, with every interval and figure, are in [`results/README.md`](results/README.md).

### The three models

| Model | AUPRC | Hazard recall at 5% flagged | at 10% | at 20% | Flagged to catch 95% |
|---|---|---|---|---|---|
| Logistic regression | 0.194&nbsp;[0.132,&nbsp;0.269] | 56%&nbsp;[49,&nbsp;64] | 71%&nbsp;[64,&nbsp;78] | 84%&nbsp;[79,&nbsp;89] | 42%&nbsp;[32,&nbsp;48] |
| Random forest | 0.203&nbsp;[0.152,&nbsp;0.291] | 58%&nbsp;[52,&nbsp;65] | 74%&nbsp;[68,&nbsp;79] | 86%&nbsp;[82,&nbsp;90] | 41%&nbsp;[33,&nbsp;48] |
| CNN | 0.356&nbsp;[0.282,&nbsp;0.441] | 70%&nbsp;[63,&nbsp;77] | 81%&nbsp;[75,&nbsp;87] | 91%&nbsp;[86,&nbsp;94] | 31%&nbsp;[22,&nbsp;41] |

The forest is ahead of logistic regression by 2.9 points of recall at 10% flagged [+0.9, +5.1], and that lead is resolved at this budget only. The CNN is ahead of the forest by 7.8 points [+5.7, +10.0] and by 0.152 AUPRC [+0.117, +0.181].

### Recall over the mission

<p align="center">
  <img src="report/figures/window_recall_cv5.png" width="860" alt="Share of patches flagged in each of the 40 time windows, and hazard recall in the 29 windows with at least 40 hazard patches, for the three models at their 95% thresholds">
</p>

At the threshold set for 95% recall, the pooled recall comes out close to the target, and window by window it does not. The worst window with at least 40 hazard patches reaches 64% for logistic regression and 74% for the forest and for the CNN, and for logistic regression the share of patches flagged ranges from 3% to 84% across the 40 windows. Fitted on the earliest 24 windows, with the threshold taken from the next 8, the models catch 91% (logistic regression), 84% (forest) and 83% (CNN) of the hazard patches of the latest 8 windows, against the target of 95%. Most of that shortfall belongs to this stretch of terrain: under cross-validation, the thresholds taken from the other folds catch 85%, 85% and 77% there, while flagging fewer of its patches (20%, 26% and 16%, against 27%, 29% and 26% in the forward check).

### Size and speed

<p align="center">
  <img src="report/figures/recall_vs_compute.png" width="760" alt="Hazard recall at 10 percent flagged against latency per frame and against model size, for six models">
</p>

One thread of a laptop (Apple M4), one Navcam frame of 64 patches at a time.

| Model | Size | Feature extraction | Prediction | Total per frame | Recall at 10% flagged |
|---|---|---|---|---|---|
| Logistic regression | 1.0&nbsp;kB | 83.6&nbsp;ms | 0.10&nbsp;ms | 83.7&nbsp;ms | 71% |
| ... without gradient features | 0.9&nbsp;kB | 40.0&nbsp;ms | 0.11&nbsp;ms | 40.1&nbsp;ms | 71% |
| ... histogram, moments, co-occurrence only | 0.7&nbsp;kB | 11.7&nbsp;ms | 0.10&nbsp;ms | 11.8&nbsp;ms | 67% |
| Random forest | 221&nbsp;MB | 83.6&nbsp;ms | 13.0&nbsp;ms | 96.5&nbsp;ms | 74% |
| Compact forest | 4.1&nbsp;MB | 83.6&nbsp;ms | 2.0&nbsp;ms | 85.5&nbsp;ms | 72% |
| CNN | 0.97&nbsp;MB | none | 89.5&nbsp;ms | 89.5&nbsp;ms | 81% |

The forest as fitted is 221 MB, most of the 256 MB of a RAD750 flight computer; a compact forest (100 trees, depth at most 12, at least 50 patches per leaf) is 4.1 MB. The CNN needs 48.4 million multiply-accumulates per patch, 3.1 billion per frame: about 15 s at 200 MHz and one operation per clock cycle. These timings rank the models on one machine and one implementation. They do not predict flight hardware.

### The hazard rule

The 20% rule is a choice, so every model went through the cross-validation again with labels made under a 10% and a 30% rule. The rule used for training hardly matters. A stricter rule is an easier task: trained and scored under the 10%, 20% and 30% rule, recall at 10% flagged is 68%, 71% and 73% for logistic regression, 71%, 74% and 75% for the forest and 80%, 81% and 83% for the CNN. The order of the models in recall at 10% flagged is the same under every rule.

### Hyperparameters

One setting of one model changed at a time, under the same cross-validation. Each variant is compared with its reference (C = 1; 300 trees, at least 5 patches per leaf, no depth limit; the CNN as described above) on the same resampled windows. `scripts/run_hyperparameters.py` runs it (`make hyperparameters`); the result files are in `results/hyperparameters/`, and the full table with AUPRC and model sizes is in [`results/README.md`](results/README.md#hyperparameters).

| Model | Settings changed | What happens to recall at 10% flagged |
|---|---|---|
| Logistic regression | inverse penalty C from 0.001 to 100 | moves by at most 0.6 points, never resolvably |
| Random forest | 100 trees; at least 20, 50 or 200 patches per leaf; depth at most 12 or 20 | falls with 100 trees (-1.0 points [-1.6, -0.3]) and with depth at most 12 (-2.4 [-4.4, -0.6]); no resolved change with depth at most 20 or with larger leaves |
| CNN | half the channels (a quarter of the parameters); a quarter of the learning rate (0.0005) | half the channels: -0.9 points [-2.1, -0.0], an interval that ends just below zero, on a side that depends on the bootstrap seed. Learning rate: -1.0 [-2.5, +0.1], not resolved. Both lose AUPRC, clearly resolved: -0.036 [-0.045, -0.026] and -0.031 [-0.037, -0.021] |

With 100 trees the forest also has to flag 46% instead of 41% of the patches to catch 95% of the hazard patches. No setting changes the order of the models in recall: both CNN variants reach 80%, the best classical variant 74%. In AUPRC three forest variants (at least 200 patches per leaf, depth at most 12 and 20) fall below logistic regression's 0.194. The study ran after the test evaluation and chose nothing; no other number here depends on it.

### The expert test sets, once

Each model was refitted on the training and validation patches (logistic regression and the forest on all 591,209, the CNN on 299,180 of them, under its cap of 20 non-hazard patches per image) and scored once, on Dec 16, 2026. Accuracy is at the default decision, where each patch gets its most probable risk level; hazard caught and flagged are at the threshold that each model's cross-validation had fixed for 95% recall.

| Model | Curiosity: accuracy | hazard caught | flagged | MER: accuracy | hazard caught | flagged |
|---|---|---|---|---|---|---|
| Logistic regression | 86% | 7 of 7 | 17% | 70% | 2 of 37 | 12% |
| Random forest | 94% | 7 of 7 | 20% | 73% | 34 of 37 | 40% |
| CNN | 97% | 7 of 7 | 14% | 84% | 31 of 37 | 32% |

The hazard columns are counts, not estimates of recall: the 7 Curiosity patches are one image, and the 37 MER patches come from three. By the default decision no model finds any of the 37 MER hazard patches; on Curiosity logistic regression and the CNN find all 7 and the forest 3. `scripts/evaluate_test.py` does not score again any model whose result is in `results/test/`, and with the three results there it refuses to run; the score of every test patch is stored next to the results, so a later question can be answered without scoring the test sets again. Please do not pass `--overwrite` or another `--out`.

## Limitations

- **Hazard recall is measured on crowd labels.** We cannot say how much of the measured error is label noise.
- **A patch is not a rock.** 2,989 patches contain big-rock pixels but stay below the 20% rule, and a rock on a patch border is split between patches, so patch-level recall is not the fraction of rocks detected.
- **Unlabeled terrain is never scored.** Patches that are less than half labeled are dropped, and they include the places where the volunteers disagreed.
- **One training per configuration.** The intervals resample time windows with the fitted models held fixed, so they leave out the variation between training runs.
- **A coarse hyperparameter study.** One setting at a time around an untuned reference; combinations of settings other than the compact forest, longer training and deeper networks are untried.
- **One rover, one camera, one site.** All training data are Curiosity Navcam images from Gale crater.
- **The test images are not unseen scenes.** No test image was taken within an hour of a training or validation image, but 171 of the 322 Curiosity test images (53%) were taken at a rover stop that also has training or validation images, among them the one image with all 7 hazard patches.
- **Compute numbers are proxies.** Laptop latency compares implementations as much as models, and the operation count covers the CNN only. Neither is flight qualification.

## Reproducing everything

`make help` lists one target per step. After the Quickstart:

```bash
make data          # 5.6 GB slice of AI4Mars, about 10 minutes
make all           # everything classical, the figures and the report: about an hour on 10 cores
make cnn           # the CNN: 8 trainings (split, 5 folds, forward check, a second seed), timing
make cnn-sensitivity   # the CNN under the 10% / 20% / 30% hazard rule (15 trainings)
make hyperparameters   # one setting changed at a time: 11 classical variants, 10 CNN trainings
make figures report    # again after any of the three targets above
```

`make all` runs, in order: the patch dataset, the audit, the classical models under the three protocols, their variants, the hazard-rule sensitivity, the timing, the figures and the report.

Everything that takes long is cached or saved: the patch dataset, all results and the held-out predictions of the three models are in git; features and pixel arrays are cached under `artifacts/cache/` (gitignored).

<details>
<summary><b>Notes on rebuilding</b> (the data, the CNN, the test sets, other machines, LaTeX)</summary>

- `make data` runs `scripts/fetch_msl_ncam.py`, which reads the table of contents of the 16.2 GB Zenodo archive and downloads only the byte ranges that hold the files we use: about 6.0 GB transferred for 5.6 GB on disk (Curiosity Navcam labels, the images that have a label, the MER test set). Every file is checked against the CRC stored in the archive, a second run resumes where the first stopped, and `--verify` re-checks the files already on disk. `--what labels` fetches the label masks alone (86 MB to download, 116 MB on disk); that is enough to rebuild the patch dataset and run the audit, and only features, pixels and the patch gallery need the images. Data lands in `ai4mars_data/` (gitignored). To keep it somewhere else, set `TERRASAFE_DATA` before `make data`; the other make targets and scripts read the same variable (`--dest` on its own moves only the download).
- `make all` leaves the CNN out, because it needs PyTorch and a GPU to finish in reasonable time; its results are in git, so figures and report build without it. `make test-set` is the one evaluation on the expert test sets. Its results go into git, and it refuses to run a second time.
- The CNN needs PyTorch, which `requirements.txt` already installs, and the pixel file `artifacts/cache/pixels.npy` (9.9 GB, written once by the first run). One training takes about 10 minutes.
- `make hyperparameters` skips every variant whose result file is in `results/hyperparameters/`, and all 13 of ours are in git, so on a clone it trains nothing. To run the whole study again, delete the folder first (`rm -r results/hyperparameters`; `git checkout results/hyperparameters` brings ours back), then `make hyperparameters && make report`.
- `make` calls `python3`; pass `PY=python` where the interpreter has that name. The data folder is `$TERRASAFE_DATA` if set, else `ai4mars_data/`.
- `make report` compiles the PDF with tectonic (`brew install tectonic`, or `conda install -c conda-forge tectonic`). Any LaTeX does, run twice so that the cross-references resolve: `cd report && pdflatex main.tex && pdflatex main.tex`.
- On Windows the Makefile needs Git Bash or WSL; the python commands it runs work anywhere (the tests: `python -m pytest tests -q`).
- Rerunning a model on another machine rewrites its result files with that machine's numbers (timings at least). To try something without touching the committed results, give the run a `--tag` and `--out` of its own.
- `make all` times the classical models on your machine, and `make report` then checks the sentences of the report against the new numbers. It stops with `NO LONGER HOLDS` (exit status 2) when one of them is not true on your hardware, for example that the CNN takes about as long per frame as extracting the features (the CNN's timing in git is from an Apple M4). The numbers and tables are written before that check. To build the PDF with our timings: `git checkout results/compute results/recall_vs_compute.csv && make report`. To build it with yours: `python3 scripts/make_report_inputs.py --allow-stale-claims && cd report && tectonic main.tex`.
- Any other model with `fit(X, y)`, `predict_proba(X)` and `classes_` goes through the same protocols: `classical.run_cv(Model, X, index, name=..., fit_positions=...)`, where `X` is any array aligned with the index.

</details>

## Repository layout

```
src/patch_extraction.py, sol_split.py   patch rule and time-window split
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
results/                                audit tables, model results, held-out predictions, timings
results/README.md                       every table and figure, generated from the result files
report/                                 the report, generated numbers and tables, figures
notebooks/quickstart.ipynb              guided tour
PROJECT_LOG.md                          the week-by-week log: decisions, bugs found, the data audit
```

## Project log and data

- [`PROJECT_LOG.md`](PROJECT_LOG.md) is the week-by-week log of the project: the dataset decisions, the data audit, and what each week found.
- Data: R. M. Swan et al., *AI4MARS: A dataset for terrain-aware autonomous driving on Mars*, CVPR Workshops 2021; NASA Jet Propulsion Laboratory, AI4Mars v0.6, Zenodo, doi:10.5281/zenodo.15995036. Rover images courtesy NASA/JPL-Caltech.
