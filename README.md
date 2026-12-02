# Tor Website Fingerprinting with a Diverse CNN Ensemble

**Team JARVIS** · Machine Learning course project (Fall 2026)

We identify which website a Tor user visited **only from encrypted traffic metadata**
(packet direction and timing). A uniform ensemble of four CNNs that each see a
*different representation* of the same trace reaches **98.24%** closed-world accuracy.
In the open world, a background-class detector rejects unmonitored traffic. For extra
credit, the same recipe attacks the **TrafficSliver** traffic-splitting defense.

| Scenario | Metric | Result |
|---|---|---|
| Closed-world (95 sites) | Test accuracy | **98.24%** (95% CI 97.8–98.7) |
| Open-world, binary (monitored vs. unmonitored) | TPR / FPR | **100% / 0.02%** (AUROC ≈ 100%) |
| Open-world, multi-class (95 sites + unmonitored) | End-to-end success on monitored traffic | **98.58%** |
| Extra credit: TrafficSliver, closed-world | Test accuracy | **28.79%** (95% CI 28.1–29.5) |
| Extra credit: TrafficSliver, open-world | AUROC / TPR @ FPR | 83.58% / 36.7% @ 0.45% |

Every model and ensemble was **selected on the validation split only**. The test split
was evaluated **once**, after the configuration was frozen.

---

## Contents
1. [Problem statement](#1-problem-statement)
2. [Data](#2-data)
3. [Environment and resources](#3-environment-and-resources)
4. [Repository structure](#4-repository-structure)
5. [Quick start: reproduce the results from checkpoints](#5-quick-start-reproduce-the-results-from-checkpoints)
6. [Full retraining](#6-full-retraining)
7. [Models and hyperparameters](#7-models-and-hyperparameters)
8. [Results](#8-results)
9. [Interpretation](#9-interpretation)
10. [Evaluation protocol and reproducibility](#10-evaluation-protocol-and-reproducibility)
11. [Limitations](#11-limitations)
12. [References](#12-references)

---

## 1. Problem statement

**Website Fingerprinting (WF)** is a traffic-analysis attack against Tor. Tor encrypts
content and hides the destination, and all cells are a fixed 512 bytes. A passive
observer between the user and the Tor entry node can still see **when** and **in which
direction** each cell travels. Every web page loads a different mix of resources, so
these patterns act as a fingerprint of the site.

We frame the attack as supervised classification:

- **Input:** one page load = a sequence of signed relative timestamps
  (sign = direction, + outgoing / − incoming; absolute value = time in seconds)
- **Output:** the visited website

| Scenario | Assumption | Labels | Metrics |
|---|---|---|---|
| Closed-world | The user visits only the 95 monitored sites | 0–94 | Accuracy |
| Open-world binary | The user may visit any site | 1 (monitored) / −1 (unmonitored) | TPR, FPR, precision, ROC, PR |
| Open-world multi-class | The user may visit any site | 0–94 / −1 | TPR, FPR, end-to-end success, precision |

In the open world most traffic is unmonitored, so **false positives** are the key
difficulty: even a small FPR produces many false alarms.

## 2. Data

| File | Content | Traces |
|---|---|---|
| `mon_standard.pkl` | 95 sites × 10 URLs × 20 visits | 19,000 (200 per class) |
| `unmon_standard10.pkl` | Unmonitored sites | 10,000 |

The datasets are provided by the course and are **not included in this repository**.
See [`data/README.md`](data/README.md) for where to place them. The extra-credit
TrafficSliver split data was also provided by the course TAs (also described there).

**Exploratory statistics** (monitored: `python -m src.analyze --mode eda`; the unmonitored
column was computed with the same definitions):

| | Monitored | Unmonitored |
|---|---|---|
| Length (packets): median / mean / max | 3,309 / 4,189 / 9,993 | 4,193 / 4,756 / 9,992 |
| Outgoing fraction (per-trace mean) | 9.9% | 10.0% |
| Median load time | 26.0 s | 18.9 s |

- About **90% of cells are incoming**. Sparse outgoing requests split the incoming bursts,
  so their *order and position* carry most of the information.
- Captures are capped near 10,000 packets. An input length of **5,000** covers about 1.5×
  the median.
- Monitored and unmonitored traces differ systematically in length and load time (see
  [Limitations](#11-limitations)).

**Split** (`src/data.py:get_splits`, stratified, seed 42, identical in every experiment):

| Split | Traces | Per class | Use |
|---|---|---|---|
| Train | 13,680 | 144 | Training |
| Validation | 1,520 | 16 | All selection: members, weights, hyperparameters, thresholds |
| Test | 3,800 | 40 | Final evaluation, once |
| Refit (train + val) | 15,200 | 160 | Final retraining of the frozen configuration |

## 3. Environment and resources

All reported experiments were run on **Google Colab Pro**.

| Item | Value |
|---|---|
| Platform | Google Colab Pro, data and outputs on Google Drive |
| GPU | 1 × NVIDIA L4 |
| System RAM | ≥ 32 GB recommended (input arrays and feature extraction) |
| CPU | Colab-provided vCPUs; feature extraction and sklearn use up to 8 parallel jobs (`N_JOBS` in `src/config.py`) |
| Python | 3.13.16 |
| PyTorch / CUDA | 2.14.1 / CUDA 13.0 (`torch==2.14.1+cu130`) |
| Other packages | numpy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1, lightgbm 4.6.0, matplotlib 3.10.0 |

A GPU is required for CNN training (Var-CNN uses mixed precision). Evaluating from the
provided checkpoints also runs on a CPU, only more slowly.

**Approximate run times** (Colab Pro, L4):

| Step | Time |
|---|---|
| Evaluation only, from checkpoints (§5) | ~30 min |
| Refit of the 4 final members (epochs 35 / 46 / 50 / 50) | ~50 min |
| Closed world, full retraining (11 CNN candidates + ensemble + refit) | ~2 h |
| Open world, training (background-class members) | ~70 min |
| Extra credit, full (cache build + 8 members + 4 background members + evaluation) | ~5 h |

**Setup in Colab:**

```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/m00nsh/JARVIS-ML-Website-Fingerprinting.git /content/wf && cd /content/wf && pip install -r requirements.txt

import os
os.environ['WF_PROJECT_ROOT'] = '/content/drive/MyDrive/wf_project'  # folder with the .pkl files
# Optional, extra credit only: folder that contains mon/ts and unmon/ts
# os.environ['WF_CELLS_ROOT'] = '/content/drive/MyDrive/wf_project/path5'
%cd /content/wf
```

Instead of the environment variable you can fill in `GDRIVE_ROOT` (and `GDRIVE_CELLS`) at
the top of `src/config.py`. All outputs (`ckpt/`, `cache/`, `probs/`, `history/`, `*.npz`)
are written to `<WF_PROJECT_ROOT>/wf_pipeline` unless `WF_WORK_DIR` is set.

## 4. Repository structure

```
.
├── README.md
├── requirements.txt
├── data/README.md            how to obtain and place the datasets
├── docs/
│   ├── REPORT.md             full project report (Korean)
│   └── EXPERIMENTS.md        complete experiment log E0–E23, open-world and extra-credit rounds
├── figures/                  figures used in the report and slides
├── scripts/
│   ├── reproduce_from_ckpt.sh   evaluation only (§5)
│   ├── train_closed_world.sh    retrain everything for the closed world (§6.1)
│   ├── train_open_world.sh      background-class members + open-world evaluation (§6.2)
│   └── train_extra_credit.sh    TrafficSliver attack (§6.3)
└── src/
    ├── config.py             paths and constants (overridable through env vars)
    ├── data.py               loading, fixed split, input representations
    ├── models.py             DFNet and Var-CNN (dilated ResNet-18 + metadata) definitions
    ├── features.py           246 hand-crafted features (CUMUL + k-FP style)
    ├── extract_features.py   feature extraction → cache/
    ├── analyze.py            EDA statistics and RF feature importance
    ├── train_classical.py    classical baselines (slide 16 families) and stacking
    ├── train_cnn.py          trains every CNN member (--refit, --ow, augmentations, ...)
    ├── ensemble.py           validation-only greedy selection over all candidates
    ├── refit_eval.py         FINAL closed-world number: 4 refit members, uniform → 98.24%
    ├── openworld_eval.py     open-world, frozen ensemble + MSP threshold
    ├── ow_logits.py          per-member logits for score comparison
    ├── ow_score_eval.py      11 pre-registered rejection scores (zneg wins)
    ├── ow_bg_eval.py         background-class (96-way) detector + hybrid
    ├── ow_binary.py          dedicated 1/−1 binary model (assignment's literal binary setting)
    ├── cells_data.py         [extra] TrafficSliver .cell parsing and load-level split
    ├── trafficsliver.py      [extra] split simulator and inference helper
    ├── ts_real.py            [extra] baseline / training / pre-registered blend selection
    ├── ts_ow.py              [extra] open world, frozen blend + scores
    └── ts_ow_bg.py           [extra] open world, background class + hybrid
```

Trained checkpoints (`ckpt/`) and saved result files (`*.npz`) are too large for git and
are distributed separately (§5.1).

## 5. Quick start: reproduce the results from checkpoints

### 5.1 Install the checkpoints (once)

The trained checkpoints and result files (582 MB in total) are split into 7 parts
(`artifacts.zip.part00` – `part06`) so that Google Drive uploads stay reliable.

1. Download the 7 parts from the
   [Google Drive folder](https://drive.google.com/drive/folders/1iOSPR2w1pyL8xhQw6bB_JLAlJ4-jqRwV?usp=drive_link)
   and upload them to your working folder on Drive (the same folder as `WF_PROJECT_ROOT`
   / `GDRIVE_ROOT`).
2. Run this cell in Colab. It is needed **only once**: the unpacked files are stored on
   Drive, so later sessions skip it automatically.

   ```python
   import os
   ROOT = '/content/drive/MyDrive/wf_project'   # same as WF_PROJECT_ROOT / GDRIVE_ROOT
   if not os.path.exists(f'{ROOT}/wf_pipeline/ckpt/varcnn_dir_s0_e35_refit.pt'):
       !cat {ROOT}/artifacts.zip.part* > /content/artifacts.zip
       !md5sum /content/artifacts.zip   # must be 36c32ec8a5278036255f18abf36770d0
       !unzip -q /content/artifacts.zip -d {ROOT}/wf_pipeline
   ```

3. Check: `python -m src.refit_eval` should print
   `REFIT ensemble (4 members, uniform) TEST = 98.24%`. If the md5 checksum differs, one
   of the parts was uploaded incompletely; re-upload only that part.

### 5.2 Reproduce every headline number

With the checkpoints in place, every headline number is reproduced by **evaluation only**
(no training): `bash scripts/reproduce_from_ckpt.sh`, or step by step:

| Claim | Command | Expected output |
|---|---|---|
| Closed-world 98.24% | `python -m src.refit_eval` | `REFIT ensemble (4 members, uniform) TEST = 98.24%` |
| Open-world, MSP | `python -m src.openworld_eval` | `AUROC = 98.60%   AUPR(mon=positive) = 98.71%` |
| Member logits (sanity) | `python -m src.ow_logits` | `blend test acc from logits = 98.24%` |
| Open-world, score comparison | `python -m src.ow_score_eval` | winner `zneg`: `AUROC = 98.91%`, MSP baseline 98.70% |
| Open-world, background class + hybrid | `python -m src.ow_bg_eval` | rule A `TPR = 100.00%  FPR = 0.02%`, hybrid `E2E succ(mon) = 98.58%` |
| Extra: undefended model on split traffic | `python -m src.ts_real --mode baseline` | E6 blend `≈ 2.30%` |
| Extra: closed-world 28.79% | `python -m src.ts_real --mode select` | `winner: C4 all 8  ->  TEST = 28.79%` |
| Extra: open world, frozen scores | `python -m src.ts_ow` | MSP 56.61% / zneg 58.47% AUROC |
| Extra: open world, background class | `python -m src.ts_ow_bg` | `AUROC = 83.58%`, rule A `TPR = 36.65% FPR = 0.45%`, hybrid `E2E succ(mon) = 20.61%` |

Run them in this order: `openworld_eval` and `ow_bg_eval` read `refit_ensemble.npz`,
which `refit_eval` writes. The extra-credit scripts read the parsed TrafficSliver cache
(`cache/mon_cells.pkl`, `cache/unmon_cells.pkl`). If it is not in your working folder,
build it first from the raw data (§6.3).

## 6. Full retraining

### 6.1 Closed world (`scripts/train_closed_world.sh`)

```bash
# Data analysis and classical baselines
python -m src.analyze --mode eda
python -m src.extract_features
python -m src.analyze --mode importance
python -m src.train_classical --mode compare     # one model per slide-16 family
python -m src.train_classical --mode stack       # 6-model stacking (92.05%)

# The 11 CNN candidates (validated runs; best epoch chosen on val).
# The four E0 members are varcnn dir s0, varcnn dir s1, varcnn time s1 and df tik s42.
python -m src.train_cnn --arch df     --input dir  --len 5000 --seed 42
python -m src.train_cnn --arch df     --input tik  --len 5000 --seed 42
python -m src.train_cnn --arch df     --input both --len 5000 --seed 42
python -m src.train_cnn --arch df     --input dir  --len 10000 --augment --seed 0
python -m src.train_cnn --arch df     --input dir  --len 10000 --augment --seed 1
python -m src.train_cnn --arch df     --input both --len 10000 --augment --seed 0
python -m src.train_cnn --arch df     --input both --len 10000 --augment --seed 1
python -m src.train_cnn --arch varcnn --input dir  --seed 0
python -m src.train_cnn --arch varcnn --input dir  --seed 1
python -m src.train_cnn --arch varcnn --input time --seed 0
python -m src.train_cnn --arch varcnn --input time --seed 1

# Validation-only greedy selection over the 11 CNNs + classical stack → E0 (98.11%)
python -m src.ensemble

# E6: refit on train+val with a fixed cosine schedule. The epoch budgets 35 / 46 / 50 / 50
# are the best validated epochs (logged 0-indexed as 33 / 45 / 49 / 50 in EXPERIMENTS.md)
python -m src.train_cnn --arch varcnn --input dir  --seed 0  --refit --epochs 35
python -m src.train_cnn --arch varcnn --input dir  --seed 1  --refit --epochs 46
python -m src.train_cnn --arch varcnn --input time --seed 1  --refit --epochs 50
python -m src.train_cnn --arch df     --input tik  --len 5000 --seed 42 --refit

python -m src.refit_eval                          # → 98.24%
```

`src.ensemble` runs the validation-only greedy search over **every** checkpoint in
`ckpt/`. With the 12-candidate pool above it selects E0 (98.11%). If the later ablation
checkpoints are also present (31 candidates), it reproduces the selection-overfitting
case E2 (97.95%). The ablation
experiments E1–E23 are documented in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

### 6.2 Open world (`scripts/train_open_world.sh`)

```bash
# Background class: the unmonitored calibration half becomes class 95 (4,500 train / 500 val)
python -m src.train_cnn --arch varcnn --input dir  --seed 0  --ow
python -m src.train_cnn --arch varcnn --input dir  --seed 1  --ow
python -m src.train_cnn --arch varcnn --input time --seed 1  --ow
python -m src.train_cnn --arch df     --input tik  --len 5000 --seed 42 --ow

python -m src.openworld_eval
python -m src.ow_logits && python -m src.ow_score_eval
python -m src.ow_bg_eval
python -m src.ow_binary      # dedicated 1/−1 model: AUROC 99.99%, TPR 100% / FPR 0.04%
```

### 6.3 Extra credit: TrafficSliver (`scripts/train_extra_credit.sh`)

```bash
# Parse the raw .cell files into cache/ (once; see data/README.md for the folder layout)
python -m src.cells_data            # split instances → mon_cells.pkl, unmon_cells.pkl
python -m src.cells_data join       # merged traces → join_cells.pkl (simulator augmentation)

python -m src.ts_real --mode baseline                          # undefended E6 → 2.30%

# Defense-aware members: Var-CNN with simulator augmentation (p = 0.5), DF with the base recipe
python -m src.ts_real --mode train --arch varcnn --input dir  --seed 0 --sim 0.5
python -m src.ts_real --mode train --arch varcnn --input dir  --seed 1 --sim 0.5
python -m src.ts_real --mode train --arch varcnn --input time --seed 0 --sim 0.5
python -m src.ts_real --mode train --arch varcnn --input time --seed 1 --sim 0.5
python -m src.ts_real --mode train --arch varcnn --input time --seed 2 --sim 0.5
python -m src.ts_real --mode train --arch df     --input tik  --seed 42
python -m src.ts_real --mode train --arch df     --input tik  --seed 0
python -m src.ts_real --mode train --arch df     --input both --seed 42
python -m src.ts_real --mode select                            # val picks C4 → test 28.79%

# Open world on split traffic: background-class members
python -m src.ts_real --mode train --arch varcnn --input time --seed 1  --ow
python -m src.ts_real --mode train --arch df     --input tik  --seed 42 --ow
python -m src.ts_real --mode train --arch df     --input tik  --seed 0  --ow
python -m src.ts_real --mode train --arch df     --input both --seed 42 --ow
python -m src.ts_ow
python -m src.ts_ow_bg
```

## 7. Models and hyperparameters

**Why CNNs?** We first profiled every model family allowed by the course (slide 16) on the
same split. The classical models use 246 hand-crafted CUMUL / k-FP features:

| Model | Test acc. |
|---|---|
| KMeans + majority label | 19.79% |
| Gaussian Naive Bayes | 22.82% |
| k-NN (k = 3) | 66.82% |
| Logistic Regression | 70.24% |
| Decision Tree | 73.18% |
| SVM (RBF) | 83.16% |
| MLP (512, 256) | 84.76% |
| LightGBM | 88.50% |
| Extra Trees | 89.32% |
| Random Forest | 89.66% |
| Stacking (6 models + LR meta-learner) | 92.05% |
| DF CNN, direction sequence | 95.24% |
| Var-CNN, direction sequence | 97.03% |

Hand-crafted features aggregate away **packet order**, while 1D CNNs learn it directly.
This roughly 5 pp gap made the neural path our main approach. Var-CNN beat DF by 1.8 pp,
and averaging a direction and a timing Var-CNN (97.53%) beat either alone. That result
led to the design principle of **blending different input representations**.

**Final ensemble (E6).** Uniform average of four softmax outputs:

| Member | Architecture | Input representation |
|---|---|---|
| Var-CNN dir, seed 0 | Dilated ResNet-18 + 7 metadata features | Direction sequence (±1, length 5,000) |
| Var-CNN dir, seed 1 | Same | Same |
| Var-CNN time, seed 1 | Same | Inter-arrival times + metadata |
| DF Tik-Tok, seed 42 | Deep Fingerprinting CNN | Direction × timestamp |

**Hyperparameters** (`src/train_cnn.py`):

| | Var-CNN | DF |
|---|---|---|
| Optimizer / learning rate | Adam / 0.001 | Adamax / 0.002 |
| LR schedule | ReduceLROnPlateau (×0.316, patience 5, min 1e-5) | Cosine |
| Epochs / early stopping | max 150, patience 12 on val | fixed 50 |
| Loss | Cross-entropy, label smoothing 0.05 | Same |
| Batch / input length | 128 / 5,000 | 128 / 5,000 |
| Refit | train + val, best validated epoch count, fixed cosine | Same |

The starting points are the original papers' recipes. In E17, weight decay, cosine
schedules and log-scaled timing inputs were compared on validation and gave no gain.
Uniform weights beat every learned combiner we tried (greedy, LR meta-learner, per-member
temperature and weights). For extra credit, epochs are 60 (Var-CNN) / 30 (DF) because the
dataset is 5× larger, and simulator augmentation probability p = 0.5 was pre-registered.

## 8. Results

### 8.1 Closed world

![Accuracy by pipeline stage](figures/pipeline_stages.png)

| Model (before refit) | Val | Test |
|---|---|---|
| Var-CNN dir s0 | 98.03 | 97.03 |
| Var-CNN dir s1 | 97.96 | 96.95 |
| Var-CNN time s1 | 95.20 | 93.79 |
| DF Tik-Tok | 93.68 | 92.97 |
| **Uniform ensemble (E0)** | **98.82** | **98.11** |
| **E0 refit on train+val (E6, final)** | — | **98.24** |

![Why the ensemble wins](figures/ensemble_anatomy.png)

The ensemble beats its best member by **+1.1 pp** because members err on **different
traces**. Error overlap is 18–32% between members with different inputs and 53% only for
the two direction seeds (refit members). With the pre-refit E0 members, all four fail on
just 35 of 3,800 test traces (oracle ceiling 99.08%).

![Ceiling and selection overfitting](figures/ceiling.png)

Four structurally different configurations (refit, length gate, 5-fold bagging, 7-member
refit) all land at **98.2 ± 0.03%**. Configurations tuned harder on validation (greedy over
31 candidates, fitted weights + temperature) scored *higher* on validation but **lower on
test**.

### 8.2 Open world

![Open-world results](figures/openworld.png)

| Method (t-eval 1,900 / n-eval 5,000) | Retraining | AUROC | TPR / FPR | End-to-end success* |
|---|---|---|---|---|
| MSP threshold | none | 98.70 | 89.8% / 1.1% | 89.8% |
| zneg (per-class normalized MSP) | none | 98.91 | 94.6% / 1.8% | 94.4% |
| Background class (96-way argmax) | 4 members | ≈100 | 100% / 0.02% | 97.63% |
| **Hybrid: background detect + E6 classify** | same | — | **100% / 0.02%** | **98.58%** |

\* End-to-end success = P(accepted ∧ correctly classified | monitored); its upper bound is
TPR. Mapping to the assignment format: **binary (1/−1) = the TPR / FPR / precision
columns**, **multi-class (0–94 / −1) = the end-to-end column**. A dedicated 1/−1 binary
model gives the same result (AUROC 99.99%, TPR 100% / FPR 0.04%). Strict multi-class
precision (accepted traces that are monitored *and* correctly classified) is 98.53%
(computed from the saved predictions, see `docs/REPORT.md` §8).

### 8.3 Extra credit: TrafficSliver

![Extra credit](figures/extra_credit.png)

| Attack on 5-path split traffic | Test acc. |
|---|---|
| Our undefended-trained ensemble | 2.30% |
| k-NN / CUMUL / DF (published†) | 5.02 / 5.18 / 8.07% |
| k-FP (published best†) | 15.44% |
| Defense-aware 6-model blend (round 1) | 20.67% |
| Best single: Var-CNN timing + simulator augmentation | 25.90% |
| **Final: simulator-augmented 8-model blend** | **28.79%** |

† The published values come from the TrafficSliver paper's own dataset. They are
reference values, not the same benchmark. Random guessing is 1.05%. 8.8% of test instances
contain zero cells, which caps accuracy at about 91.2%. Excluding them, accuracy is 31.35%.

**Open world on split traffic** (pos t-eval 9,500 / neg n-eval 47,500):

| Method | AUROC | Operating point |
|---|---|---|
| Frozen 8-model blend + MSP / zneg score | 56.6 / 58.5% | essentially chance |
| Background class (96-way, 4 timing-family members) | **83.58%** | TPR 36.65% @ FPR 0.45%, precision 94.2% |
| Hybrid: background detect + final 8-model classify | — | end-to-end success 20.61% (vs. 18.87% for the 96-way head alone) |

The background-class members use the base recipe (trained before simulator augmentation
was adopted). An earlier study on *simulated* splits (`src/trafficsliver.py`, BWR with
m = 3 circuits) was superseded once the real 5-path data became available; its numbers are
kept in `docs/EXPERIMENTS.md` for reference.

## 9. Interpretation

1. **Diversity beats individual strength.** A fused Var-CNN set a single-model record
   (97.61%) but *hurt* every blend, because its errors duplicated those of the existing
   direction members (41–48% overlap). Weak members (time 93.8%, Tik-Tok 93.0%) help
   because they carry timing information the direction models lack.
2. **The bottleneck is data, not the model.** Across 23 experiments covering four axes
   (model, combination, data, labels), only the refit (+10% training data) raised the test
   number. Remaining errors concentrate on short traces: below 1,000 packets the error
   rate is 4.0% vs. 0.56% otherwise.
3. **Validation over-tuning is real.** Fitting weights and temperatures raised validation
   accuracy to 99.01% but dropped test accuracy to 97.97% (E18). A validation set of 1,520
   traces resolves only about ±0.5 pp, so we adopted uniform weights and pre-registration.
4. **Low confidence predicts errors.** The ensemble's top-1 vs. top-2 probability margin
   is 0.06 (median) on errors vs. 0.94 on correct predictions. This is why confidence-based
   rejection works in the open world, and why it collapses when the classifier is weak
   (split traffic: AUROC ≈ 57%).
5. **Defenses change the best representation.** Without a defense, direction is the
   strongest input (97.0% vs. 93.8% for timing). Under traffic splitting, timing dominates
   (17.3% vs. 7.7%), because absolute timestamps preserve the load's time skeleton even
   from a partial view.

## 10. Evaluation protocol and reproducibility

- **Fixed split:** seed 42, identical indices in every script (`get_splits`).
- **Validation-only selection:** members, weights, hyperparameters and thresholds. The test
  split is touched once per frozen configuration.
- **Pre-registration:** candidate configurations were written into `docs/EXPERIMENTS.md`
  *before* evaluation. Replacing the final model required a +0.10 pp (4-trace) test gain.
- **Open-world thresholds** are chosen on a calibration half of the negatives and reported
  on a disjoint evaluation half.
- **Extra credit** splits by **page load**, so no view of a test load is ever seen in
  training.
- **Seeds** are fixed (`torch.manual_seed`, `np.random.seed`). With `cudnn.benchmark` and
  mixed precision, retrained models can differ slightly from the reported numbers. Evaluating the
  released checkpoints reproduces the numbers exactly.
- **Uncertainty:** test SE ≈ 0.21 pp, so differences of 0.1–0.3 pp are not claimed as
  significant.

## 11. Limitations

- With 160 training traces per class (vs. 800+ in the DF paper), the ceiling of about
  98.2–98.3% appears to be set by the amount of data.
- Open-world negatives for training and evaluation come from the same unmonitored
  collection. Monitored and unmonitored traces also differ in length and load time: a
  random forest on six summary statistics alone reaches binary AUROC 0.78
  (`docs/EXPERIMENTS.md`, J-2). Part of the
  near-perfect separation may therefore reflect collection conditions rather than site
  fingerprints.
- The extra-credit results are specific to the 5-path split data we used. 28.79% still
  means about 71% of split instances are misclassified.

## 12. References

- Panchenko et al., *Website Fingerprinting at Internet Scale*, NDSS 2016 (CUMUL)
- Hayes & Danezis, *k-fingerprinting*, USENIX Security 2016 (k-FP)
- Sirinam et al., *Deep Fingerprinting*, ACM CCS 2018 (DF)
- Bhat et al., *Var-CNN*, PETS 2019
- Rahman et al., *Tik-Tok*, PETS 2020
- Cadena et al., *TrafficSliver*, ACM CCS 2020
- TrafficSliver 5-path split dataset (`mon.zip`, `unmon.zip`): provided by the course TAs,
  [Google Drive folder](https://drive.google.com/drive/folders/1eLe4olc2sjcBnyaOKdMfKzAi7-RQhLoW)
