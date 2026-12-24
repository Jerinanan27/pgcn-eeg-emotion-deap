# Revision experiments (Scientific Reports, first revision)

All scripts read the data already on Kaggle. Nothing needs the DEAP face videos.

| Script | Runs on | Answers |
|---|---|---|
| `run_within.py` | GPU | Video-only model on the same splits (R1.3, R2.1, R3.1); repeated, trial-grouped 5-fold CV with recorded seeds (R1.4, R2.4, R3.6); balanced-accuracy selection and class-balanced loss (R1.1); per-window band attention (R1.5, R3.8); same learning-rate grid for every model (R1.3); 60-s EEG (R1.3, R2.5, R3.4); no high-gamma/zero features (R1.7, R2.6, R3.7); symmetric regions (R1.7); structural graph only (R3.7) |
| `run_loso.py` | GPU | Balanced-accuracy selection on held-out source participants, class-balanced loss, unweighted sensitivity (R1.1, R2.3, R3.3); label-free normalisation, transductive and inductive, random calibration subsets (R1.2, R3.2); no zero-video sources (R3.9) |
| `run_linear.py` | CPU | Logistic-regression EEG, video and EEG+video comparators on the same splits (R1.3, R1.7, R2.4) |
| `probes_v2.py` | CPU | Centring inside the identity CV folds, permutation within fitted trials, label-free centring for unseen participants (R1.2, R1.6); clip-identity permutation reference, drift distribution with 1000 shuffles (R1.c) |
| `aggregate_stats.py` | CPU | Merges all accounts; participant-level scores (repeats averaged within participant); paired tests in BH families; fusion-minus-video and fusion-minus-EEG; within-minus-LOSO difference (R1.b); predicted-class rates, selected epochs, learning curves (R1.1); calibration subsets; split manifests and environment (R1.8) |
| `test_equivalence.py` | CPU | Shows the revised models equal the released ones except for the batch dependence |

## Kaggle setup (every account)

1. Upload `revision_code.zip` once as a Kaggle dataset (for example `pgcn-revision-code`), make it public or share it with the other accounts.
2. In each notebook: **Accelerator GPU T4**, **Internet on**, inputs:
   * `pgcn-deap-fusion-preprocessed` (needed by every script)
   * `deap-fused-data` (only for the 60-s jobs)
   * `pgcn-revision-code`
3. First cell:
```
!pip install -q torch_geometric
import glob
CODE = sorted(glob.glob('/kaggle/input/**/revision/run_within.py', recursive=True))[0].rsplit('/', 1)[0]
print(CODE)
```
4. Second cell: the job (examples below). Use **Save Version, Save & Run All** so it runs in the background. Outputs go to `/kaggle/working/rev_out`.
5. When it finishes: open the version, Output tab, **New Dataset** (for example `rev-out-a1`).

A session stops starting new work after 11 h (within) or 9.5 h (LOSO). To continue, run the same command in a new version with the earlier output dataset added as input and `--done_dirs /kaggle/input/rev-out-a1`; finished units are skipped.

## Step 0: timing test (one account, about 30 min)

```
!python {CODE}/run_within.py --subjects s01 --repeats 0 --folds 0
!python {CODE}/run_loso.py --targets s01 --models eeg
```
The printed seconds per unit tell us how to split the rest. Keep the output: it is part of the real results.

## Step 1: primary runs (all four accounts in parallel)

| Account | Session 1 (within, 4 models x 3 repeats x 5 folds) | Session 2 (LOSO, 4 models) |
|---|---|---|
| A | `run_within.py --subjects s01-s06` | `run_loso.py --targets s01-s06` |
| B | `run_within.py --subjects s07-s12` | `run_loso.py --targets s07-s12` |
| C | `run_within.py --subjects s13-s17` | `run_loso.py --targets s13-s17` |
| D | `run_within.py --subjects s18-s22` | `run_loso.py --targets s18-s22` |

Write them as `!python {CODE}/run_within.py --subjects s01-s06`.

## Step 2: sensitivity runs (split by participants in the same way)

```
# within, EEG-only
--models eeg --feat nohg                       # without 45-60 Hz entries and the zero placeholder
--models eeg --regions sym --repeats 0         # symmetric electrode regions
--models eeg_struct --repeats 0                # structural graph only (no functional GATv2)
--models eeg,early,late --duration 60s --repeats 0   # 60-s EEG (needs deap-fused-data)

# LOSO
--models eeg --loss unw                        # unweighted loss, balanced-accuracy selection
--models eeg,late --norm induct                # strict inductive normalisation
```

## Step 3: CPU jobs (any account, CPU notebook, no GPU quota)

```
!python {CODE}/run_linear.py --protocol within
!python {CODE}/run_linear.py --protocol loso
!python {CODE}/probes_v2.py --ratings <path to DEAP participant_ratings.csv>
!python {CODE}/test_equivalence.py --fus_dir <path to preprocessed_fusion>    # needs the repository root files
```

## Step 4: statistics (CPU)

Add every output dataset as input, then:
```
!python {CODE}/aggregate_stats.py --inputs /kaggle/input/rev-out-a1 /kaggle/input/rev-out-b1 ... --out /kaggle/working/rev_stats
```
Start with `rev_stats/report.md`; all tables are CSV files next to it.

## Pre-specified design

* Within-participant: for each participant and repeat r (0, 1, 2), stratified 5-fold CV over the 40 trials (split seed 1000 + r); inside each fold, 6 of the remaining trials are validation, the rest training. EEG features are z-scored with the training trials of the fold. Every trial is tested once per repeat. Model seed = 10000 r + 100 fold + participant number, the same for every model.
* LOSO: 22 participants with video; for each target, 4 validation participants drawn from the other 21 (seed 100 + target number), 17 training participants; all 40 trials of each. Model seed 5000 + target number.
* Selection: mean over the 5 tasks of window-level validation balanced accuracy (macro recall over classes present), averaged over validation participants; learning rate from {1e-4, 3e-4} for every model; patience 30 (within) / 15 (LOSO).
* Loss: cross-entropy per task (quadrant x2) with class weights n / (K n_c) from the training windows; `--loss unw` removes the weights.
* Architecture and other hyper-parameters as in the released `pgcn_experiment.py` (hidden 64 within / 128 LOSO), except band attention per window. The video-only model is the late-fusion network without the EEG branch.
* Trial prediction: mean of the window probabilities; trial-level balanced accuracy is the primary outcome.

## Step 5: tables and figures of the revised manuscript (CPU)

```
pip install pandas numpy matplotlib
python loso_variants_vs_baseline.py --stats rev_stats   # writes rev_stats/loso_variants_vs_majority.csv
python make_tables_rev.py  --stats rev_stats --probes rev_out/probes --out tables
python make_figures_rev.py --stats rev_stats --probes rev_out/probes --out figures
```
`loso_variants_vs_baseline.py` compares every LOSO sensitivity configuration with the majority-class baseline (needed by Supplementary Table S6). `make_tables_rev.py` writes Tables 1 and 2 and Supplementary Tables S2 to S9; `make_figures_rev.py` writes Figs. 3, 4 and 5 (`fig6_probes.pdf`) and Supplementary Fig. S5. Tables and figures marked "original protocol" in the manuscript come from `analysis/make_tables.py` and `analysis/make_figures.py`.
