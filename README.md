# PGCN EEG and facial-video emotion recognition on DEAP

Code for the paper:

**Within and cross-participant evaluation of fusion between EEG and facial video for predicting affect ratings on DEAP**

Jerin Anan Proma, Fatema Tuz Zannat, Mohammed Shawqi Aftab, Shamim H. Ripon
Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh

Release `v2.1-scirep-r1` corresponds to the revised manuscript. Release `v1.0-scirep` is the originally submitted version.

## Where to start

| To reproduce | Use |
|---|---|
| Every result in the main text except the video-substitution test, and Supplementary Tables S2 to S9 | `notebooks/revision/`, starting with [README_revision.md](notebooks/revision/README_revision.md) |
| Results of the originally submitted protocol (Supplementary Note 1, Supplementary Tables S10 to S14) and the video-substitution test (Fig. 6) | The commands under "Reproducing the original protocol" below |

## Repository structure

```
pgcn-eeg-emotion-deap/
├── preprocessing/
│   ├── preprocess_eeg.py          DEAP .dat files -> graph windows (32 participants)
│   └── preprocess_fusion.py       fused_dataset.h5 -> graph windows + video embedding (22 participants)
├── pgcn_core.py                   dataset class, loss, augmentation, evaluation
├── pgcn_model.py                  pyramidal GCN, fusion models and ablation variants
├── pgcn_experiment.py             experiment driver, original protocol
├── analysis/                      original protocol
│   ├── reevaluate_checkpoints.py  re-scores the 408 saved checkpoints (no retraining)
│   ├── stats_analysis.py          Wilcoxon tests, Benjamini-Hochberg correction, effect sizes
│   ├── shuffle_stats.py           statistics for the test-time video manipulation
│   ├── video_shuffle_test.py      test-time video manipulation on the fusion models
│   ├── probe_analysis.py          original probes (corrected in notebooks/revision/probes_v2.py)
│   ├── check_labels.py            label check against the official DEAP ratings
│   ├── verify_data.py             checks on the saved datasets
│   ├── where_are_missing_videos.py  partition of the trials without video
│   ├── identify_vit.py            optional: identifies the ViT recipe (needs the DEAP videos)
│   ├── identify_vit_from_h5.py    optional: tests candidate ViT weights using only the stored embeddings
│   ├── make_tables.py             result tables, original protocol (LaTeX)
│   └── make_figures.py            result figures, original protocol
├── notebooks/
│   ├── preprocessing/             Kaggle notebooks that built the two datasets
│   ├── training/                  Kaggle training notebooks, original protocol (with outputs)
│   └── revision/                  all analyses of the revised manuscript
│       ├── README_revision.md         exact commands, seeds and software versions
│       ├── run_within.py              within-participant training (3 x 5-fold cross-validation)
│       ├── run_loso.py                leave-one-subject-out training
│       ├── run_linear.py              regularised linear comparators
│       ├── probes_v2.py               embedding probes and session-drift check
│       ├── aggregate_stats.py         scores, tests and corrections
│       ├── loso_variants_vs_baseline.py  LOSO sensitivity runs against the majority baseline
│       ├── make_tables_rev.py         tables of the revised manuscript
│       ├── make_figures_rev.py        figures of the revised manuscript
│       ├── test_equivalence.py        checks the revised model against the released one
│       ├── rev_data.py, rev_features.py, rev_models.py, rev_train.py  shared modules
│       └── pgcn_revision_analyses.ipynb  earlier re-scoring notebook, original protocol
├── legacy/                        obsolete Kaggle templates and training loop, not used
└── dev/                           earlier development versions, not used for any result
```

The two scripts in `preprocessing/` are the exact code that produced the preprocessed datasets, taken from the notebooks in `notebooks/preprocessing/`. They set feature 15 (approximate entropy) to zero and build functional edges from the absolute Pearson correlation (12 strongest per electrode). The files in `dev/` are older versions that compute approximate entropy and coherence-based edges; they were not used for any result.

The trial-level face embeddings in `fused_dataset.h5` were extracted by a co-author with a frozen ViT-B/16 (one frame per second, 60 frames per trial, averaged). That extraction script was not retained, and the exact pretrained checkpoint, input normalisation and colour conversion were not recorded. The analyses can be reproduced from the embeddings, but the embeddings cannot be regenerated exactly from the original videos.

## Data

DEAP is restricted to approved licence holders and is not redistributed here. For access, see https://cis.eecs.qmul.ac.uk/datasets.html.

Data derived from DEAP (graph features, face embeddings, checkpoints and predictions) are not shared publicly. They can be shared privately with editors and reviewers for peer review on request, and with other researchers only if the DEAP providers grant permission.

## Requirements

```
pip install -r requirements.txt
```

PyTorch Geometric depends on your CUDA version: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html. All experiments were run on Kaggle GPUs. The revised analyses used PyTorch 2.11 (CUDA 13.0) and PyTorch Geometric 2.8.1.

## Reproducing the original protocol

These steps reproduce the originally submitted analyses only. For the revised manuscript, follow [README_revision.md](notebooks/revision/README_revision.md).

Run every command from the repository root. Scripts in `analysis/` import the model code from the root, so prefix them with `PYTHONPATH=.` (on Kaggle, copy all `.py` files to `/kaggle/working` instead).

**1. Preprocess**

```
python preprocessing/preprocess_eeg.py    --dat_dir <data_preprocessed_python> --out_dir <preprocessed_eeg>
python preprocessing/preprocess_fusion.py --h5_path <fused_dataset.h5>         --out_dir <preprocessed_fusion>
```

**2. Train.** Each configuration (EEG-only, early fusion, late fusion; within-subject and LOSO; ablations `flat_gcn`, `no_band_attn`, `struct_only`, `no_hjorth`) is run with `pgcn_experiment.run_experiment`; see `notebooks/training/`. Not every run's notebook was saved, but all runs used `pgcn_experiment.py`.

**3. Re-score the checkpoints** with the training batch sizes (32 within-subject, 16 LOSO), because band attention uses batch statistics:

```
PYTHONPATH=. python analysis/reevaluate_checkpoints.py --data_dir <preprocessed data> --ckpt_dir <run folder> \
    --mode within --fusion none --ablation none --bs 32 --out_prefix reeval_bs/within_none
```

The loop over all 14 configurations is in `notebooks/revision/pgcn_revision_analyses.ipynb`. That notebook also contains earlier copies of some analysis scripts; the versions in `analysis/` are the final ones.

**4. Statistics.** The primary analysis excludes, for each task, participants whose test set lacks a class; the second run keeps everyone (sensitivity analysis).

```
python analysis/stats_analysis.py --in_dir revision_results/reeval_bs --out_dir revision_results/stats_complete --complete_classes
python analysis/stats_analysis.py --in_dir revision_results/reeval_bs --out_dir revision_results/stats_all
```

**5. Probes, video manipulation and checks**

```
python analysis/probe_analysis.py --fus_dir <preprocessed_fusion> --out_dir revision_results/probes --ratings <participant_ratings.csv>
PYTHONPATH=. python analysis/video_shuffle_test.py --fus_dir <preprocessed_fusion> --ckpt_root <results_fusion> --out_dir revision_results/shuffle
python analysis/shuffle_stats.py --shuffle_csv revision_results/shuffle/video_shuffle_per_subject.csv \
    --reeval_dir revision_results/reeval_bs --out revision_results/shuffle/video_shuffle_tests_complete.csv
python analysis/verify_data.py
```

**6. Tables and figures**

```
python analysis/make_tables.py  --res revision_results --out tables
python analysis/make_figures.py --res revision_results --out figures
```

## License

Code: MIT License. DEAP data: subject to the DEAP end-user licence agreement. ViT-B/16 weights: subject to the licence of their source.

## Contact

Corresponding author: Shamim H. Ripon (dshr@ewubd.edu)
Code: Jerin Anan Proma (jarinananproma@gmail.com)
