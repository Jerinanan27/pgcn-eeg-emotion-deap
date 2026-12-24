"""
loso_variants_vs_baseline.py
============================
Compares every leave-one-subject-out sensitivity configuration with the majority-class
baseline, from the existing outputs of aggregate_stats.py (no retraining).

Configurations: EEG-only and late fusion with inductive normalisation, the linear EEG model
with inductive normalisation, EEG-only with unweighted loss, and the EEG-only and fusion
models re-normalised with label-free random calibration subsets (mean over the 10 subsets
per participant, scored on all 40 trials and on the 12 non-calibration trials).

Same tests as aggregate_stats.py: two-sided Wilcoxon signed-rank test of each participant's
trial-level balanced accuracy against the baseline, pointwise bootstrap CI, Benjamini-Hochberg
correction over this family.

  python loso_variants_vs_baseline.py --stats rev_stats
"""
import argparse
from pathlib import Path

import pandas as pd

from aggregate_stats import paired, bh, TASKS

L0 = "trans_bal_p22_full_orig"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    a = ap.parse_args()
    st = Path(a.stats)
    R = pd.read_csv(st / "scores_participant_repeat.csv")
    R = R[(R.protocol == "loso") & (R.level == "trial")]
    base = R[R.model == "majority"].groupby(["task", "subject"]).ba.mean()
    C = pd.read_csv(st / "loso_calibration_subsets_raw.csv")
    C = C[C.complete] if "complete" in C else C
    specs = [("eeg", "induct_bal_p22_full_orig", "EEG-only, inductive"),
             ("late", "induct_bal_p22_full_orig", "Late fusion, inductive"),
             ("lin_eeg", "induct_bal_p22_full_orig", "Linear EEG, inductive"),
             ("eeg", "trans_unw_p22_full_orig", "EEG-only, unweighted loss")]
    rows = []
    for m, tag, name in specs:
        x = R[(R.model == m) & (R.tag == tag)].groupby(["task", "subject"]).ba.mean()
        if x.empty:
            continue
        for t in TASKS:
            s = x.loc[t]; b = base.loc[t].reindex(s.index)
            rows.append(dict(config=name, task=t, **paired(s.values, b.values)))
    for m in sorted(C.model.unique()):
        for col, lab in (("ba_all40", "all 40 trials"), ("ba_noncalib", "12 non-calibration trials")):
            x = C[(C.tag == L0) & (C.model == m)].groupby(["task", "subject"])[col].mean()
            for t in TASKS:
                s = x.loc[t]; b = base.loc[t].reindex(s.index)
                rows.append(dict(config=f"{m}, random calibration, {lab}", task=t, **paired(s.values, b.values)))
    out = pd.DataFrame(rows)
    out["p_bh"] = bh(out.p.values)
    out.to_csv(st / "loso_variants_vs_majority.csv", index=False, float_format="%.5f")
    print(out[["config", "task", "n", "mean_a", "mean_diff", "p", "p_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
