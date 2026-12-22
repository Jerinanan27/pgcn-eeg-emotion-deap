"""
aggregate_stats.py  (CPU only, no PyTorch needed)
=================================================
Merges the outputs of every Kaggle account and computes the revision statistics.

  python aggregate_stats.py --inputs /kaggle/input/rev-out-acc1 /kaggle/input/rev-out-acc2 ... \
                            --out /kaggle/working/rev_stats

Participant-level scores
  * Within-participant: each repeat of 5-fold CV tests all 40 trials once. Balanced accuracy
    (macro recall over classes present) is computed over the 40 trials of one repeat, then
    averaged over repeats WITHIN the participant before any group statistics (R1.4).
    Trial level (mean of window probabilities) is primary (R1.4); window level is secondary.
  * Majority baseline (within): in each fold the most frequent training-plus-validation class
    is predicted for that fold's test trials. LOSO: a constant prediction, so 1/K.
  * Complete-class rule: a participant-task pair is excluded when the participant's 40
    ratings lack a class of that task. The all-participant version is written separately.
Paired comparisons: two-sided Wilcoxon signed-rank tests over participants, pointwise 95%
bootstrap CIs (participants resampled, not adjusted for multiplicity), matched-pairs
rank-biserial r, Benjamini-Hochberg correction inside each named family (listed in
families.csv). Comparisons of different tags use only the repeats both tags share.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TASKS = ["val", "aro", "dom", "lik", "quad"]
NCLS = {"val": 2, "aro": 2, "dom": 2, "lik": 2, "quad": 4}

W0 = "32s_full_orig_bal"                    # primary within-participant tag
L0 = "trans_bal_p22_full_orig"              # primary LOSO tag
LV = "none_bal_p22_full_orig"               # LOSO video-only (no EEG normalisation)


# statistics helpers (as in analysis/stats_analysis.py) ---------------------------------------
def bh(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p); m = ok.sum()
    if m == 0:
        return out
    order = np.argsort(p[ok]); ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m); adj[order] = np.minimum(ranked, 1.0); out[ok] = adj
    return out


def boot_ci(d, n=5000, seed=0):
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b
    nz = int(np.sum(np.abs(d) > 1e-12))
    if nz == 0:
        p, rbc = 1.0, 0.0
    else:
        try:
            p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p = np.nan
        dn = d[np.abs(d) > 1e-12]; rk = pd.Series(np.abs(dn)).rank().values
        rbc = float((rk[dn > 0].sum() - rk[dn < 0].sum()) / rk.sum())
    lo, hi = boot_ci(d)
    return {"n": len(d), "mean_a": a.mean() if len(a) else np.nan,
            "mean_b": b.mean() if len(b) else np.nan, "mean_diff": d.mean() if len(d) else np.nan,
            "ci_lo": lo, "ci_hi": hi, "p": p, "rank_biserial": rbc}


def bacc(y, p):
    pres = np.unique(y)
    if len(pres) < 2:
        return np.nan
    return float(np.mean([np.mean(p[y == c] == c) for c in pres]))


# loading -------------------------------------------------------------------------------------
def load(inputs):
    files = [f for root in inputs for f in Path(root).rglob("pred_trials*.csv")]
    if not files:
        raise SystemExit("no pred_trials*.csv found under the inputs")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    key = ["protocol", "tag", "model", "subject", "repeat", "fold", "trial", "calib"]
    n0 = len(df); df = df.drop_duplicates(key, keep="first")
    if len(df) < n0:
        print(f"[note] dropped {n0 - len(df)} duplicate rows (same unit found twice)")
    for k in TASKS:
        df[f"pred_{k}"] = df[[f"p_{k}_{c}" for c in range(NCLS[k])]].values.argmax(1)
    infos = []
    for root in inputs:
        for f in Path(root).rglob("done.json"):
            d = json.load(open(f)); inv = d.pop("invariance", None)
            d = {k: v for k, v in d.items() if not isinstance(v, (list, dict))}
            if inv:
                d.update({f"inv_{k}": v for k, v in inv.items()})
            d["_dir"] = str(f.parent); infos.append(d)
    info = pd.DataFrame(infos)
    if not info.empty:
        info = info.drop_duplicates(["protocol", "tag", "model", "subject", "repeat", "fold"])
    return df, info


def window_scores(inputs):
    """Window-level balanced accuracy per participant (pooled over the folds of a repeat)."""
    rows = []
    units = {}
    for root in inputs:
        for f in Path(root).rglob("pred_windows.npz"):
            info = json.load(open(f.parent / "done.json"))
            k = (info["protocol"], info["tag"], info["model"], info["subject"], int(info["repeat"]))
            units.setdefault(k, {})[int(info["fold"])] = f
    for (prot, tag, model, subj, rep), fd in units.items():
        if prot == "within" and len(fd) < 5:
            continue
        Y, P = [], {t: [] for t in TASKS}
        for f in fd.values():
            z = np.load(f); Y.append(z["y"])
            for t in TASKS:
                P[t].append(z[f"p_{t}"].argmax(1))
        Y = np.concatenate(Y)
        for i, t in enumerate(TASKS):
            pr = np.concatenate(P[t])
            rows.append(dict(protocol=prot, tag=tag, model=model, subject=subj, repeat=rep, task=t,
                             level="window", ba=bacc(Y[:, i], pr),
                             share_pred_high=np.mean(pr == 1) if t != "quad" else np.nan,
                             share_true_high=np.mean(Y[:, i] == 1) if t != "quad" else np.nan))
    return pd.DataFrame(rows)


# participant scores --------------------------------------------------------------------------
def trial_scores(df):
    rows, warn = [], []
    prim = df[df.calib.isin(["fold_train", "all40", "source_pooled", "none"])]
    for (prot, tag, model, subj, rep), g in prim.groupby(["protocol", "tag", "model", "subject", "repeat"]):
        if g.trial.nunique() != 40:
            warn.append((prot, tag, model, subj, rep, g.trial.nunique())); continue
        g = g.sort_values("trial")
        for t in TASKS:
            y = g[f"y_{t}"].values
            rows.append(dict(protocol=prot, tag=tag, model=model, subject=subj, repeat=rep, task=t,
                             level="trial", ba=bacc(y, g[f"pred_{t}"].values),
                             share_pred_high=np.mean(g[f"pred_{t}"].values == 1) if t != "quad" else np.nan,
                             share_true_high=np.mean(y == 1) if t != "quad" else np.nan))
    if warn:
        print(f"[warn] {len(warn)} incomplete participant-repeats skipped (not 40 trials), e.g. {warn[:3]}")
    return pd.DataFrame(rows)


def majority_scores(df):
    """Within: majority of the non-test trials of each fold; LOSO: constant -> 1/K."""
    rows = []
    w = df[(df.protocol == "within") & (df.calib == "fold_train")]
    ref = w.drop_duplicates(["subject", "repeat", "trial"])
    for (subj, rep), g in ref.groupby(["subject", "repeat"]):
        if g.trial.nunique() != 40:
            continue
        g = g.sort_values("trial")
        for t in TASKS:
            y = g[f"y_{t}"].values; pred = np.empty_like(y)
            for f in g.fold.unique():
                te = (g.fold == f).values
                pred[te] = np.bincount(y[~te], minlength=NCLS[t]).argmax()
            rows.append(dict(protocol="within", tag="*", model="majority", subject=subj, repeat=rep,
                             task=t, level="trial", ba=bacc(y, pred)))
    l = df[(df.protocol == "loso")].drop_duplicates(["subject", "trial"])
    for subj, g in l.groupby("subject"):
        for t in TASKS:
            y = g[f"y_{t}"].values
            rows.append(dict(protocol="loso", tag="*", model="majority", subject=subj, repeat=0,
                             task=t, level="trial", ba=bacc(y, np.full_like(y, np.bincount(y).argmax()))))
    out = pd.DataFrame(rows)
    # a constant prediction per trial gives the same balanced accuracy at window level
    return pd.concat([out, out.assign(level="window")], ignore_index=True)


def complete_pairs(df):
    lab = df.drop_duplicates(["subject", "trial"])
    out = {}
    for subj, g in lab.groupby("subject"):
        for t in TASKS:
            out[(subj, t)] = g[f"y_{t}"].nunique() == NCLS[t]
    return out


def contrast(S, prot, ta, ma, tb, mb, level, complete, comp):
    """Paired test of (tag ta, model ma) minus (tag tb, model mb), matched participants and
    repeats; tag '*' marks the majority baseline."""
    rows = []
    for t in TASKS:
        A = S[(S.protocol == prot) & (S.model == ma) & (S.task == t) & (S.level == level) &
              ((S.tag == ta) | (ma == "majority"))][["subject", "repeat", "ba"]]
        B = S[(S.protocol == prot) & (S.model == mb) & (S.task == t) & (S.level == level) &
              ((S.tag == tb) | (mb == "majority"))][["subject", "repeat", "ba"]]
        M = A.merge(B, on=["subject", "repeat"], suffixes=("_a", "_b")).dropna()
        if complete:
            M = M[[comp.get((s, t), False) for s in M.subject]]
        if M.empty:
            continue
        P = M.groupby("subject")[["ba_a", "ba_b"]].mean()
        nrep = M.groupby("subject").size()
        r = paired(P.ba_a.values, P.ba_b.values)
        rows.append(dict(protocol=prot, a=f"{ma}@{ta}", b=f"{mb}@{tb}", task=t, level=level,
                         repeats_per_participant=float(nrep.mean()), **r))
    return rows


def run_family(S, name, specs, level, complete, comp, fam_rows):
    rows = []
    for spec in specs:
        rows += contrast(S, *spec, level=level, complete=complete, comp=comp)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows); out["p_bh"] = bh(out.p); out.insert(0, "family", name)
    fam_rows.append({"family": name, "level": level, "complete_classes": complete,
                     "n_tests": len(out), "contrasts": "; ".join(f"{a} - {b}" for a, b in
                                                               out[["a", "b"]].drop_duplicates().values)})
    return out


def md(x, index=True):
    try:
        return x.to_markdown(index=index)
    except ImportError:                      # tabulate not installed
        return "```\n" + x.to_string(index=index) + "\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="/kaggle/working/rev_stats")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, info = load(a.inputs)
    print(f"{len(df)} trial rows; units: " +
          ", ".join(f"{p}/{t}/{m}={n}" for (p, t, m), n in
                    df.groupby(["protocol", "tag", "model"]).subject.nunique().items()))
    comp = complete_pairs(df)
    pd.DataFrame([dict(subject=s, task=t, complete=v) for (s, t), v in comp.items()]) \
        .to_csv(out / "complete_classes.csv", index=False)
    # split manifest (R1.8): which trials were tested in which fold of which repeat
    df[df.protocol == "within"].drop_duplicates(["subject", "repeat", "fold", "trial"])[
        ["subject", "repeat", "fold", "trial"]].sort_values(["subject", "repeat", "trial"]) \
        .to_csv(out / "manifest_within_test_folds.csv", index=False)

    # coverage: which units exist (use it to see what is still missing across accounts)
    cov = df[df.calib.isin(["fold_train", "all40", "source_pooled", "none"])] \
        .groupby(["protocol", "tag", "model", "subject", "repeat"]) \
        .agg(n_folds=("fold", "nunique"), n_trials=("trial", "nunique")).reset_index()
    cov.to_csv(out / "coverage.csv", index=False)
    parts = [x for x in (trial_scores(df), majority_scores(df), window_scores(a.inputs)) if not x.empty]
    if not parts or "tag" not in pd.concat(parts).columns:
        raise SystemExit("No participant has a complete set of 40 test trials yet (within needs all "
                         "5 folds of a repeat). See coverage.csv for what has been run.")
    S = pd.concat(parts, ignore_index=True)
    S = S[S.model != "majority"].pipe(lambda x: pd.concat(
        [x, S[(S.model == "majority") & S.subject.isin(x.subject.unique())]]))
    S.to_csv(out / "scores_participant_repeat.csv", index=False, float_format="%.5f")
    tags = set(S.tag)

    # 1. model summaries (mean over repeats within participant, then over participants)
    summ = []
    for complete in (True, False):
        X = S.copy()
        if complete:
            X = X[[comp.get((s, t), False) for s, t in zip(X.subject, X.task)]]
        P = X.groupby(["protocol", "tag", "model", "level", "task", "subject"]).ba.mean().reset_index()
        g = P.groupby(["protocol", "tag", "model", "level", "task"]).ba
        sm = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std()}).reset_index()
        sm["complete_classes"] = complete; summ.append(sm)
    pd.concat(summ).to_csv(out / "summary_models.csv", index=False, float_format="%.4f")

    # 2. families of paired tests
    fam_rows, results = [], []
    W_specs = [("within", W0, "early", W0, "eeg"), ("within", W0, "late", W0, "eeg"),
               ("within", W0, "early", W0, "video"), ("within", W0, "late", W0, "video"),
               ("within", W0, "video", W0, "eeg"), ("within", W0, "early", W0, "late")]
    L_specs = [("loso", L0, "early", L0, "eeg"), ("loso", L0, "late", L0, "eeg"),
               ("loso", L0, "early", LV, "video"), ("loso", L0, "late", LV, "video"),
               ("loso", LV, "video", L0, "eeg"), ("loso", L0, "early", L0, "late")]
    base_W = [("within", W0, m, "*", "majority") for m in
              ("eeg", "video", "early", "late", "lin_eeg", "lin_eeg_nohg", "lin_video", "lin_eegvideo")]
    base_L = [("loso", L0, m, "*", "majority") for m in
              ("eeg", "early", "late", "lin_eeg", "lin_eeg_nohg", "lin_eegvideo", "lin_video_ctr")] + \
             [("loso", LV, m, "*", "majority") for m in ("video", "lin_video")]
    lin_specs = [("within", W0, "lin_eeg", W0, "eeg"), ("within", W0, "lin_video", W0, "video"),
                 ("within", W0, "lin_eegvideo", W0, "lin_eeg"), ("within", W0, "lin_eegvideo", W0, "lin_video"),
                 ("within", W0, "lin_eeg_nohg", W0, "lin_eeg"),
                 ("loso", L0, "lin_eeg", L0, "eeg"), ("loso", LV, "lin_video", LV, "video"),
                 ("loso", L0, "lin_eegvideo", L0, "lin_eeg")]
    sens = [("within", W0, "eeg_struct", W0, "eeg"), ("loso", L0, "eeg_struct", L0, "eeg")]
    for t in sorted(tags):
        if t.startswith("32s_") and t != W0:
            sens += [("within", t, m, W0, m) for m in ("eeg", "eeg_struct", "video", "early", "late")]
        if t.startswith("60s_"):
            sens += [("within", t, m, W0, m) for m in ("eeg", "early", "late")]
            sens += [("within", t, "early", t, "eeg"), ("within", t, "late", t, "eeg"),
                     ("within", t, "early", W0, "video"), ("within", t, "late", W0, "video")]
        if (t.startswith("trans_") or t.startswith("induct_")) and t != L0:
            sens += [("loso", t, m, L0, m) for m in ("eeg", "early", "late")]
            sens += [("loso", t, "early", t, "eeg"), ("loso", t, "late", t, "eeg")]
    for complete in (True, False):
        suf = "" if complete else "_allparticipants"
        for level in ("trial", "window"):
            fams = [("within_modality", W_specs), ("loso_modality", L_specs),
                    ("within_vs_majority", base_W), ("loso_vs_majority", base_L),
                    ("linear_comparators", lin_specs), ("sensitivity", sens)]
            for name, specs in fams:
                r = run_family(S, f"{name}_{level}{suf}", specs, level, complete, comp, fam_rows)
                if not r.empty:
                    results.append(r)
        # setting difference (R1.b): (fusion - EEG) within minus (fusion - EEG) LOSO, trial level
        rows = []
        for fm in ("early", "late"):
            for t in TASKS:
                def delta(prot, tag):
                    X = S[(S.protocol == prot) & (S.tag == tag) & (S.task == t) & (S.level == "trial")]
                    A = X[X.model == fm].groupby("subject").ba.mean()
                    B = X[X.model == "eeg"].groupby("subject").ba.mean()
                    return (A - B).dropna()
                dw, dl = delta("within", W0), delta("loso", L0)
                subs = [s for s in dw.index.intersection(dl.index) if (not complete) or comp.get((s, t), False)]
                if len(subs) < 2:
                    continue
                r = paired(dw[subs].values, dl[subs].values)
                rows.append(dict(protocol="both", a=f"{fm}-eeg within", b=f"{fm}-eeg loso",
                                 task=t, level="trial", repeats_per_participant=np.nan, **r))
        if rows:
            r = pd.DataFrame(rows); r["p_bh"] = bh(r.p); r.insert(0, "family", f"setting_difference_trial{suf}")
            fam_rows.append({"family": f"setting_difference_trial{suf}", "level": "trial",
                             "complete_classes": complete, "n_tests": len(r),
                             "contrasts": "(fusion - EEG) within minus (fusion - EEG) LOSO"})
            results.append(r)
    R = pd.concat(results, ignore_index=True)
    R.to_csv(out / "paired_tests.csv", index=False, float_format="%.5f")
    pd.DataFrame(fam_rows).to_csv(out / "families.csv", index=False)

    # 3. predicted-class rates (share of trials / windows predicted 'high'), mean over participants
    T = S[(S.task != "quad") & (S.model != "majority")]
    T.groupby(["protocol", "tag", "model", "level", "task"])[["share_pred_high", "share_true_high"]] \
        .mean().reset_index().to_csv(out / "predicted_high_share.csv", index=False, float_format="%.4f")

    # 4. LOSO random label-free calibration subsets (transductive normalisation of the target)
    rc = df[(df.protocol == "loso") & df.calib.str.startswith("rand")]
    rows = []
    for (tag, model, subj, cal), g in rc.groupby(["tag", "model", "subject", "calib"]):
        for t in TASKS:
            y = g[f"y_{t}"].values; p = g[f"pred_{t}"].values; held = ~g.in_calib.astype(bool).values
            rows.append(dict(tag=tag, model=model, subject=subj, calib=cal, task=t,
                             ba_all40=bacc(y, p), ba_noncalib=bacc(y[held], p[held]),
                             complete=comp.get((subj, t), False)))
    if rows:
        C = pd.DataFrame(rows)
        C.to_csv(out / "loso_calibration_subsets_raw.csv", index=False, float_format="%.4f")
        C = C[C.complete]
        P = C.groupby(["tag", "model", "task", "subject"])[["ba_all40", "ba_noncalib"]].mean().reset_index()
        prim = S[(S.protocol == "loso") & (S.level == "trial")].groupby(["tag", "model", "task", "subject"]).ba.mean()
        P["ba_unlabelled_all40"] = [prim.get((a, b, c, d), np.nan) for a, b, c, d in
                                    P[["tag", "model", "task", "subject"]].values]
        P.groupby(["tag", "model", "task"])[["ba_unlabelled_all40", "ba_all40", "ba_noncalib"]].agg(["mean", "std", "count"]) \
            .to_csv(out / "loso_calibration_subsets_summary.csv", float_format="%.4f")

    # 5. selected epochs, learning rates, timing, invariance
    if not info.empty:
        info.to_csv(out / "units_info.csv", index=False)
        # LOSO manifest: training and validation participants of every held-out target
        man = []
        for root in a.inputs:
            for f in Path(root).rglob("done.json"):
                d = json.load(open(f))
                if d.get("protocol") == "loso":
                    man.append({"tag": d["tag"], "model": d["model"], "target": d["subject"],
                                "val_participants": " ".join(d["val_participants"]),
                                "train_participants": " ".join(d["train_participants"])})
        if man:
            pd.DataFrame(man).drop_duplicates(["tag", "model", "target"]) \
                .to_csv(out / "manifest_loso.csv", index=False)
        g = info.groupby(["protocol", "tag", "model"])
        ep = pd.DataFrame({"units": g.size(), "best_epoch_median": g.best_epoch.median(),
                           "best_epoch_q25": g.best_epoch.quantile(.25),
                           "best_epoch_q75": g.best_epoch.quantile(.75),
                           "share_best_epoch_le5": g.best_epoch.apply(lambda s: np.mean(s <= 5)),
                           "share_lr_1e-4": g.lr.apply(lambda s: np.mean(np.isclose(s, 1e-4))),
                           "train_hours_total": g.train_seconds.sum() / 3600}).reset_index()
        ep.to_csv(out / "selected_epochs.csv", index=False, float_format="%.3f")
        invc = [c for c in info.columns if c.startswith("inv_")]
        if invc:
            info.groupby(["protocol", "model"])[invc].max().to_csv(out / "invariance_max_abs_diff.csv")

    # 6. learning curves (mean validation score by epoch, selected learning rate only)
    curves = []
    for root in a.inputs:
        for f in Path(root).rglob("log.csv"):
            d = json.load(open(f.parent / "done.json")); L = pd.read_csv(f)
            L = L[np.isclose(L.lr, d["lr"])]
            L["protocol"] = d["protocol"]; L["subject"] = d["subject"]
            curves.append(L)
    if curves:
        Lc = pd.concat(curves)
        cols = [c for c in Lc.columns if c.startswith("val_") or c == "train_loss"]
        g = Lc.groupby(["protocol", "tag", "model", "epoch"])
        lc = g[cols].mean()
        lc["n_runs"] = g.size()
        lc.reset_index().to_csv(out / "learning_curves_mean.csv", index=False, float_format="%.4f")

    # 7. short report of the primary results
    with open(out / "report.md", "w") as fh:
        sm = pd.read_csv(out / "summary_models.csv")
        for prot, tag_list in (("within", [W0]), ("loso", [L0, LV])):
            fh.write(f"## {prot}: trial-level balanced accuracy (complete-class participants)\n\n")
            x = sm[(sm.protocol == prot) & (sm.level == "trial") & sm.complete_classes &
                   (sm.tag.isin(tag_list + ["*"]))]
            fh.write(x.pivot_table(index=["tag", "model"], columns="task", values="mean")
                     .round(3).pipe(md) + "\n\n")
        for fam in ("within_modality_trial", "loso_modality_trial", "setting_difference_trial"):
            x = R[R.family == fam]
            if len(x):
                fh.write(f"## {fam}\n\n" + x[["a", "b", "task", "n", "mean_diff", "ci_lo", "ci_hi",
                                              "p", "p_bh", "rank_biserial"]].round(4).pipe(md, index=False) + "\n\n")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
