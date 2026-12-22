"""
run_linear.py  (CPU only)
=========================
Regularised linear comparators on the SAME participants, folds, repeats and scoring as the
network experiments (R1.3, R1.7, R2.4, R3.1).

Inputs per trial
  eeg       mean of the 29 window feature vectors (32 electrodes x 21 features = 672 values)
  eeg_nohg  same without the 45-60 Hz entries and the zero placeholder (32 x 17)
  video     the 768-d trial embedding
  eegvideo  concatenation of eeg and video
Model: L2 logistic regression, class_weight='balanced', one model per task, C chosen from
{0.001, 0.01, 0.1, 1, 10} by validation balanced accuracy (ties: smaller C; if validation
balanced accuracy is undefined, validation log-loss).

Within-participant: standardisation fitted on the fold's training trials.
LOSO (p22, the same 17 training / 4 validation participants as run_loso.py):
  EEG  'trans'  each participant z-scored with its own 40-trial statistics (no labels)
       'induct' standardisation fitted on the training participants only
  video          standardisation fitted on the training participants (tag none_bal_p22...)
  video_ctr      each participant's embeddings minus its own 40-trial mean (transductive,
                 label-free participant centring, R1.2), then standardised (tag trans...)
Rows are written in the same format as the networks, model names prefixed with 'lin_'.

  python run_linear.py --protocol within --out /kaggle/working/rev_out
  python run_linear.py --protocol loso   --out /kaggle/working/rev_out
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_data import (TASKS, NCLS, FEATS, VIDEO_SUBJECTS, load_cache, within_folds, loso_split,
                      parse_subjects, find_fusion_dir)

CS = [1e-3, 1e-2, 1e-1, 1., 10.]
warnings.filterwarnings("ignore")


def trial_inputs(c):
    f = c["feat"].numpy().mean(1)                            # [40, 32, 21] trial means
    return {"eeg": f.reshape(40, -1),
            "eeg_nohg": f[:, :, FEATS["nohg"]].reshape(40, -1),
            "video": c["video"].numpy().astype(np.float64)}


def bacc(y, p):
    pres = np.unique(y)
    if len(pres) < 2:
        return np.nan
    return float(np.mean([np.mean(p[y == c] == c) for c in pres]))


def full_proba(clf, X, k):
    P = np.zeros((len(X), k))
    P[:, clf.classes_] = clf.predict_proba(X)
    return P


def fit_task(Xtr, ytr, Xvl_groups, yvl_groups, k):
    """Returns a predict_proba function for the C with the best validation score."""
    if len(np.unique(ytr)) < 2:                             # one class in training
        c0 = int(ytr[0])
        def const(X):
            P = np.zeros((len(X), k)); P[:, c0] = 1.; return P
        return const, np.nan
    best = None
    for C in CS:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Xtr, ytr)
        bas, lls = [], []
        for Xv, yv in zip(Xvl_groups, yvl_groups):
            P = full_proba(clf, Xv, k)
            bas.append(bacc(yv, P.argmax(1)))
            lls.append(-np.mean(np.log(P[np.arange(len(yv)), yv] + 1e-12)))
        ba = np.nanmean(bas) if np.any(~np.isnan(bas)) else np.nan
        key = (ba if not np.isnan(ba) else -np.inf, -np.mean(lls))
        if best is None or key > best[0]:                    # strict: ties keep smaller C
            best = (key, clf, C)
    clf = best[1]
    return (lambda X: full_proba(clf, X, k)), best[2]


def rows_for(meta, trials, Y, P, has_video):
    out = []
    for j, t in enumerate(trials):
        r = dict(meta, trial=int(t), has_video=bool(has_video[t]))
        for i, k in enumerate(TASKS):
            r[f"y_{k}"] = int(Y[j, i])
            for cc in range(NCLS[k]):
                r[f"p_{k}_{cc}"] = float(P[k][j, cc])
        out.append(r)
    return out


def within_subject(subj, repeats, cache_dir, fus_dir):
    c = load_cache(subj, "32s", cache_dir, fus_dir=fus_dir)
    I = trial_inputs(c)
    I["eegvideo"] = np.concatenate([I["eeg"], I["video"]], 1)
    Y = c["y"].numpy(); hv = c["has_video"].numpy()
    rows = []
    for r in repeats:
        for f, (tr, vl, te) in enumerate(within_folds(Y[:, 4], r)):
            for name, X in I.items():
                sc = StandardScaler().fit(X[tr])
                Xtr, Xvl, Xte = sc.transform(X[tr]), sc.transform(X[vl]), sc.transform(X[te])
                P = {}; cs = {}
                for i, k in enumerate(TASKS):
                    fn, cs[k] = fit_task(Xtr, Y[tr, i], [Xvl], [Y[vl, i]], NCLS[k])
                    P[k] = fn(Xte)
                meta = dict(protocol="within", tag="32s_full_orig_bal", model=f"lin_{name}",
                            subject=subj, repeat=r, fold=f, calib="fold_train", in_calib=False)
                for row in rows_for(meta, te, Y[te], P, hv):
                    row.update({f"C_{k}": cs[k] for k in TASKS}); rows.append(row)
    return rows


def zs(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def loso_target(target, cache_dir, fus_dir):
    train_s, val_s = loso_split(target, "p22")
    subs = train_s + val_s + [target]
    C = {s: load_cache(s, "32s", cache_dir, fus_dir=fus_dir) for s in subs}
    I = {s: trial_inputs(C[s]) for s in subs}
    Y = {s: C[s]["y"].numpy() for s in subs}
    hv = C[target]["has_video"].numpy()
    def build(kind):
        """Per-participant input matrices before the pooled scaler."""
        out = {}
        for s in subs:
            if kind == "eeg_trans":     out[s] = zs(I[s]["eeg"])
            elif kind == "eeg_induct":  out[s] = I[s]["eeg"]
            elif kind == "nohg_trans":  out[s] = zs(I[s]["eeg_nohg"])
            elif kind == "video":       out[s] = I[s]["video"]
            elif kind == "video_ctr":   out[s] = I[s]["video"] - I[s]["video"].mean(0)
            elif kind == "eegvideo_trans":
                out[s] = np.concatenate([zs(I[s]["eeg"]), I[s]["video"]], 1)
        return out
    specs = [("eeg_trans", "lin_eeg", "trans_bal_p22_full_orig", "all40"),
             ("nohg_trans", "lin_eeg_nohg", "trans_bal_p22_full_orig", "all40"),
             ("eegvideo_trans", "lin_eegvideo", "trans_bal_p22_full_orig", "all40"),
             ("video_ctr", "lin_video_ctr", "trans_bal_p22_full_orig", "all40"),
             ("eeg_induct", "lin_eeg", "induct_bal_p22_full_orig", "source_pooled"),
             ("video", "lin_video", "none_bal_p22_full_orig", "none")]
    rows = []
    for kind, name, tag, calib in specs:
        M = build(kind)
        sc = StandardScaler().fit(np.concatenate([M[s] for s in train_s]))
        Xtr = sc.transform(np.concatenate([M[s] for s in train_s]))
        Xv = [sc.transform(M[s]) for s in val_s]; Xte = sc.transform(M[target])
        P = {}; cs = {}
        for i, k in enumerate(TASKS):
            ytr = np.concatenate([Y[s][:, i] for s in train_s])
            fn, cs[k] = fit_task(Xtr, ytr, Xv, [Y[s][:, i] for s in val_s], NCLS[k])
            P[k] = fn(Xte)
        meta = dict(protocol="loso", tag=tag, model=name, subject=target, repeat=0, fold=0,
                    calib=calib, in_calib=(calib == "all40"))
        for row in rows_for(meta, np.arange(40), Y[target], P, hv):
            row.update({f"C_{k}": cs[k] for k in TASKS}); rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="within", choices=["within", "loso"])
    ap.add_argument("--subjects", default="s01-s22")
    ap.add_argument("--repeats", default="0,1,2")
    ap.add_argument("--out", default="/kaggle/working/rev_out")
    ap.add_argument("--cache", default="/tmp/rev_cache")
    ap.add_argument("--fus_dir", default=None)
    ap.add_argument("--n_jobs", type=int, default=-1)
    a = ap.parse_args()
    fus_dir = a.fus_dir or str(find_fusion_dir())
    subs = parse_subjects(a.subjects, VIDEO_SUBJECTS)
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    for s in VIDEO_SUBJECTS:                      # build caches once, before parallel jobs
        load_cache(s, "32s", a.cache, fus_dir=fus_dir)
    if a.protocol == "within":
        reps = [int(r) for r in a.repeats.split(",")]
        res = Parallel(n_jobs=a.n_jobs, verbose=5)(
            delayed(within_subject)(s, reps, a.cache, fus_dir) for s in subs)
    else:
        res = Parallel(n_jobs=a.n_jobs, verbose=5)(
            delayed(loso_target)(s, a.cache, fus_dir) for s in subs)
    out = Path(a.out) / a.protocol / "linear"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([r for rr in res for r in rr])
    name = f"pred_trials_{subs[0]}_{subs[-1]}.csv"
    df.to_csv(out / name, index=False, float_format="%.6f")
    print(f"wrote {len(df)} rows to {out / name}")


if __name__ == "__main__":
    main()
