"""
probes_v2.py  (CPU only)
========================
Corrected linear probes on the frozen ViT-B/16 trial embeddings (R1.2, R1.6, R1.c).

Changes from analysis/probe_analysis.py:
  P1 identity  centring is now fitted INSIDE each identity cross-validation fold (each
               participant's mean over its trials in the training folds only); the previous
               version (centring on the released training trials before cross-validation)
               is kept and labelled 'centred_transductive'.  5 seeds.
  P2 seen participants, unseen trials (released 28/6/6 split): the permutation reference now
               shuffles labels only among each participant's FITTED (train+val) trials; test
               labels never enter the shuffled vector.
  P3 unseen participants: centring of every participant (including the held-out one) uses
               its own 40-trial mean WITHOUT labels ('centred_unlabelled', transductive);
               'raw' uses no target information.  The previous label-stratified centring is
               not used.
  P4 clip identity (40-way, leave-one-subject-out): reference distribution from relabelling
               the clips with an independent random permutation in every participant, which
               keeps each participant's structure and breaks only the shared-stimulus
               correspondence (accounts for participant and stimulus dependence instead of
               a binomial test). Per-participant accuracies are reported.
  D  session drift: 1000 position shuffles per participant (was 20); the full distribution of
               participant-specific correlations and empirical p-values are reported.
All analyses are exploratory diagnostics.

  python probes_v2.py --out /kaggle/working/rev_out/probes --ratings <participant_ratings.csv>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_data import VIDEO_SUBJECTS, load_cache, find_fusion_dir

TASKS = {"val": 0, "aro": 1, "dom": 2, "lik": 3, "quad": 4}


def clf(max_iter=3000):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=max_iter, class_weight="balanced"))


def load(cache_dir, fus_dir):
    X, Y, S, T, SP = [], [], [], [], []
    for s in VIDEO_SUBJECTS:
        c = load_cache(s, "32s", cache_dir, fus_dir=fus_dir)
        sp = {t: k for k in ("train", "val", "test") for t in c["orig_split"][k]}
        for t in range(40):
            X.append(c["video"][t].numpy().astype(np.float64)); Y.append(c["y"][t].numpy())
            S.append(s); T.append(t); SP.append(sp[t])
    return np.stack(X), np.stack(Y).astype(int), np.array(S), np.array(T), np.array(SP)


def per_subject_bacc(y, p, S):
    v = [balanced_accuracy_score(y[S == s], p[S == s]) if len(np.unique(y[S == s])) > 1 else np.nan
         for s in np.unique(S)]
    return float(np.nanmean(v)), int(np.sum(~np.isnan(v)))


# P1 ------------------------------------------------------------------------------------------
def identity(X, S, SP, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    res = {}
    # raw
    res["raw"] = float(np.mean(cross_val_predict(clf(), X, S, cv=cv) == S))
    # centred inside each fold
    pred = np.empty_like(S)
    for tr, te in cv.split(X, S):
        Xc = X.copy()
        for s in np.unique(S):
            m_tr = tr[S[tr] == s]; m_te = te[S[te] == s]
            mu = X[m_tr].mean(0)
            Xc[m_tr] = X[m_tr] - mu; Xc[m_te] = X[m_te] - mu
        pred[te] = clf().fit(Xc[tr], S[tr]).predict(Xc[te])
    res["centred_in_fold"] = float(np.mean(pred == S))
    # previous version: centring on the released training trials, before CV (transductive)
    Xc = X.copy()
    for s in np.unique(S):
        Xc[S == s] -= X[(S == s) & (SP == "train")].mean(0)
    res["centred_transductive"] = float(np.mean(cross_val_predict(clf(), Xc, S, cv=cv) == S))
    return res


# P2 ------------------------------------------------------------------------------------------
def centre_train(X, S, SP):
    Xc = X.copy()
    for s in np.unique(S):
        Xc[S == s] -= X[(S == s) & (SP == "train")].mean(0)
    return Xc


def seen_probe(X, y, S, SP, y_fit=None):
    fit = SP != "test"; te = SP == "test"
    yf = y if y_fit is None else y_fit
    p = clf().fit(X[fit], yf[fit]).predict(X[te])
    return p, y[te], S[te]


def shuffle_fitted(y, S, SP, rng):
    """Shuffle labels among each participant's fitted (train+val) trials only."""
    ys = y.copy()
    for s in np.unique(S):
        idx = np.where((S == s) & (SP != "test"))[0]
        ys[idx] = y[rng.permutation(idx)]
    return ys


# P3 ------------------------------------------------------------------------------------------
def centre_unlabelled(X, S):
    Xc = X.copy()
    for s in np.unique(S):
        Xc[S == s] -= X[S == s].mean(0)
    return Xc


def loso_probe(X, y, S, y_fit=None):
    yf = y if y_fit is None else y_fit
    P = np.empty_like(y)
    for s in np.unique(S):
        te = S == s
        P[te] = clf().fit(X[~te], yf[~te]).predict(X[te])
    return P


def shuffle_within(y, S, rng):
    ys = y.copy()
    for s in np.unique(S):
        idx = np.where(S == s)[0]
        ys[idx] = y[rng.permutation(idx)]
    return ys


# P4 ------------------------------------------------------------------------------------------
def clip_probe(X, T, S, rng=None):
    lab = T.copy()
    if rng is not None:                         # independent relabelling per participant
        for s in np.unique(S):
            m = S == s
            perm = rng.permutation(40)
            lab[m] = perm[T[m]]
    acc = {}
    for s in np.unique(S):
        te = S == s
        p = clf(1000).fit(X[~te], lab[~te]).predict(X[te])
        acc[s] = float(np.mean(p == lab[te]))
    return acc


# D -------------------------------------------------------------------------------------------
def drift(X, Y, S, T, ratings, n_shuffle, n_jobs):
    p = Path(ratings)
    r = pd.read_excel(p) if p.suffix in (".xls", ".xlsx") else pd.read_csv(p)
    r.columns = [c.strip().lower() for c in r.columns]

    def cv_rho(Xs, target, seed):
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 12)))
        pred = cross_val_predict(model, Xs, target, cv=KFold(5, shuffle=True, random_state=seed))
        return spearmanr(pred, target).correlation

    def one(s):
        o = r[r.participant_id == int(s[1:])].set_index("experiment_id")["trial"]
        m = S == s
        pos = o.loc[T[m] + 1].values.astype(float)       # trial t = experiment_id t+1
        Xs = X[m]
        obs = cv_rho(Xs, pos, 0)
        rng = np.random.default_rng(int(s[1:]))
        null = np.array([cv_rho(Xs, rng.permutation(pos), 0) for _ in range(n_shuffle)])  # same folds
        row = {"subject": s, "rho_embedding_position": obs, "null_mean": null.mean(),
               "null_p95": np.percentile(null, 95), "p_empirical": (1 + np.sum(null >= obs)) / (1 + n_shuffle)}
        for t, k in TASKS.items():
            if t != "quad":
                yv = Y[m, k]
                row[f"rho_{t}_position"] = (spearmanr(yv, pos).correlation
                                            if len(np.unique(yv)) > 1 else np.nan)
        return row
    return pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(one)(s) for s in np.unique(S)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working/rev_out/probes")
    ap.add_argument("--cache", default="/tmp/rev_cache")
    ap.add_argument("--fus_dir", default=None)
    ap.add_argument("--ratings", default=None, help="DEAP participant_ratings.csv (or .xls)")
    ap.add_argument("--n_perm_seen", type=int, default=500)
    ap.add_argument("--n_perm_loso", type=int, default=100)
    ap.add_argument("--n_perm_clip", type=int, default=50)
    ap.add_argument("--n_shuffle_drift", type=int, default=1000)
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--perm_tasks", default="val,aro,quad",
                    help="tasks that get a permutation reference in P2/P3 (as in the paper)")
    ap.add_argument("--skip", default="", help="comma list of P1,P2,P3,P4,D to skip")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    skip = set(a.skip.split(","))
    X, Y, S, T, SP = load(a.cache, a.fus_dir or str(find_fusion_dir()))
    print(f"embeddings {X.shape}, participants {len(np.unique(S))}", flush=True)

    if "P1" not in skip:
        rows = [dict(seed=k, **identity(X, S, SP, k)) for k in range(5)]
        df = pd.DataFrame(rows); df.loc["mean"] = df.mean(numeric_only=True)
        df["chance"] = 1 / 22
        df.to_csv(out / "P1_identity.csv", float_format="%.4f"); print(df.round(3), flush=True)

    if "P2" not in skip or "P3" not in skip:
        res, per = [], []
        Xs = {"raw": X, "centred_train": centre_train(X, S, SP), "centred_unlabelled": centre_unlabelled(X, S)}
        for t, k in TASKS.items():
            y = Y[:, k]
            if "P2" not in skip:
                for v in ("raw", "centred_train"):
                    p, yy, ss = seen_probe(Xs[v], y, S, SP)
                    ps, n = per_subject_bacc(yy, p, ss)
                    r = {"probe": "P2_seen", "task": t, "version": v, "bacc_pooled":
                         balanced_accuracy_score(yy, p), "bacc_per_participant": ps, "n_scored": n}
                    if a.n_perm_seen > 0 and t in a.perm_tasks.split(","):
                        def one(j, Xv=Xs[v], y=y):
                            rng = np.random.default_rng(10_000 + j)
                            pp, y2, s2 = seen_probe(Xv, y, S, SP, y_fit=shuffle_fitted(y, S, SP, rng))
                            return balanced_accuracy_score(y2, pp), per_subject_bacc(y2, pp, s2)[0]
                        null = np.array(Parallel(n_jobs=a.n_jobs)(delayed(one)(j) for j in range(a.n_perm_seen)))
                        r.update(null_pooled_mean=null[:, 0].mean(), null_pooled_p95=np.percentile(null[:, 0], 95),
                                 p_pooled=(1 + np.sum(null[:, 0] >= r["bacc_pooled"])) / (1 + len(null)),
                                 null_pp_mean=np.nanmean(null[:, 1]), null_pp_p95=np.nanpercentile(null[:, 1], 95),
                                 p_per_participant=(1 + np.sum(null[:, 1] >= ps)) / (1 + len(null)))
                    res.append(r); print(r, flush=True)
            if "P3" not in skip:
                for v in ("raw", "centred_unlabelled"):
                    p = loso_probe(Xs[v], y, S)
                    ps, n = per_subject_bacc(y, p, S)
                    r = {"probe": "P3_unseen", "task": t, "version": v,
                         "bacc_pooled": balanced_accuracy_score(y, p), "bacc_per_participant": ps, "n_scored": n}
                    if a.n_perm_loso > 0 and t in a.perm_tasks.split(","):
                        def one(j, Xv=Xs[v], y=y):
                            rng = np.random.default_rng(20_000 + j)
                            pp = loso_probe(Xv, y, S, y_fit=shuffle_within(y, S, rng))
                            return balanced_accuracy_score(y, pp), per_subject_bacc(y, pp, S)[0]
                        null = np.array(Parallel(n_jobs=a.n_jobs)(delayed(one)(j) for j in range(a.n_perm_loso)))
                        r.update(null_pooled_mean=null[:, 0].mean(), null_pooled_p95=np.percentile(null[:, 0], 95),
                                 p_pooled=(1 + np.sum(null[:, 0] >= r["bacc_pooled"])) / (1 + len(null)),
                                 null_pp_mean=np.nanmean(null[:, 1]), null_pp_p95=np.nanpercentile(null[:, 1], 95),
                                 p_per_participant=(1 + np.sum(null[:, 1] >= ps)) / (1 + len(null)))
                    res.append(r); print(r, flush=True)
        pd.DataFrame(res).to_csv(out / "P2_P3_affect_probes.csv", index=False, float_format="%.4f")

    if "P4" not in skip:
        rows = []
        for v, Xv in (("raw", X), ("centred_unlabelled", centre_unlabelled(X, S))):
            obs = clip_probe(Xv, T, S)
            null = Parallel(n_jobs=a.n_jobs)(delayed(clip_probe)(Xv, T, S, np.random.default_rng(30_000 + j))
                                             for j in range(a.n_perm_clip))
            null_mean = np.array([np.mean(list(d.values())) for d in null])
            m = float(np.mean(list(obs.values())))
            rows.append({"version": v, "mean_acc": m, "chance": 1 / 40,
                         "null_mean": null_mean.mean(), "null_p95": np.percentile(null_mean, 95),
                         "p_empirical": (1 + np.sum(null_mean >= m)) / (1 + len(null_mean)),
                         **{f"acc_{s}": obs[s] for s in sorted(obs)}})
            print(rows[-1]["version"], m, rows[-1]["p_empirical"], flush=True)
        pd.DataFrame(rows).to_csv(out / "P4_clip_identity.csv", index=False, float_format="%.4f")

    if "D" not in skip:
        if not a.ratings:
            print("drift check skipped: pass --ratings participant_ratings.csv")
        else:
            d = drift(X, Y, S, T, a.ratings, a.n_shuffle_drift, a.n_jobs)
            d.to_csv(out / "D_drift_per_participant.csv", index=False, float_format="%.4f")
            summ = {"n": len(d), "median_rho": d.rho_embedding_position.median(),
                    "q25": d.rho_embedding_position.quantile(.25),
                    "q75": d.rho_embedding_position.quantile(.75),
                    "n_positive": int((d.rho_embedding_position > 0).sum()),
                    "n_above_null_p95": int((d.rho_embedding_position > d.null_p95).sum()),
                    "n_p_below_0.05": int((d.p_empirical < .05).sum()),
                    "wilcoxon_obs_vs_nullmean_p": float(wilcoxon(d.rho_embedding_position, d.null_mean).pvalue)}
            for t in ("val", "aro", "dom", "lik"):
                col = d[f"rho_{t}_position"].dropna()
                summ[f"{t}_label_position_median"] = col.median()
                summ[f"{t}_label_position_n_pos"] = int((col > 0).sum())
                summ[f"{t}_label_position_n"] = int(len(col))
            pd.Series(summ).to_csv(out / "D_drift_summary.csv", header=["value"])
            print(pd.Series(summ).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
