"""
make_figures_rev.py
===================
Result figures of the revised manuscript, drawn from the outputs of
aggregate_stats.py (--stats) and probes_v2.py (--probes). CPU only.

  fig3_within.pdf         within-participant trial-level balanced accuracy
  fig4_loso.pdf           LOSO trial-level balanced accuracy and predicted-high share
  fig6_probes.pdf         linear probes on the frozen ViT-B/16 embeddings
  figS5_curves.pdf        mean validation balanced accuracy by epoch

  python make_figures_rev.py --stats rev_stats --probes rev_out/probes --out figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

TASKS = ["val", "aro", "dom", "lik", "quad"]
TN = {"val": "Valence", "aro": "Arousal", "dom": "Dominance", "lik": "Liking", "quad": "Quadrant"}
W0, L0, LV, LU = ("32s_full_orig_bal", "trans_bal_p22_full_orig",
                  "none_bal_p22_full_orig", "trans_unw_p22_full_orig")
MODELS = [("eeg", "EEG"), ("video", "Video"), ("early", "Early"), ("late", "Late")]
COL = {"eeg": "#0072B2", "video": "#7B4F9E", "early": "#D55E00", "late": "#009E73"}
MARK = {"eeg": "o", "video": "D", "early": "s", "late": "^"}
INK, MUTED = "#1A1A1A", "#6B6B6B"

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "axes.titlelocation": "left", "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "tight",
}


def tag_of(prot, model):
    if prot == "within":
        return W0
    return LV if model == "video" else L0


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def participant_scores(R, prot, tag, model, task, level="trial"):
    x = R[(R.protocol == prot) & (R.tag == tag) & (R.model == model) & (R.task == task) & (R.level == level)]
    return x.groupby("subject").ba.mean()


def stars(p):
    return "" if pd.isna(p) or p >= .05 else ("**" if p < .01 else "*")


def model_panel(ax, R, P, prot, task, fam):
    rng = np.random.default_rng(1)
    tops = []
    for i, (m, _) in enumerate(MODELS):
        s = participant_scores(R, prot, tag_of(prot, m), m, task)
        ax.scatter(i + rng.uniform(-.13, .13, len(s)), s, s=5, color=COL[m], alpha=.35, lw=0, zorder=2)
        lo, hi = boot_ci(s)
        ax.plot([i, i], [lo, hi], color=COL[m], lw=1.2, zorder=3)
        ax.scatter([i], [s.mean()], s=22, marker=MARK[m], color=COL[m], edgecolor="white", lw=.5, zorder=4)
        tops.append(s.max())
    ch = .25 if task == "quad" else .5
    ax.axhline(ch, color=MUTED, lw=.7, ls=":", zorder=1)
    # fusion minus EEG stars
    for i, m in ((2, "early"), (3, "late")):
        r = P[(P.family == fam) & (P.a == f"{m}@{tag_of(prot, m)}") & (P.b == f"eeg@{tag_of(prot, 'eeg')}") & (P.task == task)]
        if len(r) and stars(r.p_bh.iloc[0]):
            ax.text(i, max(tops) + .03, stars(r.p_bh.iloc[0]), ha="center", va="bottom", fontsize=8, color=COL[m])
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([n for _, n in MODELS], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-.6, len(MODELS) - .4)
    ax.set_title(TN[task])


def fig_within(R, P):
    fig, axs = plt.subplots(1, 5, figsize=(7.2, 2.3), gridspec_kw={"wspace": .35})
    for ax, t in zip(axs, TASKS):
        model_panel(ax, R, P, "within", t, "within_modality_trial")
        ax.set_ylim((.0, .8) if t == "quad" else (.25, 1.05))
    axs[0].set_ylabel("Balanced accuracy (trial level)")
    return fig


def fig_loso(R, P):
    fig = plt.figure(figsize=(7.2, 4.4))
    gs = fig.add_gridspec(2, 5, wspace=.35, hspace=.75)
    for j, t in enumerate(TASKS):
        ax = fig.add_subplot(gs[0, j])
        model_panel(ax, R, P, "loso", t, "loso_modality_trial")
        ax.set_ylim((.0, .6) if t == "quad" else (.15, .95))
        if j == 0:
            ax.set_ylabel("Balanced accuracy (trial level)")
            ax.text(-.75, 1.12, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
    rng = np.random.default_rng(2)
    for j, t in enumerate(["val", "aro", "dom", "lik"]):
        ax = fig.add_subplot(gs[1, j])
        for i, (tag, nm, c) in enumerate(((LU, "Unweighted", "#8C8C8C"), (L0, "Balanced", COL["eeg"]))):
            x = R[(R.protocol == "loso") & (R.tag == tag) & (R.model == "eeg") & (R.task == t) & (R.level == "window")]
            s = x.groupby("subject").share_pred_high.mean()
            ax.scatter(i + rng.uniform(-.13, .13, len(s)), s, s=5, color=c, alpha=.45, lw=0)
            ax.plot([i - .25, i + .25], [s.mean()] * 2, color=c, lw=1.6)
        tr = x.groupby("subject").share_true_high.mean().mean()
        ax.axhline(tr, color=MUTED, lw=.7, ls="--")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Unweighted", "Balanced"], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-.6, 1.6); ax.set_ylim(-.04, 1.04); ax.set_title(TN[t])
        if j == 0:
            ax.set_ylabel("Share of windows\npredicted high")
            ax.text(-.75, 1.12, "b", transform=ax.transAxes, fontweight="bold", fontsize=9)
    lax = fig.add_subplot(gs[1, 4]); lax.axis("off")
    h = [Line2D([], [], color=MUTED, ls="--", lw=.7, label="Observed share\nof high ratings"),
         Line2D([], [], color=MUTED, ls=":", lw=.7, label="Chance (panel a)")]
    lax.legend(handles=h, loc="center left", borderaxespad=0)
    return fig


def fig_probes(probes):
    pr = Path(probes)
    idn = pd.read_csv(pr / "P1_identity.csv", index_col=0).loc["mean"]
    aff = pd.read_csv(pr / "P2_P3_affect_probes.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1, 1.5, 1.5], "wspace": .45})
    ax = axs[0]
    labs = ["Raw", "Centred\nin fold", "Centred\npre-CV"]
    vals = [idn["raw"], idn["centred_in_fold"], idn["centred_transductive"]]
    ax.bar(range(3), vals, color=["#4D4D4D", "#9A9A9A", "#BDBDBD"], width=.6, edgecolor=MUTED, lw=.5)
    for i, v in enumerate(vals):
        ax.text(i, v + .02, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(1 / 22, color=MUTED, lw=.7, ls=":")
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, rotation=45, ha="right", rotation_mode="anchor"); ax.set_ylim(0, 1.1)
    ax.set_ylabel("Identity accuracy (22 classes)"); ax.set_title("Participant identity")
    ax.text(-.5, 1.08, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
    for ax, probe, vers, title, let in (
            (axs[1], "P2_seen", ("raw", "centred_train"), "Seen participants, unseen trials", "b"),
            (axs[2], "P3_unseen", ("raw", "centred_unlabelled"), "Unseen participants", "c")):
        for k, t in enumerate(["val", "aro", "quad"]):
            for j, (v, c) in enumerate(zip(vers, ("#4D4D4D", "#9A9A9A"))):
                r = aff[(aff.probe == probe) & (aff.task == t) & (aff.version == v)].iloc[0]
                x = k + (j - .5) * .32
                ax.bar(x, r.bacc_pooled, width=.3, color=c, edgecolor=MUTED, lw=.5,
                       label=("Raw" if j == 0 else "Centred") if k == 0 else None)
                ax.plot([x - .15, x + .15], [r.null_pooled_p95] * 2, color=INK, lw=1.4,
                        label="Permutation null, 95th pct." if (k == 0 and j == 0) else None)
            ch = .25 if t == "quad" else .5
            ax.plot([k - .4, k + .4], [ch, ch], color=MUTED, lw=.7, ls=":")
        ax.set_xticks(range(3)); ax.set_xticklabels([TN[t] for t in ["val", "aro", "quad"]])
        ax.set_ylim(0, .9); ax.set_title(title)
        ax.set_ylabel("Balanced accuracy (pooled)")
        ax.text(-.22, 1.08, let, transform=ax.transAxes, fontweight="bold", fontsize=9)
    axs[2].legend(loc="upper right", fontsize=7, handlelength=1.2)
    return fig


def fig_curves(stats):
    L = pd.read_csv(Path(stats) / "learning_curves_mean.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"wspace": .3})
    for ax, prot, let in ((axs[0], "within", "a"), (axs[1], "loso", "b")):
        for m, nm in MODELS:
            x = L[(L.protocol == prot) & (L.tag == tag_of(prot, m)) & (L.model == m)].sort_values("epoch")
            if "n_runs" in x:  # epochs that at least half of the runs reached
                x = x[x.n_runs >= .5 * x.n_runs.max()]
            ax.plot(x.epoch, x.val_score, color=COL[m], lw=1.1, label=nm)
        ax.set_xlabel("Epoch"); ax.set_title("Within-participant" if prot == "within" else "Leave-one-subject-out")
        ax.text(-.15, 1.08, let, transform=ax.transAxes, fontweight="bold", fontsize=9)
    axs[0].set_ylabel("Validation balanced accuracy\n(mean of five tasks)")
    axs[1].legend(loc="lower right", ncol=2)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    plt.rcParams.update(STYLE)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = pd.read_csv(Path(a.stats) / "scores_participant_repeat.csv")
    P = pd.read_csv(Path(a.stats) / "paired_tests.csv")
    for name, fig in (("fig3_within.pdf", fig_within(R, P)), ("fig4_loso.pdf", fig_loso(R, P)),
                      ("fig6_probes.pdf", fig_probes(a.probes)), ("figS5_curves.pdf", fig_curves(a.stats))):
        fig.savefig(out / name); plt.close(fig); print(name)


if __name__ == "__main__":
    main()
