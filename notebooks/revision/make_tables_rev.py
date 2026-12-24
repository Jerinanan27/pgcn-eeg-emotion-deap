"""
make_tables_rev.py
==================
LaTeX tables of the revised manuscript, written from the outputs of aggregate_stats.py
(--stats) and probes_v2.py (--probes).

  python make_tables_rev.py --stats rev_stats --probes rev_out/probes --out tables
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ["val", "aro", "dom", "lik", "quad"]
TN = {"val": "Valence", "aro": "Arousal", "dom": "Dominance", "lik": "Liking", "quad": "Quadrant"}
W0, L0, LV = "32s_full_orig_bal", "trans_bal_p22_full_orig", "none_bal_p22_full_orig"


def f3(x):
    return "--" if pd.isna(x) else f"${x:.3f}$"


def fp(p):
    """p-value for a table cell: three decimals, or <0.001."""
    return "<0.001" if p < 0.0005 else f"{p:.3f}"


def star(p):
    if pd.isna(p):
        return ""
    return "^{**}" if p < .01 else ("^{*}" if p < .05 else "")


def load(stats):
    S = pd.read_csv(Path(stats) / "summary_models.csv")
    P = pd.read_csv(Path(stats) / "paired_tests.csv")
    return S, P


def msd(S, prot, tag, model, task, level="trial", complete=True):
    x = S[(S.protocol == prot) & (S.model == model) & (S.task == task) & (S.level == level) &
          (S.complete_classes == complete) & ((S.tag == tag) | (model == "majority"))]
    if x.empty:
        return np.nan, np.nan, 0
    r = x.iloc[0]
    return r["mean"], r["sd"], int(r["n"])


def pval(P, fam, a, b, task):
    x = P[(P.family == fam) & (P.a == a) & (P.b == b) & (P.task == task)]
    return x.iloc[0] if len(x) else None


def table_main(S, P, out, level="trial", suffix=""):
    rows = [("within", [("Majority baseline", "*", "majority"), ("EEG-only PGCN", W0, "eeg"),
                        ("Video-only", W0, "video"), ("Early fusion", W0, "early"),
                        ("Late fusion", W0, "late"), ("Linear EEG", W0, "lin_eeg"),
                        ("Linear video", W0, "lin_video"), ("Linear EEG + video", W0, "lin_eegvideo")]),
            ("loso", [("Majority baseline", "*", "majority"), ("EEG-only PGCN", L0, "eeg"),
                      ("Video-only", LV, "video"), ("Early fusion", L0, "early"),
                      ("Late fusion", L0, "late"), ("Linear EEG", L0, "lin_eeg"),
                      ("Linear video", LV, "lin_video"), ("Linear EEG + video", L0, "lin_eegvideo")])]
    fam = {"within": f"within_vs_majority_{level}", "loso": f"loso_vs_majority_{level}"}
    lines = []
    for prot, items in rows:
        lines.append(r"\multicolumn{6}{l}{\textit{" + ("Within-participant (3 repeats of 5-fold cross-validation)"
                                                       if prot == "within" else
                                                       "Leave-one-subject-out (22 participants)") + r"}}\\")
        for name, tag, model in items:
            if level == "window" and model.startswith("lin_"):
                continue
            cells = [name]
            for t in TASKS:
                m, sd, n = msd(S, prot, tag, model, t, level)
                if np.isnan(m):
                    cells.append("--"); continue
                s = ""
                if model != "majority":
                    r = pval(P, fam[prot], f"{model}@{tag}", "majority@*", t)
                    s = star(r["p_bh"]) if r is not None else ""
                cells.append(f"${m:.3f}\\pm{sd:.3f}{s}$")
            lines.append(" & ".join(cells) + r"\\")
        lines.append(r"\midrule")
    lines = lines[:-1]
    body = "\n".join(lines)
    return body


def write_main(S, P, out):
    body = table_main(S, P, out, "trial")
    tex = r"""\begin{table}[t]
\centering
\caption{Trial-level balanced accuracy (mean $\pm$ SD over the 22 participants with facial video). Each trial's prediction is the class with the highest mean probability over its 29 windows. Within participants, every trial was tested once in each of three repeats of stratified 5-fold cross-validation, and each participant's score is the mean over repeats; under leave-one-subject-out, models were trained on 17 and selected on 4 other participants and tested on all 40 trials of the held-out participant. Majority-class baseline: within participants, the most frequent class of each fold's training and validation trials, which can differ slightly from 0.50 or 0.25 because the majority changes between folds; under leave-one-subject-out, a constant-class prediction, which scores exactly 0.50 (binary tasks) or 0.25 (quadrant) because all 22 participants have every class of every task among their 40 ratings. EEG features under leave-one-subject-out were z-scored with each participant's own 40-trial statistics without labels. Asterisks: model differs from the majority baseline (two-sided Wilcoxon signed-rank test over participants, Benjamini-Hochberg corrected within each protocol across models and tasks; $^{*}p_{\mathrm{BH}}<0.05$, $^{**}p_{\mathrm{BH}}<0.01$). Window-level results: Supplementary Table~S2.}
\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lccccc}
\toprule
Model & Valence & Arousal & Dominance & Liking & Quadrant \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (out / "table1_main.tex").write_text(tex)
    body = table_main(S, P, out, "window")
    tex = r"""\begin{table}[h]
\centering
\caption{Window-level balanced accuracy (mean $\pm$ SD over the 22 participants), computed over all test windows of each participant and averaged over repeats. Same models, partitions and corrections as Table~\ref{tab:main}; the linear comparators operate on trial-averaged features and have no window-level predictions.}
\label{tab:s_window}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lccccc}
\toprule
Model & Valence & Arousal & Dominance & Liking & Quadrant \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (out / "tabS_window.tex").write_text(tex)


def cell(r):
    if r is None:
        return "-- & --"
    return (f"${r['mean_diff']:.3f}$ (${r['ci_lo']:.3f}$, ${r['ci_hi']:.3f}$) & "
            f"${fp(r['p_bh'])}{star(r['p_bh'])}$")


def write_modality(S, P, out, level="trial"):
    specs = [("Early $-$ EEG", ("early", W0, "eeg", W0), ("early", L0, "eeg", L0)),
             ("Late $-$ EEG", ("late", W0, "eeg", W0), ("late", L0, "eeg", L0)),
             ("Early $-$ video", ("early", W0, "video", W0), ("early", L0, "video", LV)),
             ("Late $-$ video", ("late", W0, "video", W0), ("late", L0, "video", LV)),
             ("Video $-$ EEG", ("video", W0, "eeg", W0), ("video", LV, "eeg", L0)),
             ("Early $-$ late", ("early", W0, "late", W0), ("early", L0, "late", L0))]
    lines = []
    for t in TASKS:
        for k, (name, w, l) in enumerate(specs):
            rw = pval(P, f"within_modality_{level}", f"{w[0]}@{w[1]}", f"{w[2]}@{w[3]}", t)
            rl = pval(P, f"loso_modality_{level}", f"{l[0]}@{l[1]}", f"{l[2]}@{l[3]}", t)
            lines.append((TN[t] if k == 0 else "") + f" & {name} & " + cell(rw) + " & " + cell(rl) + r"\\")
        lines.append(r"\addlinespace")
    lines = lines[:-1]
    lab = "tab:modality" if level == "trial" else "tab:s_modality_window"
    cap = ("Paired modality comparisons (trial-level balanced accuracy, 22 participants). " if level == "trial"
           else "Paired modality comparisons at window level (same design as Table~\\ref{tab:modality}). ")
    tex = (r"""\begin{table}[t]
\centering
\caption{""" + cap + r"""$\Delta$: mean paired difference over participants with pointwise 95\% bootstrap confidence interval (5,000 resamples of participants, not adjusted for multiplicity); $p_{\mathrm{BH}}$: two-sided Wilcoxon signed-rank test, Benjamini-Hochberg corrected across the 30 comparisons of each protocol separately (6 contrasts $\times$ 5 tasks). The leave-one-subject-out video-only model does not use EEG normalisation. $^{*}p_{\mathrm{BH}}<0.05$, $^{**}p_{\mathrm{BH}}<0.01$.}
\label{""" + lab + r"""}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llcccc}
\toprule
 & & \multicolumn{2}{c}{Within-participant} & \multicolumn{2}{c}{Leave-one-subject-out} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Task & Contrast & $\Delta$ (95\% CI) & $p_{\mathrm{BH}}$ & $\Delta$ (95\% CI) & $p_{\mathrm{BH}}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    (out / ("table2_modality.tex" if level == "trial" else "tabS_modality_window.tex")).write_text(tex)


def write_sensitivity(S, P, out):
    specs = [("No 45--60\\,Hz features or placeholder (17 features)", "32s_nohg_orig_bal", "eeg", "32s_full_orig_bal", "eeg", "3"),
             ("Symmetric electrode regions", "32s_full_sym_bal", "eeg", W0, "eeg", "1"),
             ("Structural graph only (no functional GATv2)", W0, "eeg_struct", W0, "eeg", "1"),
             ("60-s EEG, EEG-only", "60s_full_orig_bal", "eeg", W0, "eeg", "1"),
             ("60-s EEG, early fusion", "60s_full_orig_bal", "early", W0, "early", "1"),
             ("60-s EEG, late fusion", "60s_full_orig_bal", "late", W0, "late", "1"),
             ("60-s EEG: early fusion $-$ EEG-only", "60s_full_orig_bal", "early", "60s_full_orig_bal", "eeg", "1"),
             ("60-s EEG: late fusion $-$ EEG-only", "60s_full_orig_bal", "late", "60s_full_orig_bal", "eeg", "1"),
             ("60-s EEG: early fusion $-$ video-only", "60s_full_orig_bal", "early", W0, "video", "1"),
             ("60-s EEG: late fusion $-$ video-only", "60s_full_orig_bal", "late", W0, "video", "1")]
    lines = []
    for name, ta, ma, tb, mb, rep in specs:
        cells = [name, rep]
        for t in TASKS:
            r = pval(P, "sensitivity_trial", f"{ma}@{ta}", f"{mb}@{tb}", t)
            cells.append("--" if r is None else f"${r['mean_diff']:+.3f}{star(r['p_bh'])}$")
        lines.append(" & ".join(cells) + r"\\")
    tex = r"""\begin{table}[h]
\centering
\caption{Within-participant sensitivity analyses (trial-level balanced accuracy, 22 participants). Entries are mean paired differences from the primary configuration of the same model (first six rows) or between models in the 60-s configuration; comparisons use only the repeats both configurations share (column R). Benjamini-Hochberg correction across the 70 sensitivity comparisons of both protocols (50 within-participant, 20 leave-one-subject-out, Supplementary Table~\ref{tab:s_loso}); $^{*}p_{\mathrm{BH}}<0.05$. Means of every configuration are in the released results.}
\label{tab:s_sensitivity}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{p{5.2cm}cccccc}
\toprule
Comparison & R & Val & Aro & Dom & Lik & Quad \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (out / "tabS_sensitivity.tex").write_text(tex)


def write_loso_variants(S, P, stats, out):
    ph = pd.read_csv(Path(stats) / "predicted_high_share.csv")
    ep = pd.read_csv(Path(stats) / "selected_epochs.csv")
    cal = pd.read_csv(Path(stats) / "loso_calibration_subsets_raw.csv")
    cal = cal[cal.complete]
    V = pd.read_csv(Path(stats) / "loso_variants_vs_majority.csv")   # loso_variants_vs_baseline.py
    PB = P[P.family == "loso_vs_majority_trial"]

    def min_p(model, tag, config=None):
        if config is None:
            x = PB[PB.a == f"{model}@{tag}"]
        else:
            x = V[V.config == config]
        return "--" if x.empty else f"${fp(x.p_bh.min())}$"

    IND = "induct_bal_p22_full_orig"
    rows = [("EEG-only, own 40 trials, balanced loss (primary)", L0, "eeg", None),
            ("EEG-only, own 40 trials, unweighted loss", "trans_unw_p22_full_orig", "eeg", "EEG-only, unweighted loss"),
            ("EEG-only, source-pooled statistics (inductive)", IND, "eeg", "EEG-only, inductive"),
            ("Early fusion, own 40 trials", L0, "early", None),
            ("Late fusion, own 40 trials", L0, "late", None),
            ("Late fusion, source-pooled statistics (inductive)", IND, "late", "Late fusion, inductive"),
            ("Video-only (no EEG normalisation)", LV, "video", None),
            ("Linear EEG, own 40 trials", L0, "lin_eeg", None),
            ("Linear EEG, source-pooled statistics (inductive)", IND, "lin_eeg", "Linear EEG, inductive")]
    lines = []
    for name, tag, model, cfg in rows:
        cells = [name]
        for t in TASKS:
            m, sd, n = msd(S, "loso", tag, model, t)
            cells.append(f"${m:.3f}$")
        x = ph[(ph.protocol == "loso") & (ph.tag == tag) & (ph.model == model) & (ph.level == "window")]
        share = ("/".join(f"{x[x.task == t].share_pred_high.values[0]:.2f}" for t in ("val", "aro", "dom", "lik"))
                 if not x.empty else "--")
        e = ep[(ep.protocol == "loso") & (ep.tag == tag) & (ep.model == model)]
        ept = (f"{e.best_epoch_median.iloc[0]:.0f} ({e.best_epoch_q25.iloc[0]:.0f}--{e.best_epoch_q75.iloc[0]:.0f})"
               if not e.empty else "--")
        cells += [share, ept, min_p(model, tag, cfg)]
        lines.append(" & ".join(cells) + r"\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\textit{Trained primary models, target re-normalised with 10 label-free random 28-trial subsets}}\\")
    MN = {"eeg": "EEG-only", "early": "Early fusion", "late": "Late fusion"}
    for m in ("eeg", "early", "late"):
        for lab, col, cl in (("all 40 trials", "ba_all40", "all 40 trials"),
                             ("12 non-calibration trials", "ba_noncalib", "12 non-calibration trials")):
            x = cal[(cal.tag == L0) & (cal.model == m)].groupby(["task", "subject"])[col].mean().groupby("task").mean()
            lines.append(" & ".join([f"{MN[m]}, scored on {lab}"] + [f"${x[t]:.3f}$" for t in TASKS] +
                                    ["", "", min_p(m, L0, f"{m}, random calibration, {cl}")]) + r"\\")
    true = ph[(ph.protocol == "loso") & (ph.tag == L0) & (ph.model == "eeg") & (ph.level == "window")]
    tshare = "/".join(f"{true[true.task == t].share_true_high.values[0]:.2f}" for t in ("val", "aro", "dom", "lik"))
    tex = r"""\begin{table}[h]
\centering
\caption{Leave-one-subject-out variants (trial-level balanced accuracy, mean over 22 participants). ``Own 40 trials'': every participant's EEG features z-scored with its own statistics over all 40 trials, without labels (transductive); ``source-pooled'': all participants z-scored with pooled statistics of the 17 training participants (no target data). Predicted high: share of test windows predicted ``high'' for valence/arousal/dominance/liking (observed share of high-rated trials: """ + tshare + r"""); epoch: median (interquartile range) of the selected epoch. Calibration rows re-normalise the held-out participant of the trained primary EEG-only, early-fusion and late-fusion models with 10 random 28-trial subsets chosen without labels (mean over subsets). Inductive normalisation was run for the EEG-only, late-fusion and linear EEG models only, and the unweighted loss for the EEG-only model only. Last column: smallest $p_{\mathrm{BH}}$ over the five tasks for the comparison with the majority-class baseline (primary rows: family of Table~\ref{tab:main}; other rows: a separate family of 50 comparisons, two-sided Wilcoxon signed-rank tests, Benjamini-Hochberg corrected). No configuration differs from the baseline. The retrained network variants (EEG-only and late fusion with inductive normalisation, EEG-only with unweighted loss) do not differ from their primary configurations, and late fusion does not differ from EEG-only under inductive normalisation (smallest $p_{\mathrm{BH}}=0.24$; correction family of Supplementary Table~\ref{tab:s_sensitivity}). The linear and calibration variants were compared with the baseline only.}
\label{tab:s_loso}
\footnotesize
\setlength{\tabcolsep}{1.5pt}
\begin{tabular}{p{4.3cm}cccccccc}
\toprule
Configuration & Val & Aro & Dom & Lik & Quad & Predicted high & Epoch & $p_{\mathrm{BH}}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (out / "tabS_loso_variants.tex").write_text(tex)


def write_setting(P, out):
    x = P[P.family == "setting_difference_trial"]
    lines = []
    for fm, nm in (("early", "Early fusion"), ("late", "Late fusion")):
        for t in TASKS:
            r = x[(x.a == f"{fm}-eeg within") & (x.task == t)]
            if len(r):
                r = r.iloc[0]
                lines.append(f"{nm if t == 'val' else ''} & {TN[t]} & ${r['mean_diff']:.3f}$ (${r['ci_lo']:.3f}$, ${r['ci_hi']:.3f}$) & ${fp(r['p_bh'])}{star(r['p_bh'])}$\\\\")
    tex = r"""\begin{table}[h]
\centering
\caption{Direct test of whether the fusion benefit differs between protocols. For each participant, the fusion-minus-EEG difference in trial-level balanced accuracy within participants minus the same difference under leave-one-subject-out; 22 participants, Wilcoxon signed-rank test, Benjamini-Hochberg corrected over the 10 comparisons. The two protocols differ in training data and model size, so this estimates the difference between the evaluated protocols, not a property of a single model.}
\label{tab:s_setting}
\footnotesize
\begin{tabular}{llcc}
\toprule
Fusion & Task & $\Delta_{\mathrm{within}}-\Delta_{\mathrm{LOSO}}$ (95\% CI) & $p_{\mathrm{BH}}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (out / "tabS_setting.tex").write_text(tex)


def write_linear(P, out):
    specs = [("within", "Linear EEG $-$ EEG-only PGCN", "lin_eeg", W0, "eeg", W0),
             ("within", "Linear video $-$ video-only network", "lin_video", W0, "video", W0),
             ("within", "Linear EEG + video $-$ linear video", "lin_eegvideo", W0, "lin_video", W0),
             ("within", "Linear EEG + video $-$ linear EEG", "lin_eegvideo", W0, "lin_eeg", W0),
             ("within", "Linear EEG without 45--60\\,Hz $-$ linear EEG", "lin_eeg_nohg", W0, "lin_eeg", W0),
             ("loso", "Linear EEG $-$ EEG-only PGCN", "lin_eeg", L0, "eeg", L0),
             ("loso", "Linear video $-$ video-only network", "lin_video", LV, "video", LV),
             ("loso", "Linear EEG + video $-$ linear EEG", "lin_eegvideo", L0, "lin_eeg", L0)]
    lines = []
    for prot, name, ma, ta, mb, tb in specs:
        cells = [("W" if prot == "within" else "L"), name]
        for t in TASKS:
            r = pval(P, "linear_comparators_trial", f"{ma}@{ta}", f"{mb}@{tb}", t)
            cells.append("--" if r is None else f"${r['mean_diff']:+.3f}{star(r['p_bh'])}$")
        lines.append(" & ".join(cells) + r"\\")
    tex = r"""\begin{table}[h]
\centering
\caption{Regularised linear comparators (L2 logistic regression on trial-averaged EEG features and/or the trial video embedding, class-balanced, $C$ chosen on the validation data; same partitions and scoring as the networks). Entries: mean paired difference in trial-level balanced accuracy (22 participants); W: within-participant, L: leave-one-subject-out. Benjamini-Hochberg correction over all 40 comparisons; $^{*}p_{\mathrm{BH}}<0.05$, $^{**}p_{\mathrm{BH}}<0.01$.}
\label{tab:s_linear}
\footnotesize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lp{4.4cm}ccccc}
\toprule
 & Comparison & Val & Aro & Dom & Lik & Quad \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (out / "tabS_linear.tex").write_text(tex)


def write_probes(probes, out):
    pr = Path(probes)
    p1 = pd.read_csv(pr / "P1_identity.csv", index_col=0)
    m = p1.loc["mean"]
    d = pd.read_csv(pr / "P2_P3_affect_probes.csv")
    lines = []
    for probe, title in (("P2_seen", "Seen participants, unseen trials (released 28/6/6 split)"),
                         ("P3_unseen", "Unseen participants (leave-one-subject-out)")):
        lines.append(r"\multicolumn{6}{l}{\textit{" + title + r"}}\\")
        for t in TASKS:
            for k, v in enumerate(("raw", "centred_train") if probe == "P2_seen" else ("raw", "centred_unlabelled")):
                r = d[(d.probe == probe) & (d.task == t) & (d.version == v)].iloc[0]
                vn = {"raw": "Raw", "centred_train": "Centred (training trials)",
                      "centred_unlabelled": "Centred (all 40, unlabelled)"}[v]
                nul = "--" if pd.isna(r.get("null_pooled_p95")) else f"${r['null_pooled_p95']:.3f}$"
                pp = "--" if pd.isna(r.get("p_pooled")) else f"${fp(r['p_pooled'])}$"
                lines.append(f"{TN[t] if k == 0 else ''} & {vn} & ${r['bacc_pooled']:.3f}$ & ${r['bacc_per_participant']:.3f}$ & {nul} & {pp}\\\\")
    c = pd.read_csv(pr / "P4_clip_identity.csv")
    tex = (r"""\begin{table}[h]
\centering
\caption{Logistic-regression probes on the frozen ViT-B/16 trial embeddings of the 22 participants with facial video (exploratory). Identity (22 classes, 5-fold cross-validation, mean of 5 seeds): raw """ +
           f"{m['raw']:.3f}" + r"""; centred with each participant's mean over its trials in the training folds only, """ +
           f"{m['centred_in_fold']:.3f}" + r""" (chance 0.045; once each participant's mean is removed from the training data a linear probe can no longer use mean differences, so this value is at chance by construction); centred with the released training-trial means before cross-validation, as in the submitted version (transductive diagnostic), """ +
           f"{m['centred_transductive']:.3f}" + r""". Affect probes: balanced accuracy pooled over test trials and averaged per participant; permutation reference with labels shuffled only among each participant's fitted trials (seen participants, 500 permutations) or within each training participant (unseen participants, 100 permutations); computed for valence, arousal and quadrant. Clip identity (40 classes, leave-one-subject-out): raw """ +
           f"{c.iloc[0]['mean_acc']:.3f}" + r""" (permutation null 95th percentile """ + f"{c.iloc[0]['null_p95']:.3f}" + r""", $p=""" + f"{c.iloc[0]['p_empirical']:.2f}" + r"""$), centred """ +
           f"{c.iloc[1]['mean_acc']:.3f}" + r""" ($p=""" + f"{c.iloc[1]['p_empirical']:.2f}" + r"""$); the null relabels the clips with an independent permutation in every participant (50 permutations), preserving participant structure while breaking the shared-stimulus correspondence; chance 0.025.}
\label{tab:probes}
\footnotesize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llcccc}
\toprule
Task & Embedding & Pooled & Per participant & Null 95th pct. & $p_{\mathrm{perm}}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    (out / "tabS_probes.tex").write_text(tex)
    ds = pd.read_csv(pr / "D_drift_summary.csv", index_col=0)["value"]
    dp = pd.read_csv(pr / "D_drift_per_participant.csv")
    lab = []
    for t in ("val", "aro", "dom", "lik"):
        col = dp[f"rho_{t}_position"].dropna()
        lab.append(f"{TN[t]} label vs. presentation position & ${col.median():+.3f}$ (${col.quantile(.25):+.3f}$, ${col.quantile(.75):+.3f}$) & {int((col > 0).sum())}/{len(col)} & --\\\\")
    tex = (r"""\begin{table}[h]
\centering
\caption{Session-drift check on the 22 participants with facial video (exploratory). Presentation position is the order in which each participant viewed the 40 clips (official DEAP ratings file). The embedding row reports the participant-specific Spearman correlation between cross-validated ridge predictions and true position; because cross-validated regression is biased below zero under the null, each participant's value is compared with 1,000 position shuffles evaluated on the same folds. Values: median (interquartile range) over participants.}
\label{tab:drift}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccc}
\toprule
Quantity & Median (IQR) & Positive & Above own null 95th pct. \\
\midrule
""" + f"Embedding predicts position & ${dp.rho_embedding_position.median():+.3f}$ (${dp.rho_embedding_position.quantile(.25):+.3f}$, ${dp.rho_embedding_position.quantile(.75):+.3f}$) & {int((dp.rho_embedding_position > 0).sum())}/22 & {int((dp.rho_embedding_position > dp.null_p95).sum())}/22\\\\\n" +
           f"Shuffled-position reference (participant null mean) & ${dp.null_mean.median():+.3f}$ & -- & --\\\\\n" +
           "\n".join(lab) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    (out / "tabS_drift.tex").write_text(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--out", default="tables")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    S, P = load(a.stats)
    write_main(S, P, out)
    write_modality(S, P, out, "trial")
    write_modality(S, P, out, "window")
    write_sensitivity(S, P, out)
    write_loso_variants(S, P, a.stats, out)
    write_setting(P, out)
    write_linear(P, out)
    write_probes(a.probes, out)
    print("tables written to", out)


if __name__ == "__main__":
    main()
