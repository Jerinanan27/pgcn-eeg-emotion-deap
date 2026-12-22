"""
run_within.py
=============
Within-participant experiments with repeated, trial-grouped, stratified 5-fold
cross-validation (R1.4, R2.4, R3.6). Every trial of a participant is tested once per repeat,
so each participant is scored on all 40 trials instead of 6.

For each participant, repeat and fold, all requested models (EEG-only, video-only, early
fusion, late fusion) use the SAME training, validation and test trials, the SAME
normalisation (statistics of that fold's training trials), the SAME seed, the SAME
learning-rate grid and the SAME selection rule (validation balanced accuracy).

Outputs (one folder per participant x repeat x fold x model, so runs can be resumed and
split across Kaggle accounts):
  <out>/within/<tag>/<model>/<subject>/r<repeat>_f<fold>/
      pred_trials.csv   one row per test trial: labels and trial-averaged probabilities
      pred_windows.npz  window-level probabilities
      log.csv           learning curves (every epoch, every learning rate)
      done.json         selected learning rate and epoch, timing, invariance check
tag = <duration>_<features>_<regions>_<loss>, e.g. 32s_full_orig_bal (primary analysis)

Examples
  python run_within.py --subjects s01-s06                       # primary, 4 models, 3 repeats
  python run_within.py --subjects s01-s06 --models eeg --feat nohg      # without 45-60 Hz + zero
  python run_within.py --subjects s01-s06 --models eeg --regions sym    # symmetric regions
  python run_within.py --subjects s01-s06 --models eeg,early,late --duration 60s --repeats 0
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_data import (TASKS, NCLS, VIDEO_SUBJECTS, ALL_SUBJECTS, load_cache, norm_stats,
                      make_graphs, within_folds, parse_subjects, find_fusion_dir, save_environment,
                      session_start)
from rev_train import fit_select, predict, trial_table, invariance_check


def write_unit(unit, rows, probs, graphs, log_rows, info):
    unit.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(unit / "pred_trials.csv", index=False, float_format="%.6f")
    np.savez_compressed(unit / "pred_windows.npz",
                        trial=np.array([int(g.trial_id) for g in graphs]),
                        window=np.array([int(g.window_id) for g in graphs]),
                        y=torch.cat([g.y for g in graphs], 0).numpy(),
                        **{f"p_{t}": probs[t] for t in TASKS})
    pd.DataFrame(log_rows).to_csv(unit / "log.csv", index=False, float_format="%.5f")
    json.dump(info, open(unit / "done.json", "w"), indent=2)      # written last = completed


def trial_rows(meta, trials, yt, pt, has_video):
    rows = []
    for j, t in enumerate(trials):
        r = dict(meta, trial=int(t), has_video=bool(has_video[t]))
        for i, k in enumerate(TASKS):
            r[f"y_{k}"] = int(yt[j, i])
            for c in range(NCLS[k]):
                r[f"p_{k}_{c}"] = float(pt[k][j, c])
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="s01-s22")
    ap.add_argument("--models", default="eeg,video,early,late")
    ap.add_argument("--repeats", default="0,1,2")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--duration", default="32s", choices=["32s", "60s"])
    ap.add_argument("--feat", default="full", choices=["full", "nohg"])
    ap.add_argument("--regions", default="orig", choices=["orig", "sym"])
    ap.add_argument("--loss", default="bal", choices=["bal", "unw"])
    ap.add_argument("--lrs", default="1e-4,3e-4")
    ap.add_argument("--out", default="/kaggle/working/rev_out")
    ap.add_argument("--cache", default="/tmp/rev_cache")
    ap.add_argument("--fus_dir", default=None)
    ap.add_argument("--h5", default=None)
    ap.add_argument("--done_dirs", default="",
                    help="comma list of earlier output folders (e.g. a previous Kaggle version added "
                         "as input); units already finished there are skipped")
    ap.add_argument("--bs", type=int, default=None,
                    help="training batch size (default: released value, 32 within / 16 LOSO)")
    ap.add_argument("--max_epochs", type=int, default=None, help="debug only")
    ap.add_argument("--time_limit_h", type=float, default=10.5,
                    help="stop starting new units this many hours after the session started "
                         "(Kaggle limit 12 h, leave time for saving)")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    subjects = parse_subjects(a.subjects, VIDEO_SUBJECTS)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    repeats = [int(r) for r in a.repeats.split(",")]
    folds_run = [int(f) for f in a.folds.split(",")]
    lrs = [float(x) for x in a.lrs.split(",")]
    tag = f"{a.duration}_{a.feat}_{a.regions}_{a.loss}"
    assert set(models) <= {"eeg", "eeg_struct", "video", "early", "late"}, models
    fus_dir = a.fus_dir or str(find_fusion_dir())
    roots = [a.out] + [d for d in a.done_dirs.split(",") if d]
    roots = [str(p) for d in roots for p in ([Path(d)] + list(Path(d).rglob("rev_out")))]
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    save_environment(a.out)
    t_start = session_start()
    run_start = time.time()
    print(f"device={dev}  tag={tag}  models={models}  subjects={subjects}  repeats={repeats}  "
          f"lrs={lrs}", flush=True)

    for subj in subjects:
        sm = [m for m in models if m in ("eeg", "eeg_struct") or subj in VIDEO_SUBJECTS]
        if len(sm) < len(models):
            print(f"  {subj}: no facial video, running only {sm}", flush=True)
        if not sm:
            continue

        def finished(m, r, f):
            return any((Path(d) / "within" / tag / m / subj / f"r{r}_f{f}" / "done.json").exists()
                       for d in roots)
        if all(finished(m, r, f) for m in sm for r in repeats for f in folds_run):
            print(f"  [done] {subj}", flush=True); continue
        if (time.time() - t_start) / 3600 > a.time_limit_h:
            print("Session time limit reached; run the notebook again to continue.", flush=True)
            return
        cache = load_cache(subj, a.duration, a.cache, fus_dir=fus_dir, h5_path=a.h5)
        quad = cache["y"][:, 4].numpy()
        has_video = cache["has_video"].numpy()
        for r in repeats:
            folds = within_folds(quad, r)
            for f in folds_run:
                tr, vl, te = folds[f]
                todo = [m for m in sm if not finished(m, r, f)]
                if not todo:
                    continue
                if (time.time() - t_start) / 3600 > a.time_limit_h:
                    print("Session time limit reached; run the notebook again to continue.", flush=True)
                    return
                stats = norm_stats(cache["feat"], tr)
                g_tr = make_graphs(cache, tr, stats, a.feat, a.regions)
                g_vl = make_graphs(cache, vl, stats, a.feat, a.regions)
                g_te = make_graphs(cache, te, stats, a.feat, a.regions)
                seed = 10000 * r + 100 * f + int(subj[1:])
                for m in todo:
                    t0 = time.time()
                    model, info, log_rows = fit_select(
                        m, "within", g_tr, [g_vl], lrs, seed, dev, feat_set=a.feat,
                        regions=a.regions, class_balanced=(a.loss == "bal"),
                        max_epochs=a.max_epochs, tag=tag, batch_size=a.bs)
                    probs = predict(model, g_te, dev)
                    trials, yt, pt = trial_table(probs, g_te)
                    meta = dict(protocol="within", tag=tag, model=m, subject=subj, repeat=r,
                                fold=f, calib="fold_train", in_calib=False)
                    rows = trial_rows(meta, trials, yt, pt, has_video)
                    info.update(meta, seed=seed, train_trials=tr.tolist(), val_trials=vl.tolist(),
                                test_trials=te.tolist(), n_train_windows=len(g_tr))
                    if m != "video" and r == repeats[0] and f == folds_run[0]:
                        info["invariance"] = invariance_check(model, g_te, g_vl, dev)
                    write_unit(Path(a.out) / "within" / tag / m / subj / f"r{r}_f{f}",
                               rows, probs, g_te, log_rows, info)
                    ba = [np.mean([np.mean((pt[k].argmax(1) == yt[:, i])[yt[:, i] == c])
                                   for c in np.unique(yt[:, i])]) for i, k in enumerate(TASKS)]
                    print(f"  {subj} r{r} f{f} {m:5s} lr={info['lr']:.0e} ep={info['best_epoch']:3d}"
                          f" val={info['val_score']:.3f} test-trial BA "
                          + " ".join(f"{k}={b:.2f}" for k, b in zip(TASKS, ba))
                          + f"  ({time.time() - t0:.0f}s)", flush=True)
                    del model
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
    print(f"Finished in {(time.time() - run_start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
