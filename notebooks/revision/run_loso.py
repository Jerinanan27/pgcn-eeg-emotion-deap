"""
run_loso.py
===========
Leave-one-subject-out experiments for the revision (R1.1, R1.2, R2.3, R3.2, R3.3, R3.9).

Changes from the released LOSO protocol, all pre-specified:
  * Selection: validation balanced accuracy on 4 held-out SOURCE participants (all 40 trials
    each), instead of positive-class F1 on validation trials of the training participants.
    Selection therefore measures transfer to people the model has not seen.
  * Loss: class-balanced cross-entropy (--loss bal, primary) or unweighted (--loss unw).
  * Normalisation without target labels:
      --norm trans  each participant (sources and target) z-scored with its own statistics
                    over all 40 trials, without labels (transductive, unlabelled target data).
                    The target is also scored after normalising with 10 random 28-trial
                    calibration subsets chosen without labels; predictions are kept for all
                    40 trials and flagged in_calib so calibration trials can be excluded.
      --norm induct all participants z-scored with pooled statistics of the training
                    participants only (strict inductive: nothing from the target is used).
  * Same source participants for every model type (--pool p22: the 22 participants with
    video, so no source has a zero video embedding; --pool p32 for EEG-only only).
  * Per-window band attention (predictions independent of the batch).

Outputs: <out>/loso/<tag>/<model>/<target>/{pred_trials.csv, pred_windows.npz, log.csv,
done.json}; tag = <norm>_<loss>_<pool>_<features>_<regions>; the video-only model does not
use EEG normalisation, so its tag is none_<loss>_<pool>_full_orig.

Examples
  python run_loso.py --targets s01-s06                        # primary: trans, bal, p22, 4 models
  python run_loso.py --targets s01-s06 --models eeg,late --norm induct
  python run_loso.py --targets s01-s06 --models eeg --loss unw
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev_data import (TASKS, VIDEO_SUBJECTS, ALL_SUBJECTS, load_cache, norm_stats, pooled_stats,
                      make_graphs, loso_split, parse_subjects, find_fusion_dir, save_environment,
                      session_start)
from rev_train import fit_select, predict, trial_table, invariance_check
from run_within import write_unit, trial_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="s01-s22")
    ap.add_argument("--models", default="eeg,video,early,late")
    ap.add_argument("--norm", default="trans", choices=["trans", "induct"])
    ap.add_argument("--loss", default="bal", choices=["bal", "unw"])
    ap.add_argument("--pool", default="p22", choices=["p22", "p32"])
    ap.add_argument("--feat", default="full", choices=["full", "nohg"])
    ap.add_argument("--regions", default="orig", choices=["orig", "sym"])
    ap.add_argument("--lrs", default="1e-4,3e-4")
    ap.add_argument("--n_calib", type=int, default=10)
    ap.add_argument("--calib_size", type=int, default=28)
    ap.add_argument("--out", default="/kaggle/working/rev_out")
    ap.add_argument("--cache", default="/tmp/rev_cache")
    ap.add_argument("--fus_dir", default=None)
    ap.add_argument("--done_dirs", default="",
                    help="comma list of earlier output folders (e.g. a previous Kaggle version added "
                         "as input); units already finished there are skipped")
    ap.add_argument("--bs", type=int, default=None,
                    help="training batch size (default: released value, 32 within / 16 LOSO)")
    ap.add_argument("--max_epochs", type=int, default=None, help="debug only")
    ap.add_argument("--time_limit_h", type=float, default=9.0,
                    help="stop starting new targets this many hours after the session started "
                         "(one target can take 1-2 h)")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    assert set(models) <= {"eeg", "eeg_struct", "video", "early", "late"}, models
    if a.pool == "p32":
        assert set(models) <= {"eeg", "eeg_struct"}, "--pool p32 is for EEG-only models (s23-s32 have no video)"
    pool = VIDEO_SUBJECTS if a.pool == "p22" else ALL_SUBJECTS
    targets = parse_subjects(a.targets, pool)
    assert set(targets) <= set(pool), f"targets must be in the {a.pool} pool"
    lrs = [float(x) for x in a.lrs.split(",")]
    fus_dir = a.fus_dir or str(find_fusion_dir())
    roots = [a.out] + [d for d in a.done_dirs.split(",") if d]
    roots = [str(p) for d in roots for p in ([Path(d)] + list(Path(d).rglob("rev_out")))]
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    save_environment(a.out)
    t_start = session_start()
    run_start = time.time()

    def tag_of(m):
        if m == "video":
            return f"none_{a.loss}_{a.pool}_full_orig"
        return f"{a.norm}_{a.loss}_{a.pool}_{a.feat}_{a.regions}"

    print(f"device={dev}  models={models}  targets={targets}  norm={a.norm}  loss={a.loss}  "
          f"pool={a.pool}  feat={a.feat}  regions={a.regions}  lrs={lrs}", flush=True)
    caches = {}

    def get(s):
        if s not in caches:
            caches[s] = load_cache(s, "32s", a.cache, fus_dir=fus_dir)
        return caches[s]

    for target in targets:
        todo = [m for m in models
                if not any((Path(d) / "loso" / tag_of(m) / m / target / "done.json").exists()
                           for d in roots)]
        if not todo:
            print(f"  [done] {target}", flush=True); continue
        if (time.time() - t_start) / 3600 > a.time_limit_h:
            print("Session time limit reached; run the notebook again to continue.", flush=True)
            return
        train_s, val_s = loso_split(target, a.pool)
        ids = {s: i for i, s in enumerate(ALL_SUBJECTS)}
        # normalisation statistics (never uses labels; never uses the target in 'induct')
        if a.norm == "induct":
            pooled = pooled_stats([get(s) for s in train_s])
            stats = {s: pooled for s in train_s + val_s + [target]}
        else:
            stats = {s: norm_stats(get(s)["feat"], range(40)) for s in train_s + val_s + [target]}
        g_tr = []
        for s in train_s:
            g_tr += make_graphs(get(s), range(40), stats[s], a.feat, a.regions, ids[s])
        g_vl = [make_graphs(get(s), range(40), stats[s], a.feat, a.regions, ids[s]) for s in val_s]
        g_te = make_graphs(get(target), range(40), stats[target], a.feat, a.regions, ids[target])
        has_video = get(target)["has_video"].numpy()
        seed = 5000 + int(target[1:])
        print(f"\n{target}: train={len(train_s)} participants ({len(g_tr)} windows)  "
              f"val={val_s}", flush=True)
        for m in todo:
            t0 = time.time()
            tag = tag_of(m)
            model, info, log_rows = fit_select(
                m, "loso", g_tr, g_vl, lrs, seed, dev, feat_set=a.feat, regions=a.regions,
                class_balanced=(a.loss == "bal"), max_epochs=a.max_epochs, tag=tag, batch_size=a.bs)
            probs = predict(model, g_te, dev)
            trials, yt, pt = trial_table(probs, g_te)
            base = dict(protocol="loso", tag=tag, model=m, subject=target, repeat=0, fold=0)
            rows = trial_rows(dict(base, calib="all40" if (a.norm == "trans" and m != "video")
                                   else ("source_pooled" if m != "video" else "none"),
                                   in_calib=bool(a.norm == "trans" and m != "video")),
                              trials, yt, pt, has_video)
            # label-free random calibration subsets for the target (transductive only)
            if a.norm == "trans" and m != "video":
                c = get(target)
                for k in range(a.n_calib):
                    rng = np.random.default_rng(7000 + 100 * int(target[1:]) + k)
                    cal = np.sort(rng.choice(40, a.calib_size, replace=False))
                    gk = make_graphs(c, range(40), norm_stats(c["feat"], cal), a.feat,
                                     a.regions, ids[target])
                    tk, yk, pk = trial_table(predict(model, gk, dev), gk)
                    for row in trial_rows(dict(base, calib=f"rand{a.calib_size}_{k}", in_calib=None),
                                          tk, yk, pk, has_video):
                        row["in_calib"] = bool(row["trial"] in set(cal.tolist()))
                        rows.append(row)
            info.update(base, seed=seed, norm=a.norm if m != "video" else "none",
                        train_participants=train_s, val_participants=val_s,
                        n_train_windows=len(g_tr))
            if m != "video":
                info["invariance"] = invariance_check(model, g_te[:58], g_te[58:290], dev)
            write_unit(Path(a.out) / "loso" / tag / m / target, rows, probs, g_te, log_rows, info)
            pred_high = {k: float(np.mean(probs[k].argmax(1) == 1)) for k in TASKS if k != "quad"}
            print(f"  {target} {m:5s} lr={info['lr']:.0e} ep={info['best_epoch']:3d}/"
                  f"{info['last_epoch']} val={info['val_score']:.3f}  window share predicted high "
                  + " ".join(f"{k}={v:.2f}" for k, v in pred_high.items())
                  + f"  ({time.time() - t0:.0f}s)", flush=True)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    print(f"Finished in {(time.time() - run_start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
