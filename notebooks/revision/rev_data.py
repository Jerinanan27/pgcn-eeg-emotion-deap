"""
rev_data.py
===========
Data handling for the revision experiments (Scientific Reports, first revision).

Everything here works from two sources that already exist on Kaggle:
  * the released fusion dataset (preprocessed_fusion/sXX/trial_YY/win_ZZ.pt, 32 participants,
    zero video embedding for s23-s32), used for every 32-second experiment;
  * fused_dataset.h5 (raw EEG, labels and trial video embeddings), used only to build the
    60-second EEG features for the duration-matched comparison.

Per-participant cache
---------------------
The stored windows were z-scored with statistics from the participant's 28 label-stratified
training trials, and those statistics were saved (norm_mean.npy, norm_std.npy). The cache undoes
that normalisation (raw = x * std + mean), so every revision experiment can apply its own,
explicitly defined normalisation:
  within-participant : statistics from the training trials of the current fold;
  LOSO, transductive : each participant's statistics from all of its 40 trials, without labels;
  LOSO, inductive    : pooled statistics of the source (training) participants only.

Cache file content (torch.save dict):
  feat   float32 [40, W, 32, 21]  raw (un-normalised) node features, W = 29 (32 s) or 57 (60 s)
  fei    list of 40*W int64 tensors [2, E]   functional edges (|Pearson| top-12)
  few    list of 40*W float32 tensors [E]
  video  float32 [40, 768]        trial video embedding (zeros where no video)
  y      int64  [40, 5]           val, aro, dom, lik, quad
  has_video bool [40]
  orig_split dict train/val/test trial lists of the released 28/6/6 split
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

TASKS = ["val", "aro", "dom", "lik", "quad"]
NCLS = {"val": 2, "aro": 2, "dom": 2, "lik": 2, "quad": 4}
N_TRIALS, N_CH, N_FEAT = 40, 32, 21

# feature sets ------------------------------------------------------------------------------
# 0-4 DE (theta, alpha, beta, gamma, high-gamma) | 5-9 log-variance (same bands) |
# 10-12 Hjorth (log activity, mobility, complexity) | 13 spectral entropy | 14 log energy |
# 15 zero placeholder (approximate entropy, never computed) | 16-20 DE asymmetry (same bands)
FEATS = {
    "full": list(range(21)),
    # without the 45-60 Hz entries (4, 9, 20) and the zero placeholder (15)
    "nohg": [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19],
}
N_BANDS = {"full": 5, "nohg": 4}      # band attention acts on the first N_BANDS (DE) columns

# electrode regions -------------------------------------------------------------------------
# DEAP channel order: 0 Fp1 1 AF3 2 F3 3 F7 4 FC5 5 FC1 6 C3 7 T7 8 CP5 9 CP1 10 P3 11 P7
# 12 PO3 13 O1 14 Oz 15 Pz 16 Fp2 17 AF4 18 Fz 19 F4 20 F8 21 FC6 22 FC2 23 Cz 24 C4 25 T8
# 26 CP6 27 CP2 28 P4 29 P8 30 PO4 31 O2
REGIONS = {
    # released configuration (Table S1)
    "orig": [[0, 1, 2, 3], [16, 17, 19, 20], [18, 4, 5, 21, 22],
             [6, 7, 8, 9], [23, 24, 25, 26, 27], [10, 11, 12, 15],
             [13, 14, 28, 29, 30, 31]],
    # left/right symmetric alternative (R1.7): mirror regions contain mirror electrodes
    "sym": [[0, 1, 2, 3], [16, 17, 19, 20],          # left / right frontal
            [18, 4, 5, 21, 22, 23],                 # fronto-central midline: Fz FC5 FC1 FC6 FC2 Cz
            [6, 7, 8, 9], [24, 25, 26, 27],         # left / right centro-temporal
            [10, 11, 12, 13], [28, 29, 30, 31],     # left / right parieto-occipital
            [15, 14]],                              # posterior midline: Pz Oz
}
SYM_PAIRS = [(0, 16), (1, 17), (2, 19), (3, 20), (4, 21), (5, 22), (6, 24), (7, 25),
             (8, 26), (9, 27), (10, 28), (11, 29), (12, 30), (13, 31)]

for _k, _r in REGIONS.items():
    assert sorted(sum(_r, [])) == list(range(32)), f"region set {_k} must cover 32 electrodes once"


def build_struct(regions):
    """Structural graph exactly as in preprocess_fusion.build_struct, for any region set."""
    rows, cols, wts = [], [], []
    for reg in regions:
        for i in reg:
            for j in reg:
                if i != j:
                    rows.append(i); cols.append(j); wts.append(1.)
    seen = set(zip(rows, cols))
    for l, r in SYM_PAIRS:
        for s, d in [(l, r), (r, l)]:
            if (s, d) not in seen:
                rows.append(s); cols.append(d); wts.append(.5); seen.add((s, d))
    return (torch.tensor([rows, cols], dtype=torch.long),
            torch.tensor(wts, dtype=torch.float32))


# locating Kaggle inputs --------------------------------------------------------------------

def find_fusion_dir(root="/kaggle/input"):
    """Folder that holds s01/ ... s32/ of the released fusion dataset."""
    for p in sorted(Path(root).rglob("meta.json")):
        if p.parent.name == "s01" and "fusion" in str(p).lower():
            return p.parent.parent
    raise FileNotFoundError("fusion dataset (…/preprocessed_fusion/s01/meta.json) not found "
                            f"under {root}; add pgcn-deap-fusion-preprocessed as input")


def find_h5(root="/kaggle/input"):
    for p in Path(root).rglob("fused_dataset.h5"):
        return p
    raise FileNotFoundError("fused_dataset.h5 not found; add deap-fused-data as input")


# cache -------------------------------------------------------------------------------------

def cache_path(cache_dir, subj, duration):
    return Path(cache_dir) / f"{subj}_{duration}.pt"


def build_cache_32s(fus_dir, subj, cache_dir):
    """Read the 1160 released windows of one participant and undo the stored normalisation."""
    out = cache_path(cache_dir, subj, "32s")
    if out.exists():
        return out
    sd = Path(fus_dir) / subj
    meta = json.load(open(sd / "meta.json"))
    mean = np.load(sd / "norm_mean.npy").astype(np.float32).reshape(1, N_FEAT)
    std = np.load(sd / "norm_std.npy").astype(np.float32).reshape(1, N_FEAT)
    n_win = int(meta.get("n_windows", 29))
    feat = np.zeros((N_TRIALS, n_win, N_CH, N_FEAT), np.float32)
    fei, few = [], []
    video = np.zeros((N_TRIALS, 768), np.float32)
    y = np.zeros((N_TRIALS, 5), np.int64)
    struct0 = None
    for t in range(N_TRIALS):
        for w in range(n_win):
            g = torch.load(sd / f"trial_{t:02d}" / f"win_{w:02d}.pt",
                           map_location="cpu", weights_only=False)
            assert int(g.trial_idx) == t and int(g.window_idx) == w, (subj, t, w)
            feat[t, w] = g.x.numpy() * std + mean
            fei.append(g.edge_index_func.long().clone())
            few.append(g.edge_weight_func.float().clone())
            v = g.video.view(-1).numpy()
            yy = g.y.view(-1).numpy()
            if w == 0:
                video[t] = v; y[t] = yy
            else:   # every window of a trial carries the same video and labels
                assert np.array_equal(video[t], v) and np.array_equal(y[t], yy), (subj, t, w)
            if struct0 is None:
                struct0 = (g.edge_index_struct.clone(), g.edge_weight_struct.clone())
    # the released structural graph must be the one built from the released regions
    ei, ew = build_struct(REGIONS["orig"])
    assert torch.equal(struct0[0], ei) and torch.allclose(struct0[1], ew), \
        "stored structural edges differ from build_struct(REGIONS['orig'])"
    has_video = np.abs(video).sum(1) > 1e-6
    torch.save({"subject": subj, "duration": "32s", "n_win": n_win,
                "feat": torch.from_numpy(feat), "fei": fei, "few": few,
                "video": torch.from_numpy(video), "y": torch.from_numpy(y),
                "has_video": torch.from_numpy(has_video),
                "orig_split": {k: meta[f"{k}_trials"] for k in ("train", "val", "test")}},
               out)
    return out


def build_cache_60s(h5_path, subj, cache_dir, fus_dir=None, check_32s=True):
    """Full 60-s EEG (57 windows of 4 s, 1-s step) from fused_dataset.h5, same feature code."""
    import h5py
    from rev_features import extract_features, build_func, make_labels, FS, BASELINE, WIN_SAMP, STEP_SAMP
    out = cache_path(cache_dir, subj, "60s")
    if out.exists():
        return out
    n_win = (60 * FS - WIN_SAMP) // STEP_SAMP + 1        # 57
    feat = np.zeros((N_TRIALS, n_win, N_CH, N_FEAT), np.float32)
    fei, few = [], []
    video = np.zeros((N_TRIALS, 768), np.float32)
    y = np.zeros((N_TRIALS, 5), np.int64)
    with h5py.File(h5_path, "r") as f:
        grp = f[subj]
        trials = sorted(grp.keys())                 # same order as preprocess_fusion.py
        assert len(trials) == N_TRIALS, (subj, len(trials))
        for t, tn in enumerate(trials):
            eeg = np.array(grp[tn]["raw_eeg"], dtype=np.float32)[:N_CH]
            assert eeg.shape[1] >= BASELINE + 60 * FS, f"{subj} {tn}: only {eeg.shape[1]} samples"
            seg = eeg[:, BASELINE:BASELINE + 60 * FS]
            for w in range(n_win):
                s = w * STEP_SAMP
                win = seg[:, s:s + WIN_SAMP]
                feat[t, w] = extract_features(win)
                a, b = build_func(win)
                fei.append(a); few.append(b)
            video[t] = np.array(grp[tn]["video_embedding"], dtype=np.float32).reshape(-1)
            y[t] = make_labels(np.array(grp[tn]["labels"], dtype=np.float32)).numpy()
    if check_32s:
        # the first 29 windows must reproduce the released 32-s data
        c32 = torch.load(build_cache_32s(fus_dir or find_fusion_dir(), subj, cache_dir),
                         weights_only=False)
        d = np.abs(feat[:, :c32["n_win"]] - c32["feat"].numpy()).max()
        assert d < 1e-3, f"{subj}: 60-s features differ from released 32-s features (max {d:.2e})"
        assert np.array_equal(y, c32["y"].numpy()), f"{subj}: labels differ"
        assert np.allclose(video, c32["video"].numpy(), atol=1e-5), f"{subj}: video differs"
        for k in (0, 7, 28):
            assert torch.equal(fei[k], c32["fei"][k]), f"{subj}: functional edges differ"
        orig = c32["orig_split"]
    else:
        orig = None
    has_video = np.abs(video).sum(1) > 1e-6
    torch.save({"subject": subj, "duration": "60s", "n_win": n_win,
                "feat": torch.from_numpy(feat), "fei": fei, "few": few,
                "video": torch.from_numpy(video), "y": torch.from_numpy(y),
                "has_video": torch.from_numpy(has_video), "orig_split": orig}, out)
    return out


def load_cache(subj, duration, cache_dir, fus_dir=None, h5_path=None):
    if duration == "32s":
        p = build_cache_32s(fus_dir or find_fusion_dir(), subj, cache_dir)
    elif duration == "60s":
        p = build_cache_60s(h5_path or find_h5(), subj, cache_dir, fus_dir=fus_dir)
    else:
        raise ValueError(duration)
    return torch.load(p, weights_only=False)


# normalisation -----------------------------------------------------------------------------

def norm_stats(feat, trials):
    """Per-feature mean/std over the windows and electrodes of the given trials
    (same definition as compute_norm_stats in the released preprocessing)."""
    x = feat[list(trials)].reshape(-1, N_FEAT)
    return x.mean(0, keepdim=True), x.std(0, unbiased=False, keepdim=True) + 1e-8


def pooled_stats(caches):
    """Pooled statistics over all windows of several participants (used for inductive LOSO)."""
    x = torch.cat([c["feat"].reshape(-1, N_FEAT) for c in caches], 0)
    return x.mean(0, keepdim=True), x.std(0, unbiased=False, keepdim=True) + 1e-8


# graphs ------------------------------------------------------------------------------------

def make_graphs(cache, trials, stats, feat_set="full", regions="orig", subj_id=0):
    """List of PyG Data objects, one per window of the given trials."""
    mean, std = stats
    cols = FEATS[feat_set]
    sei, sew = build_struct(REGIONS[regions])
    n_win = cache["n_win"]
    out = []
    for t in trials:
        xt = ((cache["feat"][t] - mean) / std)[..., cols].contiguous()    # [W, 32, F]
        v = cache["video"][t].view(1, -1)
        yt = cache["y"][t].view(1, 5)
        for w in range(n_win):
            k = t * n_win + w
            out.append(Data(x=xt[w], edge_index_struct=sei, edge_weight_struct=sew,
                            edge_index_func=cache["fei"][k], edge_weight_func=cache["few"][k],
                            video=v, y=yt, trial_id=torch.tensor([t]),
                            window_id=torch.tensor([w]), subj_id=torch.tensor([subj_id]),
                            num_nodes=N_CH))
    return out


# splits ------------------------------------------------------------------------------------

def within_folds(quad, repeat, n_folds=5, n_val=6):
    """Grouped (trial-level) stratified K-fold for one participant and one repeat.
    Returns a list of (train, val, test) trial-index arrays; each trial is tested once.
    The split depends only on the participant's quadrant labels and the repeat number,
    so every model sees identical splits."""
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
    import warnings
    quad = np.asarray(quad)
    idx = np.arange(len(quad))
    seed = 1000 + repeat
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        folds = []
        for f, (rest, te) in enumerate(skf.split(idx, quad)):
            try:
                sss = StratifiedShuffleSplit(1, test_size=n_val, random_state=seed * 10 + f)
                (tr, vl), = sss.split(rest, quad[rest])
            except ValueError:      # a quadrant with a single trial in `rest`
                rng = np.random.default_rng(seed * 10 + f)
                p = rng.permutation(len(rest)); vl, tr = p[:n_val], p[n_val:]
            folds.append((np.sort(rest[tr]), np.sort(rest[vl]), np.sort(te)))
    allte = np.sort(np.concatenate([f[2] for f in folds]))
    assert np.array_equal(allte, idx)
    for tr, vl, te in folds:
        assert not (set(tr) & set(vl)) and not (set(tr) & set(te)) and not (set(vl) & set(te))
    return folds


VIDEO_SUBJECTS = [f"s{i:02d}" for i in range(1, 23)]
ALL_SUBJECTS = [f"s{i:02d}" for i in range(1, 33)]


def loso_split(target, pool="p22", n_val=4):
    """Source participants for one held-out target. Validation participants are drawn from
    s01-s22 (participants with video) so that every model type uses the same ones."""
    members = VIDEO_SUBJECTS if pool == "p22" else ALL_SUBJECTS
    cand = [s for s in VIDEO_SUBJECTS if s != target]
    rng = np.random.default_rng(100 + int(target[1:]))
    val = sorted(rng.choice(cand, n_val, replace=False).tolist())
    train = [s for s in members if s != target and s not in val]
    return train, val


def parse_subjects(arg, default):
    if arg in (None, "", "all"):
        return list(default)
    out = []
    for part in arg.split(","):
        part = part.strip()
        if "-" in part:                          # e.g. s01-s06
            a, b = part.split("-")
            out += [f"s{i:02d}" for i in range(int(a.strip("s")), int(b.strip("s")) + 1)]
        elif part:
            out.append(part)
    return out


def save_environment(out_dir):
    """Record the software environment of this run (R1.8)."""
    import json, platform, socket, sys as _s
    import numpy, scipy, sklearn, torch, torch_geometric
    info = {"python": _s.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_geometric": torch_geometric.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "argv": _s.argv}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fn = Path(out_dir) / f"environment_{socket.gethostname()}_{int(__import__('time').time())}.json"
    json.dump(info, open(fn, "w"), indent=2)


def session_start():
    """Start time of the Kaggle session: the notebook's first cell writes /tmp/rev_session_start,
    so several scripts run one after another share one time budget. Falls back to now."""
    import time as _t
    try:
        return float(open("/tmp/rev_session_start").read().strip())
    except (OSError, ValueError):
        return _t.time()
