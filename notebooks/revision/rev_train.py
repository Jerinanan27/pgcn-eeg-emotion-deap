"""
rev_train.py
============
Training, checkpoint selection and prediction for the revision experiments.

Pre-specified rules (identical for EEG-only, video-only, early and late fusion):
  * loss          : cross-entropy per task, quadrant weighted x2 (as released); with
                    class_balanced=True each task's classes are weighted by
                    n / (n_classes * n_c) computed on the training windows (R1.1, R2.3, R3.3)
  * selection     : the epoch with the highest validation score, where the score is the mean
                    over the five tasks of window-level balanced accuracy (macro recall over
                    the classes present), averaged over validation participants; a task is
                    left out of the mean for a participant whose validation set has one class
                    (R1.1, R2.3, R3.3)
  * learning rate : every model chooses its learning rate from the same grid with the same
                    validation score (comparable selection budget, R1.3)
  * early stopping: patience in epochs without improvement of the validation score
  * inference     : float32, eval mode; per-window band attention makes every window's
                    prediction independent of the batch (checked by invariance_check)
"""

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from rev_data import TASKS, NCLS
import rev_models as RM

TRAIN_CFG = {
    "within": dict(ep=200, pat=30, wu=10, bs=32, wd=1e-3, clip=1., opt="adamw"),
    "loso": dict(ep=100, pat=15, wu=10, bs=16, wd=1e-3, clip=1., opt="adam"),
}


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_scheduler(opt, warmup, total, min_lr=.01):          # released schedule
    def lr_fn(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        p = (ep - warmup) / max(1, total - warmup)
        return min_lr + .5 * (1 - min_lr) * (1 + np.cos(np.pi * p))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)


class EEGAugment:                                            # released augmentation
    def __init__(self, noise_std=.03, ch_drop_p=.05, feat_mask_p=.05):
        self.noise_std, self.ch_drop_p, self.feat_mask_p = noise_std, ch_drop_p, feat_mask_p

    def __call__(self, x):
        x = x.clone()
        if self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        if self.ch_drop_p > 0:
            x = x * (torch.rand(x.size(0), device=x.device) > self.ch_drop_p).unsqueeze(-1).float()
        if self.feat_mask_p > 0:
            x = x * (torch.rand(x.size(-1), device=x.device) > self.feat_mask_p).unsqueeze(0).float()
        return x


def class_weights(graphs, balanced):
    if not balanced:
        return {t: None for t in TASKS}
    y = torch.cat([g.y for g in graphs], 0)
    out = {}
    for i, t in enumerate(TASKS):
        k = NCLS[t]
        cnt = torch.bincount(y[:, i], minlength=k).float()
        w = torch.where(cnt > 0, cnt.sum() / (k * cnt.clamp(min=1)), torch.zeros_like(cnt))
        out[t] = w
    return out


def multitask_loss(out, y, cw):
    total = 0.
    for i, t in enumerate(TASKS):
        w = None if cw[t] is None else cw[t].to(out[t].device)
        l = F.cross_entropy(out[t].float(), y[:, i], weight=w)
        total = total + (2. if t == "quad" else 1.) * l
    return total


def balanced_acc(y, p, k):
    """Macro recall over the classes present in y (nan if fewer than two classes)."""
    present = np.unique(y)
    if len(present) < 2:
        return np.nan
    return float(np.mean([np.mean(p[y == c] == c) for c in present]))


@torch.no_grad()
def predict(model, graphs, device, bs=64, shuffle_seed=None):
    """Window probabilities in the ORIGINAL order of `graphs` (float32, eval mode)."""
    model.eval()
    order = np.arange(len(graphs))
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(len(graphs))
    probs = {t: np.zeros((len(graphs), NCLS[t]), np.float32) for t in TASKS}
    for s in range(0, len(graphs), bs):
        idx = order[s:s + bs]
        batch = Batch.from_data_list([graphs[i] for i in idx]).to(device)
        out = model(batch)
        for t in TASKS:
            probs[t][idx] = torch.softmax(out[t].float(), -1).cpu().numpy()
    return probs


def val_score(model, val_groups, device):
    """Mean over tasks of window-level balanced accuracy, averaged over validation groups."""
    per_task = {t: [] for t in TASKS}
    pos_rate = {t: [] for t in TASKS if t != "quad"}
    loss_sum, n = 0., 0
    for graphs in val_groups:
        pr = predict(model, graphs, device)
        y = torch.cat([g.y for g in graphs], 0).numpy()
        for i, t in enumerate(TASKS):
            pred = pr[t].argmax(1)
            per_task[t].append(balanced_acc(y[:, i], pred, NCLS[t]))
            if t != "quad":
                pos_rate[t].append(float(np.mean(pred == 1)))
            loss_sum += float(F.nll_loss(torch.log(torch.from_numpy(pr[t]) + 1e-8),
                                         torch.from_numpy(y[:, i]), reduction="sum"))
        n += len(y)
    task_ba = {t: (np.nanmean(v) if np.any(~np.isnan(v)) else np.nan) for t, v in per_task.items()}
    valid = [v for v in task_ba.values() if not np.isnan(v)]
    score = float(np.mean(valid)) if valid else -loss_sum / max(1, n)
    return score, task_ba, {t: float(np.mean(v)) for t, v in pos_rate.items()}, loss_sum / max(1, n)


def train_one(model_name, protocol, train_graphs, val_groups, lr, seed, device,
              feat_set="full", regions="orig", class_balanced=True, max_epochs=None,
              log_rows=None, tag="", batch_size=None):
    """Train one model with one learning rate. Returns (best_state, best_score, best_epoch)."""
    cfg = TRAIN_CFG[protocol]
    ep_max = max_epochs or cfg["ep"]
    seed_everything(seed)
    model = RM.build(model_name, protocol, feat_set, regions).to(device)
    if cfg["opt"] == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["wd"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg["wd"])
    sched = make_scheduler(opt, cfg["wu"], cfg["ep"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    aug = EEGAugment() if model_name != "video" else None
    cw = class_weights(train_graphs, class_balanced)
    gen = torch.Generator(); gen.manual_seed(seed)
    # parallel batch collation only for the large LOSO training sets (GPU); the shuffling order
    # is deterministic for a given setting (workers draw their base seed from `gen`)
    nw = 2 if (device.type == "cuda" and len(train_graphs) > 5000) else 0
    loader = DataLoader(train_graphs, batch_size=batch_size or cfg["bs"], shuffle=True,
                        generator=gen, num_workers=nw, persistent_workers=nw > 0)

    best, best_ep, best_state, wait = -np.inf, 0, None, 0
    for ep in range(1, ep_max + 1):
        model.train(); tl, nb = 0., 0
        for batch in loader:
            batch = batch.to(device)
            if aug is not None:
                batch.x = aug(batch.x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                out = model(batch)
            loss = multitask_loss(out, batch.y, cw)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            scaler.step(opt); scaler.update()
            tl += loss.item(); nb += 1
        sched.step()
        sc, tba, prate, vloss = val_score(model, val_groups, device)
        if log_rows is not None:
            log_rows.append({"tag": tag, "model": model_name, "lr": lr, "epoch": ep,
                             "train_loss": tl / max(1, nb), "val_loss": vloss, "val_score": sc,
                             **{f"val_ba_{t}": tba[t] for t in TASKS},
                             **{f"val_pos_rate_{t}": prate[t] for t in prate}})
        if sc > best + 1e-6:
            best, best_ep, wait = sc, ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1
            if wait >= cfg["pat"]:
                break
    return best_state, float(best), int(best_ep), ep


def fit_select(model_name, protocol, train_graphs, val_groups, lrs, seed, device, **kw):
    """Train with every learning rate in `lrs`; keep the one with the best validation score."""
    log_rows = []
    best = None
    t0 = time.time()
    for lr in lrs:
        state, sc, bep, last = train_one(model_name, protocol, train_graphs, val_groups, lr,
                                         seed, device, log_rows=log_rows, **kw)
        if best is None or sc > best["score"] + 1e-6:
            best = {"state": state, "score": sc, "epoch": bep, "lr": lr, "last_epoch": last}
    model = RM.build(model_name, protocol, kw.get("feat_set", "full"),
                     kw.get("regions", "orig")).to(device)
    model.load_state_dict(best["state"])
    info = {"lr": best["lr"], "best_epoch": best["epoch"], "last_epoch": best["last_epoch"],
            "val_score": best["score"], "train_seconds": round(time.time() - t0, 1)}
    return model, info, log_rows


def invariance_check(model, graphs, other, device):
    """Max |difference| of window probabilities between batch sizes 1 and 64, shuffled order,
    and batches mixed with windows of other trials (R1.5, R3.8)."""
    base = predict(model, graphs, device, bs=64)
    one = predict(model, graphs, device, bs=1)
    shuf = predict(model, graphs, device, bs=64, shuffle_seed=0)
    mixed_all = predict(model, graphs + other, device, bs=64, shuffle_seed=1)
    mixed = {t: v[:len(graphs)] for t, v in mixed_all.items()}
    d = lambda a, b: max(float(np.abs(a[t] - b[t]).max()) for t in TASKS)
    return {"max_diff_bs1": d(base, one), "max_diff_shuffled": d(base, shuf),
            "max_diff_mixed": d(base, mixed)}


def trial_table(probs, graphs):
    """Average window probabilities per trial. Returns (trial ids, labels [n,5], dict of probs)."""
    tid = np.array([int(g.trial_id) for g in graphs])
    y = torch.cat([g.y for g in graphs], 0).numpy()
    trials = np.unique(tid)
    yt = np.stack([y[tid == t][0] for t in trials])
    pt = {k: np.stack([v[tid == t].mean(0) for t in trials]) for k, v in probs.items()}
    return trials, yt, pt
