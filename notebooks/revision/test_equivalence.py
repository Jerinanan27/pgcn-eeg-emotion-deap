"""
test_equivalence.py
===================
Checks (R1.5, R1.8, R3.8):
  1. With identical weights, the revised models (rev_models.py) give the same outputs as the
     released models (pgcn_experiment.build_model) for single windows, i.e. the ONLY change in
     the architecture is that band attention no longer depends on the other windows in a batch.
  2. Revised models give the same prediction for a window whatever the batch it is in;
     the released models do not.
  3. The cached raw features reproduce the released normalised windows.

  python test_equivalence.py --fus_dir <preprocessed_fusion> [--subject s01]
Run from a copy of the repository (needs pgcn_experiment.py and pgcn_model.py one folder up).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import pgcn_experiment as PE                      # released runner
import rev_models as RM
from rev_data import load_cache, norm_stats, make_graphs

ap = argparse.ArgumentParser()
ap.add_argument("--fus_dir", required=True)
ap.add_argument("--subject", default="s01")
ap.add_argument("--cache", default="/tmp/rev_cache")
a = ap.parse_args()
Path(a.cache).mkdir(parents=True, exist_ok=True)

c = load_cache(a.subject, "32s", a.cache, fus_dir=a.fus_dir)
# 3. the released windows were normalised with the stored training-trial statistics
sd = Path(a.fus_dir) / a.subject
mean = torch.from_numpy(np.load(sd / "norm_mean.npy")); std = torch.from_numpy(np.load(sd / "norm_std.npy"))
g0 = torch.load(sd / "trial_05" / "win_10.pt", weights_only=False)
print("cache -> released window, max |diff|:",
      float(((c["feat"][5, 10] - mean) / std - g0.x).abs().max()))

g = make_graphs(c, range(2), norm_stats(c["feat"], c["orig_split"]["train"]))
REN = {"hval": "heads.val", "haro": "heads.aro", "hdom": "heads.dom", "hlik": "heads.lik", "hqad": "heads.quad"}
for proto in ("within", "loso"):
    for fu, name in (("none", "eeg"), ("early", "early"), ("late", "late")):
        torch.manual_seed(0)
        old = PE.build_model(proto, fu, "none").eval()
        new = RM.build(name, proto).eval()
        sdict = {}
        for k, v in old.state_dict().items():
            if k.startswith("dom_cls"):
                continue                               # unused gradient-reversal head
            head = k.split(".")[0]
            sdict[REN[head] + k[len(head):] if head in REN else k] = v
        new.load_state_dict(sdict, strict=True)
        with torch.no_grad():
            single_old = torch.cat([old(Batch.from_data_list([x]))["val"] for x in g[:16]])
            single_new = torch.cat([new(Batch.from_data_list([x]))["val"] for x in g[:16]])
            batch_old = old(Batch.from_data_list(g[:16]))["val"]
            batch_new = new(Batch.from_data_list(g[:16]))["val"]
        print(f"{proto:6s} {name:5s}  released vs revised (single windows): "
              f"{float((single_old - single_new).abs().max()):.1e}   "
              f"batch vs single, revised: {float((batch_new - single_new).abs().max()):.1e}   "
              f"released: {float((batch_old - single_old).abs().max()):.1e}")
