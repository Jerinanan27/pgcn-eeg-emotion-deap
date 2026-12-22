"""
rev_models.py
=============
Models for the revision experiments. Identical to pgcn_model.py (released code) except:

  1. Band attention is computed PER WINDOW (per graph) instead of from the mean over every
     node in the minibatch (R1.5, R3.8). A window's prediction therefore no longer depends on
     the other windows in the batch, the batch size or the order of evaluation.
  2. The electrode-region set used by the mesoscopic attention is a parameter, so the
     symmetric alternative region set can be tested (R1.7).
  3. The number of DE columns reweighted by band attention is a parameter (5 for the full
     21-feature set, 4 when the 45-60 Hz features are removed; R1.7, R2.6, R3.7).
  4. A video-only model (R1.3, R2.1, R3.1): the late-fusion network with the EEG branch
     removed (same video encoder, same post-fusion layer, same heads).
  5. The unused gradient-reversal domain head is not built.
  6. 'eeg_struct': the EEG-only model without the functional (|Pearson|) GATv2 level, to ask
     whether functional connectivity adds anything over the structural graph (R3.7).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv, global_mean_pool

from rev_data import REGIONS, FEATS, N_BANDS


class BandAttnPerGraph(nn.Module):
    """Weights from the mean DE profile of each window (32 electrodes), not of the batch."""
    def __init__(self, n=5):
        super().__init__()
        self.n = n
        self.mlp = nn.Sequential(nn.Linear(n, 16), nn.ReLU(), nn.Linear(16, n))

    def forward(self, x, batch):
        de = x[:, :self.n]
        w = torch.sigmoid(self.mlp(global_mean_pool(de, batch)))      # [B, n]
        out = x.clone()
        out[:, :self.n] = de * w[batch]
        return out


class GCNBlock(nn.Module):
    def __init__(self, in_d, out_d, drop=.3):
        super().__init__()
        self.conv = GCNConv(in_d, out_d, add_self_loops=True, normalize=True)
        self.norm = nn.LayerNorm(out_d); self.drop = nn.Dropout(drop)
        self.res = nn.Linear(in_d, out_d, bias=False) if in_d != out_d else nn.Identity()

    def forward(self, x, ei, ew=None):
        h = self.drop(F.relu(self.norm(self.conv(x, ei, ew))))
        return h + self.res(x)


class MesoAttn(nn.Module):
    def __init__(self, d, regions, heads=4, drop=.1):
        super().__init__()
        self.d = d; self.h = heads; self.hd = d // heads; self.scale = self.hd ** -.5
        self.regions = regions
        self.Wq = nn.Linear(d, d, bias=False); self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False); self.Wo = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d); self.drop = nn.Dropout(drop)

    def forward(self, x, batch, num_graphs):
        B = num_graphs; N = 32; D = self.d
        h = x.view(B, N, D); out = torch.zeros_like(h)
        for reg in self.regions:
            hr = h[:, reg, :]; nr = len(reg)
            Q = self.Wq(hr).view(B, nr, self.h, self.hd).transpose(1, 2)
            K = self.Wk(hr).view(B, nr, self.h, self.hd).transpose(1, 2)
            V = self.Wv(hr).view(B, nr, self.h, self.hd).transpose(1, 2)
            A = self.drop(torch.softmax(Q @ K.transpose(-2, -1) * self.scale, dim=-1))
            ro = (A @ V).transpose(1, 2).contiguous().view(B, nr, D)
            out[:, reg, :] = self.Wo(ro).to(out.dtype)   # same dtype under mixed precision
        return self.norm(out + h).view(B * N, D)


class VideoEncoder(nn.Module):
    def __init__(self, in_d=768, out_d=128, drop=.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_d, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(256, out_d), nn.ReLU())

    def forward(self, v):
        if v.dim() == 3: v = v.squeeze(1)
        elif v.dim() == 1: v = v.unsqueeze(0)
        return self.net(v)


class GatedFusion(nn.Module):
    def __init__(self, d=128, drop=.1):
        super().__init__(); self.sc = d ** -.5
        self.eq = nn.Linear(d, d, bias=False); self.vk = nn.Linear(d, d, bias=False)
        self.vv = nn.Linear(d, d, bias=False); self.vq = nn.Linear(d, d, bias=False)
        self.ek = nn.Linear(d, d, bias=False); self.ev = nn.Linear(d, d, bias=False)
        self.ge = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.gv = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.proj = nn.Linear(d * 2, d); self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, e, v):
        ae = torch.sigmoid((self.eq(e) * self.vk(v)).sum(-1, keepdim=True) * self.sc)
        ea = e + ae * self.vv(v)
        av = torch.sigmoid((self.vq(v) * self.ek(e)).sum(-1, keepdim=True) * self.sc)
        va = v + av * self.ev(e)
        f = self.proj(torch.cat([self.ge(ea) * ea, self.gv(va) * va], dim=-1))
        return self.norm(self.drop(f) + e)


def _heads(d):
    return nn.ModuleDict({"val": nn.Linear(d, 2), "aro": nn.Linear(d, 2),
                          "dom": nn.Linear(d, 2), "lik": nn.Linear(d, 2),
                          "quad": nn.Linear(d, 4)})


def _init(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class PGCNRev(nn.Module):
    """EEG-only (fusion='none'), early fusion or late fusion."""
    def __init__(self, in_dim=21, n_bands=5, hidden=64, heads=4, dropout=.45,
                 regions=None, fusion="none", video_dim=768,
                 edge_dropout=0., feat_dropout=0., use_functional=True):
        super().__init__()
        self.fusion = fusion; self.edp = edge_dropout; self.use_functional = use_functional
        self.band_attn = BandAttnPerGraph(n_bands)
        self.proj = nn.Linear(in_dim, hidden); self.pnorm = nn.LayerNorm(hidden)
        self.fdrop = nn.Dropout(feat_dropout) if feat_dropout > 0 else nn.Identity()
        self.gcn1 = GCNBlock(hidden, hidden, dropout)
        self.gcn2 = GCNBlock(hidden, hidden, dropout)
        self.meso = MesoAttn(hidden, regions or REGIONS["orig"], min(4, heads), dropout * .5)
        nh = max(1, heads // 2); hd = max(1, hidden // nh)
        self.gat = GATv2Conv(hidden, hd, heads=nh, dropout=dropout, edge_dim=1,
                             concat=True, add_self_loops=False)
        self.gnorm = nn.LayerNorm(hidden)
        self.gproj = nn.Linear(nh * hd, hidden, bias=False)
        if fusion in ("early", "late"):
            self.venc = VideoEncoder(video_dim, hidden, dropout * .85)
        if fusion == "early":
            self.fuse = GatedFusion(hidden, dropout * .3)
            self.expand = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.LayerNorm(hidden * 2),
                                        nn.ReLU(), nn.Dropout(dropout * .5))
        elif fusion == "late":
            self.fuse_mlp = nn.Sequential(nn.Linear(hidden * 2, hidden * 2),
                                          nn.LayerNorm(hidden * 2), nn.ReLU(),
                                          nn.Dropout(dropout * .5))
        self.heads = _heads(hidden * 2 if fusion in ("early", "late") else hidden)
        _init(self)

    def _edrop(self, ei, ew):
        if self.training and self.edp > 0 and ei.shape[1] > 0:
            m = torch.rand(ei.shape[1], device=ei.device) >= self.edp
            return ei[:, m], ew[m]
        return ei, ew

    def eeg_embedding(self, data):
        x, batch, B = data.x, data.batch, data.num_graphs
        x = self.band_attn(x, batch)
        h = self.fdrop(F.relu(self.pnorm(self.proj(x))))
        ei_s, ew_s = self._edrop(data.edge_index_struct, data.edge_weight_struct)
        h = self.gcn1(h, ei_s, ew_s); h = self.gcn2(h, ei_s, ew_s)
        h = self.meso(h, batch, B)
        if self.use_functional and data.edge_index_func.shape[1] > 0:
            ei_f, ew_f = self._edrop(data.edge_index_func, data.edge_weight_func)
            hg = self.gat(h, ei_f, edge_attr=ew_f.unsqueeze(-1))
            h = self.gnorm(h + self.gproj(hg))
        return global_mean_pool(h, batch, size=B)

    def forward(self, data):
        g = self.eeg_embedding(data)
        if self.fusion == "early":
            z = self.expand(self.fuse(g, self.venc(data.video)))
        elif self.fusion == "late":
            z = self.fuse_mlp(torch.cat([g, self.venc(data.video)], dim=-1))
        else:
            z = g
        return {t: h(z) for t, h in self.heads.items()}


class VideoOnly(nn.Module):
    """Late-fusion network without the EEG branch: video encoder -> post-fusion layer -> heads."""
    def __init__(self, hidden=64, dropout=.45, video_dim=768):
        super().__init__()
        self.venc = VideoEncoder(video_dim, hidden, dropout * .85)
        self.post = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.LayerNorm(hidden * 2),
                                  nn.ReLU(), nn.Dropout(dropout * .5))
        self.heads = _heads(hidden * 2)
        _init(self)

    def forward(self, data):
        z = self.post(self.venc(data.video))
        return {t: h(z) for t, h in self.heads.items()}


# hyper-parameters of the released runner (pgcn_experiment.build_model) ----------------------
ARCH = {
    "within": dict(hidden=64, heads=4, dropout=.45, edge_dropout=0., feat_dropout=0.),
    "loso": dict(hidden=128, heads=4, dropout=.50, edge_dropout=.10, feat_dropout=.10),
}


def build(model, protocol, feat_set="full", regions="orig"):
    a = ARCH[protocol]
    if model == "video":
        return VideoOnly(a["hidden"], a["dropout"])
    fusion = {"eeg": "none", "eeg_struct": "none", "early": "early", "late": "late"}[model]
    return PGCNRev(in_dim=len(FEATS[feat_set]), n_bands=N_BANDS[feat_set],
                   hidden=a["hidden"], heads=a["heads"], dropout=a["dropout"],
                   regions=REGIONS[regions], fusion=fusion,
                   edge_dropout=a["edge_dropout"], feat_dropout=a["feat_dropout"],
                   use_functional=(model != "eeg_struct"))
