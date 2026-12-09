"""Study C - can simulation be made useful? CNN-BiLSTM-attention (age target, the only reference in both domains).

Simulated pre-training sources (PWDB digital PPG, 34,992-52,488 beats):
  lowpass     : 12 Hz low-pass, 100 Hz, 30 dB (the original package)
  harmonised  : processed exactly like the real signal (100 Hz, 30 dB, 0.5-10 Hz band-pass, onset re-detection)
  dr          : domain randomisation - random sensor/tissue low-pass, optical non-linearity, time-warp, baseline wander,
                SNR 15-40 dB, 8-bit-like quantisation, then the real-signal band-pass (dl_sim_dr.npz)
C1 zero-shot: train on each source, test on all 1,199 real recordings (3 seeds).
C2 few-shot : fine-tune on 24 / 48 / 120 / 480 real training participants per fold (5 subject-disjoint folds, the same
              participant subsets for every condition) from scratch or from each pre-trained source (3 seeds).
Usage: python sim2real.py [--quick]
Outputs: results_sim2real/zero_shot.csv, few_shot.csv, preds_*.npz, log.txt
"""
import argparse, csv, json, os, time
import numpy as np, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_sim2real"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--zero_only", action="store_true"); ap.add_argument("--max_epochs", type=int, default=150); ap.add_argument("--patience", type=int, default=15)
args = ap.parse_args()
if args.quick: args.seeds, args.max_epochs, args.patience = 1, 2, 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log("=" * 70); log(time.strftime("%Y-%m-%d %H:%M:%S"), "torch", torch.__version__, DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")

R = np.load(os.path.join(HERE, "dl_real.npz"))
rx, rdur, rrec = R["real_x"].astype(np.float32), R["real_dur"], R["real_rec"]
rec_age, rec_fold, rec_sub = R["rec_age"], R["rec_fold"], R["rec_subject"]
SRC = {}
for name, fn in [("lowpass", "dl_sim.npz"), ("harmonised", "dl_sim_harmonised.npz"), ("dr", "dl_sim_dr.npz")]:
    z = np.load(os.path.join(HERE, fn)); SRC[name] = (z["sim_x"].astype(np.float32), z["sim_dur"].astype(np.float32), z["sim_age"].astype(np.float32), z["sim_subject"])
    log(f"source {name}: {len(z['sim_x'])} beats")
overlap = (rec_age >= 25) & (rec_age <= 75)
import glob
EXT = {os.path.basename(f)[3:-4]: np.load(f) for f in sorted(glob.glob(os.path.join(HERE, "dl_*.npz"))) if os.path.basename(f) not in ("dl_real.npz", "dl_sim.npz", "dl_sim_harmonised.npz", "dl_sim_dr.npz")}
for k, z in EXT.items(): log(f"external {k}: {len(z['rec_age'])} participants, {len(z['real_x'])} beats")
MD = os.path.join(OUT, "models"); os.makedirs(MD, exist_ok=True)

class Attn(nn.Module):
    def __init__(self, d):
        super().__init__(); self.W = nn.Linear(d, d); self.v = nn.Linear(d, 1, bias=False)
    def forward(self, h):
        a = torch.softmax(self.v(torch.tanh(self.W(h))), dim=1); return (a * h).sum(1)
class CNNBiLSTMAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(kernel_size=2, stride=4))
        self.lstm = nn.LSTM(16, 64, batch_first=True, bidirectional=True); self.drop = nn.Dropout(0.2); self.att = Attn(128)
        self.head = nn.Sequential(nn.Linear(129, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x, dur):
        h = self.conv(x.unsqueeze(1)).transpose(1, 2); h, _ = self.lstm(h); z = self.att(self.drop(h))
        return self.head(torch.cat([z, dur.unsqueeze(1)], 1)).squeeze(1)

Y_MU, Y_SD = 45.0, 15.0
def T(a): return torch.tensor(a, dtype=torch.float32, device=DEV)
def predict_raw(m, X, D, bs=4096): return torch.cat([m(X[i:i + bs], D[i:i + bs]) for i in range(0, len(X), bs)])
def fit(m, X, D, Y, Xv, Dv, Yv, lr=1e-3, bs=64):
    opt = torch.optim.Adam(m.parameters(), lr=lr); lossf = nn.MSELoss()
    X, D, Y = T(X), T(D), T((Y - Y_MU) / Y_SD); Xv, Dv, Yv = T(Xv), T(Dv), T((Yv - Y_MU) / Y_SD)
    best, bad, state = 1e9, 0, None
    for ep in range(args.max_epochs):
        m.train(); perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]
            if len(j) < 2: continue
            opt.zero_grad(); l = lossf(m(X[j], D[j]), Y[j]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad(): vl = lossf(predict_raw(m, Xv, Dv), Yv).item()
        if vl < best - 1e-5: best, bad, state = vl, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience: break
    m.load_state_dict(state); return m
def predict(m, X, D):
    m.eval()
    with torch.no_grad(): return predict_raw(m, T(X), T(D)).cpu().numpy() * Y_SD + Y_MU
def rec_mean(p, idx, n):
    return np.bincount(idx, weights=p, minlength=n) / np.maximum(np.bincount(idx, minlength=n), 1)
def metrics(y, p):
    return dict(n=int(len(y)), r=round(float(np.corrcoef(y, p)[0, 1]), 3), R2=round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3),
                MAE=round(float(np.abs(y - p).mean()), 2))
def split_val(groups, frac, rng):
    u = np.unique(groups); v = set(rng.choice(u, max(1, int(len(u) * frac)), replace=False)); m = np.array([g in v for g in groups]); return ~m, m
def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ C1 zero-shot + pre-trained weights
zero, states, zpred = [], {}, {}
for seed in range(args.seeds):
    for name, (sx, sd, sa, ss) in SRC.items():
        torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
        if args.quick: keep = np.isin(ss, np.unique(ss)[:300]); sx, sd, sa, ss = sx[keep], sd[keep], sa[keep], ss[keep]
        a, b = split_val(ss, 0.1, rng)
        m = fit(CNNBiLSTMAttn().to(DEV), sx[a], sd[a], sa[a], sx[b], sd[b], sa[b])
        states[(seed, name)] = {k: v.detach().clone() for k, v in m.state_dict().items()}
        p = rec_mean(predict(m, rx, rdur), rrec, len(rec_age)); zpred[f"{name}_s{seed}"] = p
        torch.save(states[(seed, name)], os.path.join(MD, f"sim_{name}_s{seed}.pt"))
        for ek, PB in EXT.items():
            pb = rec_mean(predict(m, PB["real_x"], PB["real_dur"]), PB["real_rec"], len(PB["rec_age"])); zpred[f"{ek}_{name}_s{seed}"] = pb
            d = dict(source=name, seed=seed, subset=f"external {ek}", **metrics(PB["rec_age"], pb)); zero.append(d); log("  zero-shot", json.dumps(d))
        for sub, msk in [("all", np.ones(len(rec_age), bool)), ("age 25-75", overlap)]:
            d = dict(source=name, seed=seed, subset=sub, **metrics(rec_age[msk], p[msk])); zero.append(d); log("  zero-shot", json.dumps(d))
        write("zero_shot_v2.csv" if args.zero_only else "zero_shot.csv", zero)
np.savez_compressed(os.path.join(OUT, "preds_zero_shot_v2.npz" if args.zero_only else "preds_zero_shot.npz"), age=rec_age, subject=rec_sub, **zpred)

# ------------------------------------------------------------------ C2 few-shot fine-tuning
if args.zero_only:
    log("DONE sim2real (zero-shot only)", time.strftime("%Y-%m-%d %H:%M:%S")); raise SystemExit(0)
SIZES = [24, 48, 120, 480] if not args.quick else [24]
CONDS = ["scratch", "lowpass", "harmonised", "dr"]
few, fpred = [], {}
for seed in range(args.seeds):
    rng = np.random.default_rng(1000 + seed)
    for size in SIZES:
        P = {c: np.full(len(rec_age), np.nan) for c in CONDS}
        for k in range(5 if not args.quick else 1):
            ter = rec_fold == k; tr_subj = np.unique(rec_sub[rec_fold != k])
            keep = set(rng.choice(tr_subj, min(size, len(tr_subj)), replace=False))   # same participants for every condition
            trr = np.array([s in keep for s in rec_sub]) & (rec_fold != k); tb, eb = trr[rrec], ter[rrec]
            a, b = split_val(rec_sub[rrec][tb], 0.15, rng)
            Xt, Dt, Yt = rx[tb], rdur[tb], rec_age[rrec][tb]
            for c in CONDS:
                torch.manual_seed(seed * 100 + k); m = CNNBiLSTMAttn().to(DEV); lr = 1e-3
                if c != "scratch": m.load_state_dict(states[(seed, c)]); lr = 3e-4
                m = fit(m, Xt[a], Dt[a], Yt[a], Xt[b], Dt[b], Yt[b], lr=lr)
                P[c][ter] = rec_mean(predict(m, rx[eb], rdur[eb]), rrec[eb], len(rec_age))[ter]
        ok = np.isfinite(P["scratch"])
        for c in CONDS:
            fpred[f"{c}_n{size}_s{seed}"] = P[c]
            for sub, msk in [("all", ok), ("age 25-75", ok & overlap)]:
                d = dict(condition=c, train_participants=size, seed=seed, subset=sub, **metrics(rec_age[msk], P[c][msk])); few.append(d); log("  few-shot", json.dumps(d))
        write("few_shot.csv", few)
        np.savez_compressed(os.path.join(OUT, "preds_few_shot.npz"), age=rec_age, subject=rec_sub, **fpred)
log("DONE sim2real", time.strftime("%Y-%m-%d %H:%M:%S"))
