"""Deep-learning experiments for this study (requires a GPU).

Models
  cnn_bilstm_attn : Pilevar Abrisham et al., SIViP 2024 (Conv1D 16@3 + BN + ReLU + MaxPool(2, stride 4)
                    -> BiLSTM 64 (return sequences) -> Dropout 0.2 -> additive attention -> Dense),
                    Adam lr 1e-3, batch 16 in the paper (we use 64 for speed; see notes).
  cnn1d           : plain 3-block 1D CNN baseline.
Input : one PPG beat (128 points, min-max normalised) + its duration in seconds (concatenated before the head).
Target: age (years). Predictions are averaged over the 32 beats of each recording.

Experiments (real = MCD-rPPG finger PPG, 100 Hz; sim = Pulse Wave Database digital PPG at 100 Hz, 30 dB)
  E0 sim  -> sim   : 5-fold CV grouped by virtual subject (sanity / in-silico ceiling)
  E1 real -> real  : 5-fold CV grouped by subject (fixed folds in dl_data.npz)
  E2 sim  -> real  : train on all sim, test on all real recordings
  E3 sim pretrain -> fine-tune on real : same folds as E1
  Reported for all recordings and for the age-overlap subset (25-75 y, the PWDB range).

Usage (Windows): double-click run.bat, or  python train_dl.py [--quick]
Outputs: results/summary.csv, results/predictions_*.csv, results/log.txt
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log_learning_curve.txt"), "a", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="tiny run to check the setup")
ap.add_argument("--fractions", default="0.05,0.1,0.25,0.5,1.0")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--max_epochs", type=int, default=150)
ap.add_argument("--patience", type=int, default=15)
args = ap.parse_args()
if args.quick: args.seeds, args.max_epochs, args.patience = 1, 2, 2

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log("=" * 70); log(time.strftime("%Y-%m-%d %H:%M:%S"), "torch", torch.__version__, "device", DEV,
    torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")

D = {**np.load(os.path.join(HERE, "dl_real.npz")), **np.load(os.path.join(HERE, "dl_sim.npz"))}
rx, rdur, rrec = D["real_x"], D["real_dur"], D["real_rec"]
rec_age, rec_fold, rec_sub = D["rec_age"], D["rec_fold"], D["rec_subject"]
sx, sdur, sage, ssub = D["sim_x"], D["sim_dur"], D["sim_age"], D["sim_subject"]
HP = os.path.join(HERE, "dl_sim_harmonised.npz")
if os.path.exists(HP):   # harmonised preprocessing: same 0.5-10 Hz band-pass and onset detection as the real beats
    Hd = np.load(HP); sx, sdur, sage, ssub = Hd["sim_x"], Hd["sim_dur"], Hd["sim_age"], Hd["sim_subject"]
    log("using harmonised simulated beats:", len(sx))
log(f"real beats {len(rx)}  recordings {len(rec_age)}  sim beats {len(sx)}")

# ------------------------------------------------------------------ models
class Attn(nn.Module):
    def __init__(self, d):
        super().__init__(); self.W = nn.Linear(d, d); self.v = nn.Linear(d, 1, bias=False)
    def forward(self, h):                       # h: B,T,d
        a = torch.softmax(self.v(torch.tanh(self.W(h))), dim=1)
        return (a * h).sum(1)

class CNNBiLSTMAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(),
                                  nn.MaxPool1d(kernel_size=2, stride=4))
        self.lstm = nn.LSTM(16, 64, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2); self.att = Attn(128)
        self.head = nn.Sequential(nn.Linear(129, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x, dur):
        h = self.conv(x.unsqueeze(1)).transpose(1, 2)
        h, _ = self.lstm(h); z = self.att(self.drop(h))
        return self.head(torch.cat([z, dur.unsqueeze(1)], 1)).squeeze(1)

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        self.f = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(65, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x, dur):
        return self.head(torch.cat([self.f(x.unsqueeze(1)), dur.unsqueeze(1)], 1)).squeeze(1)

MODELS = {"cnn_bilstm_attn": CNNBiLSTMAttn, "cnn1d": CNN1D}

# ------------------------------------------------------------------ training
Y_MU, Y_SD = 45.0, 15.0          # fixed target scaling (same for sim and real)
def T(a): return torch.tensor(a, dtype=torch.float32, device=DEV)

def fit(model, X, Dr, Y, Xv, Dv, Yv, lr=1e-3, bs=64):
    opt = torch.optim.Adam(model.parameters(), lr=lr); lossf = nn.MSELoss()
    X, Dr, Y = T(X), T(Dr), T((Y - Y_MU) / Y_SD); Xv, Dv, Yv = T(Xv), T(Dv), T((Yv - Y_MU) / Y_SD)
    best, bad, state = 1e9, 0, None
    for ep in range(args.max_epochs):
        model.train(); perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]; opt.zero_grad(); l = lossf(model(X[j], Dr[j]), Y[j]); l.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl = lossf(predict_raw(model, Xv, Dv), Yv).item()
        if vl < best - 1e-5: best, bad, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience: break
    model.load_state_dict(state); return model

def predict_raw(model, X, Dr, bs=4096):
    out = []
    for i in range(0, len(X), bs): out.append(model(X[i:i + bs], Dr[i:i + bs]))
    return torch.cat(out)

def predict(model, X, Dr):
    model.eval()
    with torch.no_grad(): return predict_raw(model, T(X), T(Dr)).cpu().numpy() * Y_SD + Y_MU

def rec_mean(pred_beats, rec_idx, n_rec):
    s = np.bincount(rec_idx, weights=pred_beats, minlength=n_rec); c = np.bincount(rec_idx, minlength=n_rec)
    return s / np.maximum(c, 1)

def metrics(y, p):
    r = float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 else float("nan")
    return dict(n=int(len(y)), r=round(r, 3), R2=round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3),
                MAE=round(float(np.abs(y - p).mean()), 2))

def split_val(groups, frac, rng):
    u = np.unique(groups); v = set(rng.choice(u, max(1, int(len(u) * frac)), replace=False))
    m = np.array([g in v for g in groups]); return ~m, m


# ------------------------------------------------------------------ learning curve
# For each outer fold, train on a random fraction of the TRAINING subjects (both states of a subject
# kept together), from scratch vs from the simulation-pretrained weights; test on the held-out fold.
import csv
FR = [float(f) for f in args.fractions.split(",")]
if args.quick: FR = [0.1]
rows = []
Model = MODELS["cnn_bilstm_attn"]
for seed in range(args.seeds if not args.quick else 1):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(100 + seed)
    a, b = split_val(ssub, 0.1, rng)
    msim = fit(Model().to(DEV), sx[a], sdur[a], sage[a], sx[b], sdur[b], sage[b])
    sim_state = {k: v.detach().clone() for k, v in msim.state_dict().items()}
    p2 = rec_mean(predict(msim, rx, rdur), rrec, len(rec_age)); ov = (rec_age >= 25) & (rec_age <= 75)
    for subset, m in [("all", np.ones_like(ov)), ("age 25-75", ov)]:
        d = dict(seed=seed, fraction="sim->real (harmonised)", train_subjects_per_fold=0, condition=subset, **metrics(rec_age[m], p2[m]))
        rows.append(d); log("  ", json.dumps(d))
    for frac in FR:
        P = {"scratch": np.full(len(rec_age), np.nan), "sim-pretrained": np.full(len(rec_age), np.nan)}
        ntr = []
        for k in range(5 if not args.quick else 1):
            ter = rec_fold == k
            tr_subj = np.unique(rec_sub[rec_fold != k])
            keep = set(rng.choice(tr_subj, max(4, int(round(frac * len(tr_subj)))), replace=False)); ntr.append(len(keep))
            trr = np.array([s in keep for s in rec_sub]) & (rec_fold != k)
            tb, eb = trr[rrec], ter[rrec]
            a, b = split_val(rec_sub[rrec][tb], 0.15, rng)
            Xt, Dt, Yt = rx[tb], rdur[tb], rec_age[rrec][tb]
            m1 = fit(Model().to(DEV), Xt[a], Dt[a], Yt[a], Xt[b], Dt[b], Yt[b])
            P["scratch"][ter] = rec_mean(predict(m1, rx[eb], rdur[eb]), rrec[eb], len(rec_age))[ter]
            m3 = Model().to(DEV); m3.load_state_dict(sim_state)
            m3 = fit(m3, Xt[a], Dt[a], Yt[a], Xt[b], Dt[b], Yt[b], lr=3e-4)
            P["sim-pretrained"][ter] = rec_mean(predict(m3, rx[eb], rdur[eb]), rrec[eb], len(rec_age))[ter]
        ok = np.isfinite(P["scratch"])
        for cond, p in P.items():
            d = dict(seed=seed, fraction=frac, train_subjects_per_fold=int(np.mean(ntr)), condition=cond, **metrics(rec_age[ok], p[ok]))
            rows.append(d); log("  ", json.dumps(d))
        with open(os.path.join(OUT, "learning_curve.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
log("DONE learning curve", time.strftime("%Y-%m-%d %H:%M:%S"))
