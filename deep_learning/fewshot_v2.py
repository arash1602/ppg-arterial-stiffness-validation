"""Study C, part 2 - (a) replication of few-shot transfer in a second real cohort (VitalDB) and (b) leave-one-out
ablation of the domain-randomisation (DR) steps, in MCD-rPPG. Same network, training and evaluation as sim2real.py.

(a) VitalDB (dl_vitaldb.npz, one recording per participant): 5 participant-disjoint folds (seed 7); fine-tune on 24 / 48 /
    120 / all (~285) training participants per fold, from scratch or from the low-pass, harmonised and DR sources.
(b) MCD-rPPG (dl_real.npz folds): 48 and 120 training participants; scratch, full DR, and DR with one step removed
    (dl_sim_dr_no_<step>.npz: warp, lowpass, nonlin, wander, noise, quant).
Pre-trained weights for lowpass/harmonised/dr are re-used from results_sim2real/models (sim_<src>_s<seed>.pt) when present;
others are trained here (3 seeds) and saved. Zero-shot results of the ablation sources are written too.
(c) Harmonised few-shot experiment: repeated, independently drawn, AGE-STRATIFIED training subsets,
    identical for every condition. For each of 5 draws, the training participants of every fold are sampled equally from
    five age quintiles (rng 5000 + draw); one training run per draw (torch seed = draw; pre-trained weights of seed
    draw % 3); validation fraction 15% for all. Cohorts MCD-rPPG, VitalDB and PPG-BP; 24 / 48 / 120 participants.
    Conditions: scratch; supervised pre-training on PWDB (low-pass, i.e. original) or domain-randomised PWDB; and
    self-supervised (masked-reconstruction) pre-training of the encoder on REAL beats of the OTHER cohorts only
    (MCD-rPPG, VitalDB, PPG-BP, NUS; the target cohort is never used). Output few_shot_draws.csv, preds_few_shot_draws.npz.
(d) Real-to-real transfer: train on all of one real cohort (scratch, or fine-tuned from PWDB
    low-pass / DR pre-training), test on the other two cohorts. Output cross_cohort.csv, preds_cross_cohort.npz.
Usage: python fewshot_v2.py [--quick] [--part a|b|c|d|cd|...]
Outputs: results_sim2real/few_shot_vitaldb.csv, few_shot_ablation.csv, zero_shot_ablation.csv, preds_*.npz, log_v2.txt
"""
import argparse, csv, json, os, time
import numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_sim2real"); MD = os.path.join(OUT, "models"); os.makedirs(MD, exist_ok=True)
LOG = open(os.path.join(OUT, "log_v2.txt"), "a", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--part", default="ab")
ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--max_epochs", type=int, default=150); ap.add_argument("--patience", type=int, default=15)
args = ap.parse_args()
if args.quick: args.seeds, args.max_epochs, args.patience = 1, 2, 2
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log("=" * 70); log(time.strftime("%Y-%m-%d %H:%M:%S"), "torch", torch.__version__, DEV)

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
def rec_mean(p, idx, n): return np.bincount(idx, weights=p, minlength=n) / np.maximum(np.bincount(idx, minlength=n), 1)
def metrics(y, p):
    return dict(n=int(len(y)), r=round(float(np.corrcoef(y, p)[0, 1]), 3), R2=round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3), MAE=round(float(np.abs(y - p).mean()), 2))
def split_val(groups, frac, rng):
    u = np.unique(groups); v = set(rng.choice(u, max(1, int(len(u) * frac)), replace=False)); m = np.array([g in v for g in groups]); return ~m, m
def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)

SRCFILES = {"lowpass": "dl_sim.npz", "harmonised": "dl_sim_harmonised.npz", "dr": "dl_sim_dr.npz"}
ABL = ["warp", "lowpass", "nonlin", "wander", "noise", "quant"]
for a in ABL: SRCFILES[f"dr_no_{a}"] = f"dl_sim_dr_no_{a}.npz"
_states = {}
def pretrained(name, seed, zero_rows):
    if (name, seed) in _states: return _states[(name, seed)]
    fn = os.path.join(MD, f"sim_{name}_s{seed}.pt")
    if os.path.exists(fn) and not args.quick:
        st = torch.load(fn, map_location=DEV); log(f"  loaded {os.path.basename(fn)}")
    else:
        z = np.load(os.path.join(HERE, SRCFILES[name])); sx, sd, sa, ss = z["sim_x"].astype(np.float32), z["sim_dur"].astype(np.float32), z["sim_age"].astype(np.float32), z["sim_subject"]
        if args.quick: keep = np.isin(ss, np.unique(ss)[:300]); sx, sd, sa, ss = sx[keep], sd[keep], sa[keep], ss[keep]
        torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed); a, b = split_val(ss, 0.1, rng)
        t0 = time.time(); m = fit(CNNBiLSTMAttn().to(DEV), sx[a], sd[a], sa[a], sx[b], sd[b], sa[b])
        st = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if not args.quick: torch.save(st, fn)
        log(f"  pre-trained {name} seed {seed} in {time.time() - t0:.0f} s")
        for ck, fnm in [("mcd", "dl_real.npz"), ("ppgbp", "dl_ppgbp.npz"), ("vitaldb", "dl_vitaldb.npz")]:
            Z = np.load(os.path.join(HERE, fnm)); p = rec_mean(predict(m, Z["real_x"].astype(np.float32), Z["real_dur"].astype(np.float32)), Z["real_rec"], len(Z["rec_age"]))
            d = dict(source=name, seed=seed, cohort=ck, **metrics(Z["rec_age"], p)); zero_rows.append(d); log("  zero-shot", json.dumps(d))
    _states[(name, seed)] = st; return st

def few_shot(tag, Z, rec_fold, sizes, conds, zero_rows):
    rx, rdur, rrec = Z["real_x"].astype(np.float32), Z["real_dur"].astype(np.float32), Z["real_rec"]
    rec_age, rec_sub = Z["rec_age"].astype(np.float64), Z["rec_subject"]; n = len(rec_age)
    rows, preds = [], {}
    for seed in range(args.seeds):
        rng = np.random.default_rng(1000 + seed)
        for size in sizes:
            P = {c: np.full(n, np.nan) for c in conds}
            for k in range(5 if not args.quick else 1):
                ter = rec_fold == k; tr_subj = np.unique(rec_sub[rec_fold != k])
                keep = set(rng.choice(tr_subj, min(size, len(tr_subj)), replace=False))
                trr = np.array([s in keep for s in rec_sub]) & (rec_fold != k); tb, eb = trr[rrec], ter[rrec]
                a, b = split_val(rec_sub[rrec][tb], 0.15, rng); Xt, Dt, Yt = rx[tb], rdur[tb], rec_age[rrec][tb]
                for c in conds:
                    torch.manual_seed(seed * 100 + k); m = CNNBiLSTMAttn().to(DEV); lr = 1e-3
                    if c != "scratch": m.load_state_dict(pretrained(c, seed, zero_rows)); lr = 3e-4
                    m = fit(m, Xt[a], Dt[a], Yt[a], Xt[b], Dt[b], Yt[b], lr=lr)
                    P[c][ter] = rec_mean(predict(m, rx[eb], rdur[eb]), rrec[eb], n)[ter]
            ok = np.isfinite(P["scratch"])
            for c in conds:
                preds[f"{c}_n{size}_s{seed}"] = P[c]
                d = dict(cohort=tag, condition=c, train_participants=size, seed=seed, **metrics(rec_age[ok], P[c][ok])); rows.append(d); log("  few-shot", json.dumps(d))
            write(f"few_shot_{'vitaldb' if tag == 'vitaldb' else 'ablation'}.csv", rows)
            np.savez_compressed(os.path.join(OUT, f"preds_few_shot_{'vitaldb' if tag == 'vitaldb' else 'ablation'}.npz"), age=rec_age, subject=rec_sub, **preds)
            if zero_rows: write("zero_shot_ablation.csv", zero_rows)

class SSLNet(nn.Module):
    """same encoder as CNNBiLSTMAttn (conv + BiLSTM, identical parameter names) + linear decoder: masked reconstruction"""
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 16, 3, padding=1), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(kernel_size=2, stride=4))
        self.lstm = nn.LSTM(16, 64, batch_first=True, bidirectional=True); self.dec = nn.Linear(128, 4)
    def forward(self, x):
        h = self.conv(x.unsqueeze(1)).transpose(1, 2); h, _ = self.lstm(h); return self.dec(h).flatten(1)[:, :x.shape[1]]
def mask(x, g):
    m = torch.ones_like(x)
    for _ in range(3):
        st = torch.randint(0, x.shape[1] - 16, (x.shape[0],), device=x.device, generator=g); idx = st[:, None] + torch.arange(16, device=x.device)[None]
        m.scatter_(1, idx, 0.0)
    return x * m, m
COH_FILES = {"mcd": "dl_real.npz", "vitaldb": "dl_vitaldb.npz", "ppgbp": "dl_ppgbp.npz", "nus": "dl_nus.npz"}
_ssl = {}
def ssl_state(target, seed):
    key = (target, seed)
    if key in _ssl: return _ssl[key]
    fn = os.path.join(MD, f"ssl_not_{target}_s{seed}.pt")
    if os.path.exists(fn) and not args.quick:
        st = torch.load(fn, map_location=DEV); log(f"  loaded {os.path.basename(fn)}")
    else:
        X = np.concatenate([np.load(os.path.join(HERE, f))["real_x"].astype(np.float32) for c, f in COH_FILES.items() if c != target and os.path.exists(os.path.join(HERE, f))])
        rng = np.random.default_rng(seed); X = X[rng.permutation(len(X))]
        if args.quick: X = X[:3000]
        nv = len(X) // 10; Xv, Xt = T(X[:nv]), T(X[nv:]); torch.manual_seed(seed); g = torch.Generator(device=DEV); g.manual_seed(seed)
        m = SSLNet().to(DEV); opt = torch.optim.Adam(m.parameters(), lr=1e-3); best, bad, stt = 1e9, 0, None; t0 = time.time()
        for ep in range(40 if not args.quick else 1):
            m.train(); perm = torch.randperm(len(Xt), device=DEV)
            for i in range(0, len(Xt), 256):
                xb = Xt[perm[i:i + 256]]; xm, mk = mask(xb, g); opt.zero_grad(); l = (((m(xm) - xb) ** 2) * (1 - mk)).sum() / (1 - mk).sum(); l.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                xm, mk = mask(Xv, g); vl = ((((m(xm) - Xv) ** 2) * (1 - mk)).sum() / (1 - mk).sum()).item()
            if vl < best - 1e-6: best, bad, stt = vl, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 5: break
        st = {k: v for k, v in stt.items() if k.startswith(("conv.", "lstm."))}
        if not args.quick: torch.save(st, fn)
        log(f"  SSL encoder (not {target}) seed {seed}: {len(X)} real beats, val loss {best:.4f}, {time.time() - t0:.0f} s")
    _ssl[key] = st; return st
def init_model(c, seed, target, zero_rows):
    m = CNNBiLSTMAttn().to(DEV); lr = 1e-3
    if c == "ssl": m.load_state_dict(ssl_state(target, seed), strict=False); lr = 3e-4
    elif c != "scratch": m.load_state_dict(pretrained(c, seed, zero_rows)); lr = 3e-4
    return m, lr

def strat_pick(subj, ages, size, rng):
    """size participants drawn equally from five age quintiles of the available training participants"""
    q = np.quantile(ages, [0.2, 0.4, 0.6, 0.8]); bins = np.searchsorted(q, ages, side="right"); per = [size // 5 + (1 if i < size % 5 else 0) for i in range(5)]
    out = []
    for b, k in zip(range(5), rng.permutation(per)):
        pool = subj[bins == b]; out.extend(rng.choice(pool, min(k, len(pool)), replace=False))
    return set(out)
def few_shot_draws(Zs, sizes, conds, n_draws, rows, preds):
    for tag, Z, rec_fold in Zs:
        rx, rdur, rrec = Z["real_x"].astype(np.float32), Z["real_dur"].astype(np.float32), Z["real_rec"]
        rec_age, rec_sub = Z["rec_age"].astype(np.float64), Z["rec_subject"]; n = len(rec_age)
        sub_age = {s: a for s, a in zip(rec_sub, rec_age)}
        for d in range(n_draws):
            rng = np.random.default_rng(5000 + d)
            for size in sizes:
                P = {c: np.full(n, np.nan) for c in conds}
                for k in range(5 if not args.quick else 1):
                    ter = rec_fold == k; tr_subj = np.unique(rec_sub[rec_fold != k])
                    keep = strat_pick(tr_subj, np.array([sub_age[s] for s in tr_subj]), size, rng)
                    trr = np.array([s in keep for s in rec_sub]) & (rec_fold != k); tb, eb = trr[rrec], ter[rrec]
                    a, b = split_val(rec_sub[rrec][tb], 0.15, rng); Xt, Dt, Yt = rx[tb], rdur[tb], rec_age[rrec][tb]
                    for c in conds:
                        torch.manual_seed(d * 100 + k); m, lr = init_model(c, d % 3, tag, [])
                        m = fit(m, Xt[a], Dt[a], Yt[a], Xt[b], Dt[b], Yt[b], lr=lr)
                        P[c][ter] = rec_mean(predict(m, rx[eb], rdur[eb]), rrec[eb], n)[ter]
                ok = np.isfinite(P["scratch"])
                for c in conds:
                    preds[f"{tag}_{c}_n{size}_d{d}"] = P[c]
                    r_ = dict(cohort=tag, condition=c, train_participants=size, draw=d, **metrics(rec_age[ok], P[c][ok])); rows.append(r_); log("  draws", json.dumps(r_))
                write("few_shot_draws.csv", rows)
                np.savez_compressed(os.path.join(OUT, "preds_few_shot_draws.npz"), **preds, **{f"{t}_age": Z_["rec_age"] for t, Z_, _ in Zs}, **{f"{t}_subject": Z_["rec_subject"] for t, Z_, _ in Zs})

zero_rows = []
if "a" in args.part:
    log("--- (a) VitalDB few-shot replication")
    Z = np.load(os.path.join(HERE, "dl_vitaldb.npz")); ns = len(Z["rec_age"])
    rf = np.random.default_rng(7).permutation(ns) % 5          # one recording per participant
    few_shot("vitaldb", Z, rf, [24, 48, 120, 400] if not args.quick else [24], ["scratch", "lowpass", "harmonised", "dr"], zero_rows)
if "b" in args.part:
    log("--- (b) DR ablation, MCD-rPPG")
    Z = np.load(os.path.join(HERE, "dl_real.npz"))
    few_shot("mcd", Z, Z["rec_fold"], [48, 120] if not args.quick else [48], ["scratch", "dr"] + [f"dr_no_{a}" for a in ABL], zero_rows)
if "c" in args.part:
    log("--- (c) harmonised few-shot: repeated age-stratified training subsets")
    Zs = []
    for tag in ["mcd", "vitaldb", "ppgbp"]:
        Z = np.load(os.path.join(HERE, COH_FILES[tag]))
        rf = Z["rec_fold"] if tag == "mcd" else np.random.default_rng(7).permutation(len(Z["rec_age"])) % 5
        Zs.append((tag, Z, rf))
    few_shot_draws(Zs, [24, 48, 120] if not args.quick else [24], ["scratch", "lowpass", "dr", "ssl"], 5 if not args.quick else 1, [], {})
if "d" in args.part:
    log("--- (d) real-to-real transfer between cohorts")
    rows, preds = [], {}
    Zs = {t: np.load(os.path.join(HERE, COH_FILES[t])) for t in ["mcd", "vitaldb", "ppgbp"]}
    for seed in range(args.seeds):
        for src_ in Zs:
            Z = Zs[src_]; rx, rd, rr = Z["real_x"].astype(np.float32), Z["real_dur"].astype(np.float32), Z["real_rec"]; ya = Z["rec_age"].astype(np.float64)[rr]; sb = Z["rec_subject"][rr]
            rng = np.random.default_rng(9000 + seed); a, b = split_val(sb, 0.15, rng)
            for c in ["scratch", "lowpass", "dr"]:
                torch.manual_seed(seed); m, lr = init_model(c, seed, src_, [])
                if args.quick: a = a & (np.arange(len(a)) < 2000)
                m = fit(m, rx[a], rd[a], ya[a], rx[b], rd[b], ya[b], lr=lr)
                for tgt, Zt in Zs.items():
                    if tgt == src_: continue
                    p = rec_mean(predict(m, Zt["real_x"].astype(np.float32), Zt["real_dur"].astype(np.float32)), Zt["real_rec"], len(Zt["rec_age"]))
                    preds[f"{src_}_to_{tgt}_{c}_s{seed}"] = p
                    d_ = dict(train=src_, test=tgt, condition=c, seed=seed, **metrics(Zt["rec_age"].astype(np.float64), p)); rows.append(d_); log("  cross", json.dumps(d_))
            write("cross_cohort.csv", rows); np.savez_compressed(os.path.join(OUT, "preds_cross_cohort.npz"), **preds)
log("DONE fewshot_v2", time.strftime("%Y-%m-%d %H:%M:%S"))
