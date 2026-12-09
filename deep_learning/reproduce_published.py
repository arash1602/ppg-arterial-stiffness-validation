"""Study B - faithful re-implementation of our published PWDB models, then unchanged application to real finger PPG.

Each model is trained on the Pulse Wave Database (PWDB) exactly as described in its paper (site, 500 Hz single beat,
post-zero-padding, min-max 0-1, target, architecture, optimiser, learning rate, batch size, epochs, early stopping,
split). Where a paper does not state a detail, the choice is listed in DECISIONS and in the log.
After the in-silico reproduction is checked against the published value, the trained model is applied UNCHANGED to
real MCD-rPPG finger beats converted to the same input format (real_500.npz), with two preprocessing variants.

Models (paper -> key):
  SIViP 2024  CNN-BiLSTM-attention, 1D digital PPG, cfPWV ............ sivip_1d      (published R2 0.992)
  SIViP 2024  CNN-BiLSTM-attention, spectrogram, cfPWV ................ sivip_spec    (published R2 0.996)
  EMBC 2024   ResNet-18 (ImageNet) on spectrograms, digital, cfPWV .... embc_resnet18 (published R2 0.990)
  IET 2025    MLP, digital, 6 age groups ............................. iet_mlp       (published acc 0.927)
  IET 2025    1D CNN, digital, 6 age groups .......................... iet_cnn1d     (published acc 0.994)
  IET 2025    2D CNN on spectrograms, digital, 6 age groups .......... iet_cnn2d     (published acc 0.996)
  IET 2025    VGG-16 (ImageNet) on 32x32 spectrograms, digital ....... iet_vgg16     (published acc 0.998)
  ICCIA 2023  2-layer LSTM, radial PPG, 6 age groups ................. iccia_lstm_radial (published acc 0.970)
              same model trained on digital PPG for application to finger PPG ... iccia_lstm_digital
Usage: python reproduce_published.py [--quick] [--only key1,key2]
Outputs: results_repro/summary_repro.csv, results_repro/real_<key>.csv, results_repro/log.txt
"""
import argparse, csv, json, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--only", default=""); ap.add_argument("--skip_existing_real", action="store_true")
ap.add_argument("--predict_only", action="store_true", help="load the saved regression models and write their in-silico test-set predictions (PWDB factorial sensitivity analysis)")
ap.add_argument("--seed_offset", type=int, default=0, help="repeat training with seeds shifted by 100*offset; outputs go to results_repro/seed<offset>")
args = ap.parse_args()
OUT = os.path.join(HERE, "results_repro") if args.seed_offset == 0 else os.path.join(HERE, "results_repro", f"seed{args.seed_offset}")
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
SO = 100 * args.seed_offset
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log("=" * 70); log(time.strftime("%Y-%m-%d %H:%M:%S"), "torch", torch.__version__, DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")

DECISIONS = {
    "split": "regression papers: one stratified 80/20 split (age group) with 20% of training for validation, seed 42; classification papers: stratified 5-fold CV, 20% of each training part for validation, seed 42",
    "loss": "regression: MSE on the standardised target (mean/SD of the training split); classification: cross-entropy",
    "early stopping": "on validation loss with the published patience; best weights restored",
    "spectrogram": "STFT with the published nperseg = 76 and window, noverlap = 38 (scipy default), zero boundary padding, 10*log10 power, min-max per image",
    "sivip_spec channels": "3 channels = [log power, cos(phase), sin(phase)] (paper: 'amplitude and phase'); Conv2D on (time, frequency); pooled map flattened per time step into the BiLSTM",
    "regression head": "Dense(1) after attention",
    "padding": "Keras default 'valid' convolutions except IET 2D CNN ('same', otherwise the second 7x7 convolution does not fit)",
    "pretrained": "torchvision ImageNet weights; all layers trainable (freezing not stated); spectrogram replicated to 3 channels with ImageNet normalisation",
    "lstm (v2)": "ICCIA LSTM: 100 Hz decimation, packed to true length (hidden state at the end of the beat), standardised input, gradient clipping 1, lr 3e-3, patience 50 (literal 500 Hz setting did not train)",
}
for k, v in DECISIONS.items(): log(f"DECISION {k}: {v}")

P = np.load(os.path.join(HERE, "pwdb_500.npz"))
COH = {"mcd": np.load(os.path.join(HERE, "real_500.npz"))}
import glob
for fn in sorted(glob.glob(os.path.join(HERE, "*_500.npz"))):
    nm = os.path.basename(fn)[:-8]
    if nm not in ("pwdb", "real"): COH[nm] = np.load(fn)
log("external cohorts:", [k for k in COH])
MODELS_DIR = os.path.join(OUT, "models"); os.makedirs(MODELS_DIR, exist_ok=True)
Rz = COH["mcd"]
AGES = np.array([25, 35, 45, 55, 65, 75], np.float32)
age = P["age"]; pwv = P["pwv"]; cls = np.searchsorted(AGES, age).astype(np.int64)
rec_age = Rz["rec_age"]
log("PWDB", P["digital_x"].shape, "real recordings", len(rec_age))

def T(a, dt=torch.float32): return torch.as_tensor(np.asarray(a), dtype=dt, device=DEV)

# ------------------------------------------------------------------ spectrograms (torch, batch)
def spec(x, window, out_hw=None, phase=False):
    x = T(x).float(); n = 76
    win = torch.hann_window(n, periodic=False, device=DEV) if window == "hann" else torch.hamming_window(n, periodic=False, device=DEV)
    S = torch.stft(x, n_fft=n, hop_length=38, win_length=n, window=win, center=True, pad_mode="constant", return_complex=True)  # B,F,T
    pw = 10 * torch.log10(S.abs() ** 2 + 1e-10)
    lo = pw.amin(dim=(1, 2), keepdim=True); hi = pw.amax(dim=(1, 2), keepdim=True); pw = (pw - lo) / (hi - lo + 1e-9)
    img = pw.transpose(1, 2).unsqueeze(1)                                    # B,1,T,F  (time, frequency)
    if phase:
        ph = torch.angle(S).transpose(1, 2).unsqueeze(1); img = torch.cat([img, torch.cos(ph), torch.sin(ph)], 1)
    if out_hw is not None: img = F.interpolate(img, size=out_hw, mode="bilinear", align_corners=False)
    return img

IMNET_M = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); IMNET_S = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def imnet(img):  # B,1,H,W in [0,1] -> B,3,H,W normalised
    return (img.repeat(1, 3, 1, 1) - IMNET_M.to(img.device)) / IMNET_S.to(img.device)

# ------------------------------------------------------------------ models
class Attn(nn.Module):
    def __init__(self, d):
        super().__init__(); self.W = nn.Linear(d, d); self.u = nn.Linear(d, 1, bias=False)
    def forward(self, h):
        a = torch.softmax(self.u(torch.tanh(self.W(h))), dim=1); return (a * h).sum(1)

class SivipCNNBiLSTMAttn(nn.Module):           # SIViP 2024, 1D
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 16, 3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2, stride=4))
        self.lstm = nn.LSTM(16, 64, batch_first=True, bidirectional=True); self.drop = nn.Dropout(0.2)
        self.att = Attn(128); self.out = nn.Linear(128, 1)
    def forward(self, x):
        h = self.conv(x.unsqueeze(1)).transpose(1, 2); h, _ = self.lstm(h); return self.out(self.att(self.drop(h))).squeeze(1)

class SivipSpec(nn.Module):                    # SIViP 2024, spectrogram
    def __init__(self, tf):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 16, 3), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2, stride=4))
        t, f = tf; t2 = (t - 2 - 2) // 4 + 1; f2 = (f - 2 - 2) // 4 + 1
        self.lstm = nn.LSTM(16 * f2, 64, batch_first=True, bidirectional=True); self.drop = nn.Dropout(0.2)
        self.att = Attn(128); self.out = nn.Linear(128, 1)
    def forward(self, img):
        h = self.conv(img)                                   # B,16,T',F'
        h = h.permute(0, 2, 1, 3).flatten(2)                 # B,T',16*F'
        h, _ = self.lstm(h); return self.out(self.att(self.drop(h))).squeeze(1)

def make_resnet18():
    import torchvision
    try:
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); log("  ResNet-18 ImageNet weights loaded")
    except Exception as e:
        m = torchvision.models.resnet18(weights=None); log("  WARNING ResNet-18 ImageNet weights unavailable, random init:", repr(e)[:120])
    m.fc = nn.Linear(512, 1); return m

class ResnetReg(nn.Module):
    def __init__(self): super().__init__(); self.m = make_resnet18()
    def forward(self, img): return self.m(imnet(img)).squeeze(1)

class IetMLP(nn.Module):
    def __init__(self, L):
        super().__init__(); self.f = nn.Sequential(nn.Linear(L, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 32), nn.Tanh(), nn.Linear(32, 6))
    def forward(self, x): return self.f(x)

class IetCNN1D(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(1, 32, 7), nn.ReLU(), nn.MaxPool1d(2), nn.Conv1d(32, 16, 7), nn.ReLU(), nn.MaxPool1d(2), nn.Flatten())
        n = ((L - 6) // 2 - 6) // 2 * 16
        self.h = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 6))
    def forward(self, x): return self.h(self.f(x.unsqueeze(1)))

class IetCNN2D(nn.Module):
    def __init__(self, tf):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 7, padding=3), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 32, 7, padding=3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())
        t, f = tf; n = 32 * (t // 2 // 2) * (f // 2 // 2)
        self.h = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 6))
    def forward(self, img): return self.h(self.f(img))

class IetVGG16(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        try:
            v = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1); log("  VGG-16 ImageNet weights loaded")
        except Exception as e:
            v = torchvision.models.vgg16(weights=None); log("  WARNING VGG-16 ImageNet weights unavailable, random init:", repr(e)[:120])
        self.f = v.features; self.out = nn.Linear(512, 6)
    def forward(self, img): return self.out(torch.flatten(self.f(imnet(img)), 1))

class IcciaLSTM(nn.Module):
    """ICCIA 2023: 2 x LSTM(128) -> Dense(6). The paper does not state padding, sampling rate or input scaling.
    At the literal setting (500 Hz, ~490 steps, min-max 0-1 input, post-zero-padding, last-step readout) the network did
    not train (5-fold accuracy 0.48; with packing to the true length 0.30, i.e. near chance). Version 2 (reported):
    the beat is decimated to 100 Hz (every 5th sample; the beat is band-limited below 12 Hz), packed to its true length,
    standardised with the PWDB training-set mean/SD of the samples, and trained with gradient-norm clipping at 1."""
    def __init__(self, mu, sd):
        super().__init__(); self.l = nn.LSTM(1, 128, num_layers=2, batch_first=True); self.out = nn.Linear(128, 6); self.mu, self.sd = mu, sd
    def forward(self, x):
        nz = (x != 0).float(); L = x.shape[1] - torch.argmax(torch.flip(nz, [1]), 1)
        x = (x[:, ::5] - self.mu) / self.sd; L = torch.clamp((L + 4) // 5, min=2).cpu()
        pk = nn.utils.rnn.pack_padded_sequence(x.unsqueeze(2), L, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.l(pk); return self.out(h[-1])
def _nzstats(X): v = X[:, ::5]; v = v[v != 0]; return float(v.mean()), float(v.std())
LSTM_STATS = {s: _nzstats(P[f"{s}_x"]) for s in ("radial", "digital")}

# ------------------------------------------------------------------ specification of each published model
L = P["digital_x"].shape[1]
TF_HANN = tuple(spec(P["digital_x"][:2], "hann").shape[2:])
SPECS = {
    "sivip_1d":      dict(site="digital", task="reg", make=lambda: SivipCNNBiLSTMAttn(), inp=lambda x: T(x), lr=1e-3, bs=16, epochs=500, patience=50, published="R2 0.992"),
    "sivip_spec":    dict(site="digital", task="reg", make=lambda: SivipSpec(TF_HANN), inp=lambda x: spec(x, "hann", phase=True), lr=1e-3, bs=16, epochs=500, patience=50, published="R2 0.996"),
    "embc_resnet18": dict(site="digital", task="reg", make=lambda: ResnetReg(), inp=lambda x: spec(x, "hamming", (224, 224)), lr=1e-3, bs=64, epochs=200, patience=20, published="R2 0.990"),
    "iet_mlp":       dict(site="digital", task="cls", make=lambda: IetMLP(L), inp=lambda x: T(x), lr=1e-3, bs=32, epochs=100, patience=10, published="acc 0.927"),
    "iet_cnn1d":     dict(site="digital", task="cls", make=lambda: IetCNN1D(L), inp=lambda x: T(x), lr=1e-3, bs=32, epochs=100, patience=10, published="acc 0.994"),
    "iet_cnn2d":     dict(site="digital", task="cls", make=lambda: IetCNN2D(TF_HANN), inp=lambda x: spec(x, "hann"), lr=1e-3, bs=32, epochs=100, patience=10, published="acc 0.996"),
    "iet_vgg16":     dict(site="digital", task="cls", make=lambda: IetVGG16(), inp=lambda x: spec(x, "hann", (32, 32)), lr=1e-4, bs=32, epochs=100, patience=10, published="acc 0.998"),
    "iccia_lstm_radial":  dict(site="radial", task="cls", make=lambda: IcciaLSTM(*LSTM_STATS["radial"]), inp=lambda x: T(x), lr=3e-3, bs=64, epochs=400, patience=50, clip=1.0, published="acc 0.970"),
    "iccia_lstm_digital": dict(site="digital", task="cls", make=lambda: IcciaLSTM(*LSTM_STATS["digital"]), inp=lambda x: T(x), lr=3e-3, bs=64, epochs=400, patience=50, clip=1.0, published="(digital variant, not published)"),
}
if args.only: SPECS = {k: v for k, v in SPECS.items() if k in args.only.split(",")}

def strat_folds(y, k, seed):
    rng = np.random.default_rng(seed); f = np.zeros(len(y), int)
    for c in np.unique(y):
        i = rng.permutation(np.where(y == c)[0]); f[i] = np.arange(len(i)) % k
    return f

def batches(n, bs, rng):
    p = rng.permutation(n); return [p[i:i + bs] for i in range(0, n, bs)]

def fit(sp, Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = sp["make"]().to(DEV); opt = torch.optim.Adam(m.parameters(), lr=sp["lr"])
    reg = sp["task"] == "reg"
    mu, sd = (float(ytr.mean()), float(ytr.std())) if reg else (0.0, 1.0)
    yt = T((ytr - mu) / sd) if reg else T(ytr, torch.long); yv = T((yva - mu) / sd) if reg else T(yva, torch.long)
    lossf = nn.MSELoss() if reg else nn.CrossEntropyLoss()
    epochs, pat = (2, 2) if args.quick else (sp["epochs"], sp["patience"])
    best, bad, state, ep_best = 1e18, 0, None, 0
    for ep in range(epochs):
        m.train()
        for j in batches(len(Xtr), sp["bs"], rng):
            if len(j) < 2: continue
            opt.zero_grad(); out = m(sp["inp"](Xtr[j])); l = lossf(out, yt[j]); l.backward()
            if sp.get("clip"): nn.utils.clip_grad_norm_(m.parameters(), sp["clip"])
            opt.step()
        vl = evaluate_loss(m, sp, Xva, yv, lossf)
        if vl < best - 1e-7: best, bad, state, ep_best = vl, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}, ep
        else:
            bad += 1
            if bad >= pat: break
    m.load_state_dict(state); m.eval(); m.mu, m.sd = mu, sd; m.ep_best = ep_best; return m

def run_batches(m, sp, X, bs=256):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs): out.append(m(sp["inp"](X[i:i + bs])).float().cpu())
    return torch.cat(out)

def evaluate_loss(m, sp, X, y, lossf): return float(lossf(run_batches(m, sp, X).to(DEV), y))

def predict(m, sp, X):
    o = run_batches(m, sp, X)
    return (o.numpy() * m.sd + m.mu) if sp["task"] == "reg" else torch.softmax(o, 1).numpy()

def reg_metrics(y, p):
    return dict(R2=round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 4), RMSE=round(float(np.sqrt(((y - p) ** 2).mean())), 4),
                MAPE=round(float(100 * np.mean(np.abs((y - p) / y))), 3), r=round(float(np.corrcoef(y, p)[0, 1]), 4))

def real_inputs(var, Z=None):
    Z = Rz if Z is None else Z
    x = Z[f"{var}_x"].astype(np.float32); n, k, Lr = x.shape
    return x.reshape(n * k, Lr), Z[f"{var}_ens"].astype(np.float32), n, k

rows = []
def save_rows():
    fn = "summary_repro.csv" if not args.only else "summary_repro_" + args.only.replace(",", "_") + ".csv"
    with open(os.path.join(OUT, fn), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)

def run_one(key, sp):
    t0 = time.time(); log(f"--- {key}  (published {sp['published']})")
    X = P[f"{sp['site']}_x"]
    real = {}
    if args.predict_only:
        if sp["task"] != "reg": return
        f5 = strat_folds(cls, 5, 42); te = np.where(f5 == 0)[0]
        ck = torch.load(os.path.join(MODELS_DIR, f"{key}.pt"), map_location=DEV); m = sp["make"]().to(DEV); m.load_state_dict(ck["state"]); m.mu, m.sd = ck["mu"], ck["sd"]
        p = predict(m, sp, X[te]); np.savetxt(os.path.join(OUT, f"insilico_test_{key}.csv"), np.c_[P["subject"][te], age[te], pwv[te], p], delimiter=",", header="subject,age,pwv,pred", comments="", fmt="%.5f")
        log(f"  {key}: in-silico test predictions written ({len(te)}), R2 {1 - ((pwv[te] - p) ** 2).sum() / ((pwv[te] - pwv[te].mean()) ** 2).sum():.4f}"); return
    if sp["task"] == "reg":
        f5 = strat_folds(cls, 5, 42); te = f5 == 0; tr = ~te
        fv = strat_folds(cls[tr], 5, 43); itr, iva = np.where(tr)[0][fv != 0], np.where(tr)[0][fv == 0]
        if args.quick: itr, iva, te = itr[:256], iva[:64], np.where(te)[0][:64]
        m = fit(sp, X[itr], pwv[itr], X[iva], pwv[iva], 42 + SO)
        torch.save(dict(state=m.state_dict(), mu=m.mu, sd=m.sd), os.path.join(MODELS_DIR, f"{key}.pt"))
        p = predict(m, sp, X[te]); met = reg_metrics(pwv[te], p)
        d = dict(model=key, kind="in silico test", n=int(np.size(p)), best_epoch=m.ep_best, **met); rows.append(d); log("  ", json.dumps(d))
        for coh, Z in COH.items():
            real[coh] = {}
            for var in ["bp", "lp"]:
                xb, xe, n, k = real_inputs(var, Z)
                real[coh][f"{var}_beats"] = predict(m, sp, xb).reshape(n, k).mean(1); real[coh][f"{var}_ens"] = predict(m, sp, xe)
    else:
        f5 = strat_folds(cls, 5, 42); accs = []; models = []
        for k in range(1 if args.quick else 5):
            te = np.where(f5 == k)[0]; tr = np.where(f5 != k)[0]
            fv = strat_folds(cls[tr], 5, 43 + k); itr, iva = tr[fv != 0], tr[fv == 0]
            if args.quick: itr, iva, te = itr[:256], iva[:64], te[:64]
            m = fit(sp, X[itr], cls[itr], X[iva], cls[iva], 42 + k + SO)
            torch.save(dict(state=m.state_dict(), mu=m.mu, sd=m.sd), os.path.join(MODELS_DIR, f"{key}{'_v2' if key.startswith('iccia') else ''}_fold{k}.pt"))
            pr = predict(m, sp, X[te]); acc = float((pr.argmax(1) == cls[te]).mean()); accs.append(acc); models.append(m)
            log(f"    fold {k} acc {acc:.4f} best epoch {m.ep_best}")
        d = dict(model=key, kind="in silico CV", n=len(accs), acc=round(float(np.mean(accs)), 4), acc_sd=round(float(np.std(accs)), 4)); rows.append(d); log("  ", json.dumps(d))
        for coh, Z in COH.items():
            real[coh] = {}
            for var in ["bp", "lp"]:
                xb, xe, n, kk = real_inputs(var, Z)
                pb = np.mean([predict(m, sp, xb) for m in models], 0).reshape(n, kk, 6).mean(1); pe = np.mean([predict(m, sp, xe) for m in models], 0)
                for nm, pp in [("beats", pb), ("ens", pe)]:
                    real[coh][f"{var}_{nm}"] = pp @ AGES; real[coh][f"{var}_{nm}_cls"] = AGES[pp.argmax(1)]
    for coh, Z in COH.items():
        rr = real[coh]; ra = Z["rec_age"]
        np.savetxt(os.path.join(OUT, f"real_{coh}_{key}{'_v2' if key.startswith('iccia') else ''}.csv"), np.c_[Z["rec_subject"], ra, Z["rec_after"], *[rr[k] for k in sorted(rr)]],
                   delimiter=",", header="subject,age,after," + ",".join(sorted(rr)), comments="", fmt="%.4f")
        for var in ["bp", "lp"]:
            pr = rr[f"{var}_beats"]
            d = dict(model=key, kind=f"{coh} {var}", n=len(ra), r_age=round(float(np.corrcoef(ra, pr)[0, 1]), 4),
                     mean_pred=round(float(pr.mean()), 3), sd_pred=round(float(pr.std()), 3)); rows.append(d); log("  ", json.dumps(d))
    save_rows(); log(f"  time {time.time() - t0:.0f} s")
for key, sp in SPECS.items():
    try: run_one(key, sp)
    except Exception as e:
        import traceback; log(f"  FAILED {key}: {e!r}"); log(traceback.format_exc()[-1500:])
        if DEV.type == "cuda": torch.cuda.empty_cache()
log("DONE reproduction", time.strftime("%Y-%m-%d %H:%M:%S"))
