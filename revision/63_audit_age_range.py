"""Revision: correlation of each published model's output with age, all ages and within the PWDB age range (25-75 y).
Inputs: res/ (repro_feature_models_real.csv from 33_, external_*_predictions.csv from 37_) and gpu/ (real_*.csv from
reproduce_published.py, seeds in gpu/, gpu/seed1/, gpu/seed2/). Bootstrap seed 1, B = 2000. Output: audit_age_range.csv"""
import numpy as np, pandas as pd, sys
from pathlib import Path
R, G = Path("res"), Path("gpu"); rng = np.random.default_rng(1)
MODELS = [("access_radial","IEEE Access 2025: XGBoost (radial)"),("access_digital","IEEE Access 2025: XGBoost (digital)"),("embc_resnet18","EMBC 2024: ResNet-18"),
 ("sivip_spec","SIViP 2024: CNN-BiLSTM (spectrogram)"),("sivip_1d","SIViP 2024: CNN-BiLSTM (1D)"),("iet_cnn2d","IET WSS 2025: 2D CNN"),("icrom_svm","ICRoM 2023: SVM"),
 ("iccia_lstm_radial","ICCIA 2023: LSTM (radial)"),("iccia_lstm_digital","ICCIA 2023: LSTM (digital)"),("icrom_knn","ICRoM 2023: KNN"),("iet_cnn1d","IET WSS 2025: 1D CNN"),
 ("icrom_dt","ICRoM 2023: Decision tree"),("iet_mlp","IET WSS 2025: MLP"),("iet_vgg16","IET WSS 2025: VGG-16")]
FEAT = {"access_radial": "access_xgb_radial", "access_digital": "access_xgb_digital"}
def preds(key, coh):
    if key.startswith(("access", "icrom")):
        if coh == "mcd":
            d = pd.read_csv(R / "repro_feature_models_real.csv"); return d.subject.values, d.age.values, d[f"{FEAT.get(key, key)}_bp"].values
        d = pd.read_csv(R / f"external_{coh}_predictions.csv"); return d.id.values, d.age.values, d[f"{key}_bp"].values
    outs = []
    for sd in ([""] if key.startswith("iccia") else ["", "seed1/", "seed2/"]):
        f = G / f"{sd}real_{coh}_{key}.csv"   # ICCIA: first-version seed-0 outputs, as in the published Table 4
        if f.exists(): d = pd.read_csv(f); outs.append(d.bp_beats.values); base = d
    return base.subject.values, base.age.values, np.mean(outs, 0)
def boot(g, a, p, B=2000):
    u, inv = np.unique(g, return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(u))]; rs = []
    for _ in range(B):
        j = np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))]); rs.append(np.corrcoef(a[j], p[j])[0, 1])
    rs = np.array(rs); return np.percentile(rs, [2.5, 97.5]), np.std(np.arctanh(np.clip(rs, -.999, .999)))
def dl(z, se):
    w = 1 / se**2; zf = (w * z).sum() / w.sum(); Q = (w * (z - zf)**2).sum(); k = len(z)
    t2 = max(0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum())); ws = 1 / (se**2 + t2); zr = (ws * z).sum() / ws.sum(); s = np.sqrt(1 / ws.sum())
    return np.tanh(zr), np.tanh(zr - 1.96 * s), np.tanh(zr + 1.96 * s)
rows = []
for lo, hi, lab in [(0, 200, "all ages"), (25, 75, "25-75 y (PWDB range)")]:
    for key, name in MODELS:
        d = dict(model=name, ages=lab); zs, ses = [], []
        for coh in ["mcd", "ppgbp", "vitaldb"]:
            g, a, p = preds(key, coh); m = (a >= lo) & (a <= hi) & np.isfinite(p); g, a, p = g[m], a[m], p[m]
            r = np.corrcoef(a, p)[0, 1]; ci, se = boot(g, a, p); d[f"{coh}_n"] = len(np.unique(g)); d[f"{coh}_r"] = r; d[f"{coh}_lo"], d[f"{coh}_hi"] = ci
            zs.append(np.arctanh(r)); ses.append(se)
        d["pooled"], d["pooled_lo"], d["pooled_hi"] = dl(np.array(zs), np.array(ses)); rows.append(d)
T = pd.DataFrame(rows); T.to_csv("audit_age_range.csv", index=False)
pd.set_option("display.width", 250); print(T[["model","ages","mcd_n","mcd_r","ppgbp_n","ppgbp_r","vitaldb_n","vitaldb_r","pooled","pooled_lo","pooled_hi"]].round(2).to_string(index=False))
