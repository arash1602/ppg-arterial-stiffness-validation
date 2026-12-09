"""Audit of all 12 published PWDB models: in-silico reproduction vs published, and unchanged application to three
real finger-PPG cohorts (r of the model output with age; participant-cluster bootstrap 95% CI, B = 2000; pooled
DerSimonian-Laird random-effects Fisher-z estimate across cohorts with bootstrap SEs; fixed-effect also saved). Primary variant: 0.5-10 Hz band-pass, 8 beats
per recording averaged. Deep models: GPU run of 3 Nov 2026 (saved models); ICCIA LSTM: version 2 if present.
Deep models (except ICCIA): outputs averaged over the training seeds found in <gpu_repro_dir> (seed 0) and its seed1/, seed2/
subfolders; in-silico accuracy reported as mean +- SD over seeds; per-seed real-data r saved to audit_seed_range.csv.
Usage: python 39_audit_table.py <results_dir> <gpu_repro_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
O, G = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(1)
MODELS = [  # key, paper, model, target, published in-silico
    ("access_radial", "IEEE Access 2025", "XGBoost, 60 features (radial)", "cfPWV", "R2 0.993"),
    ("access_digital", "IEEE Access 2025", "XGBoost, 60 features (digital)", "cfPWV", "(digital variant)"),
    ("icrom_svm", "ICRoM 2023", "SVM, 21 features", "age group", "acc 0.99"),
    ("icrom_dt", "ICRoM 2023", "Decision tree, 21 features", "age group", "acc 0.67"),
    ("icrom_knn", "ICRoM 2023", "KNN, 21 features", "age group", "acc 0.76"),
    ("sivip_1d", "SIViP 2024", "CNN-BiLSTM-attention, 1D", "cfPWV", "R2 0.992"),
    ("sivip_spec", "SIViP 2024", "CNN-BiLSTM-attention, spectrogram", "cfPWV", "R2 0.996"),
    ("embc_resnet18", "EMBC 2024", "ResNet-18, spectrogram", "cfPWV", "R2 0.990"),
    ("iet_mlp", "IET WSS 2025", "MLP", "age group", "acc 0.927"),
    ("iet_cnn1d", "IET WSS 2025", "1D CNN", "age group", "acc 0.994"),
    ("iet_cnn2d", "IET WSS 2025", "2D CNN, spectrogram", "age group", "acc 0.996"),
    ("iet_vgg16", "IET WSS 2025", "VGG-16, spectrogram", "age group", "acc 0.998"),
    ("iccia_lstm_radial", "ICCIA 2023", "2-layer LSTM (radial)", "age group", "acc 0.970"),
    ("iccia_lstm_digital", "ICCIA 2023", "2-layer LSTM (digital)", "age group", "(digital variant)"),
]
FEAT = {"access_radial": "access_xgb_radial", "access_digital": "access_xgb_digital"}
fr = pd.read_csv(O / "repro_feature_models.csv"); gs = pd.read_csv(G / "summary_repro.csv")
v2s = G / "summary_repro_iccia_lstm_radial_iccia_lstm_digital.csv"; gs2 = pd.read_csv(v2s) if v2s.exists() else None
SEEDDIRS = [G] + [G / f"seed{k}" for k in (1, 2) if (G / f"seed{k}").exists()]
SEEDROWS = []

def insilico(key):
    if key.startswith(("access", "icrom")):
        r = fr[(fr.model == FEAT.get(key, key)) & (fr.kind == "in silico CV")].iloc[0]
        return f"R2 {r.R2:.3f}" if key.startswith("access") else f"acc {r.acc:.3f}"
    src = gs2 if (key.startswith("iccia") and gs2 is not None) else gs
    r = src[(src.model == key) & src.kind.str.contains("silico")].iloc[0]
    if key.startswith("iccia"): return f"R2 {r.R2:.3f}" if pd.notna(r.R2) else f"acc {r.acc:.3f}"
    vals = [r.R2 if pd.notna(r.R2) else r.acc]
    for sd in SEEDDIRS[1:]:
        for f in sd.glob("summary_repro*.csv"):
            q = pd.read_csv(f); q = q[(q.model == key) & q.kind.str.contains("silico")]
            if len(q): vals.append(q.R2.iloc[0] if pd.notna(q.R2.iloc[0]) else q.acc.iloc[0])
    lab = "R2" if pd.notna(r.R2) else "acc"
    return f"{lab} {np.mean(vals):.3f}" + (f" ± {np.std(vals, ddof=1):.3f} ({len(vals)} seeds)" if len(vals) > 1 else "")

def preds(key, coh, var="bp"):
    """returns (cluster id, age, prediction) per recording"""
    if key.startswith(("access", "icrom")):
        if coh == "mcd":
            d = pd.read_csv(O / "repro_feature_models_real.csv"); col = f"{FEAT.get(key, key)}_{var}"; return d.subject.values, d.age.values, d[col].values
        d = pd.read_csv(O / f"external_{coh}_predictions.csv"); return d.id.values, d.age.values, d[f"{key}_{var}"].values
    f = G / f"real_{coh}_{key}_v2.csv"
    if not (key.startswith("iccia") and f.exists()): f = G / f"real_{coh}_{key}.csv"
    d = pd.read_csv(f)
    if key.startswith("iccia"): return d.subject.values, d.age.values, d[f"{var}_beats"].values
    P = []
    for k, sd in enumerate(SEEDDIRS):
        ff = sd / f"real_{coh}_{key}.csv"
        if ff.exists():
            q = pd.read_csv(ff); assert np.allclose(q.age.values, d.age.values); P.append(q[f"{var}_beats"].values)
            SEEDROWS.append(dict(key=key, cohort=coh, variant=var, seed=k, r=np.corrcoef(q.age.values, P[-1])[0, 1]))
    return d.subject.values, d.age.values, np.mean(P, axis=0)

def cluster_boot(g, a, p, B=2000):
    u, inv = np.unique(g, return_inverse=True); idx = [np.where(inv == i)[0] for i in range(len(u))]
    rs = []
    for _ in range(B):
        j = np.concatenate([idx[i] for i in rng.integers(0, len(u), len(u))]); rs.append(np.corrcoef(a[j], p[j])[0, 1])
    rs = np.array(rs); return np.percentile(rs, [2.5, 97.5]), np.std(np.arctanh(np.clip(rs, -0.999, 0.999)))

rows = []
for key, paper, name, tgt, pub in MODELS:
    for var in ["bp", "lp"]:
        d = dict(key=key, paper=paper, model=name, target=tgt, published=pub, reproduced=insilico(key), variant=var); zs, ws = [], []
        for coh in ["mcd", "ppgbp", "vitaldb"]:
            g, a, p = preds(key, coh, var); r = np.corrcoef(a, p)[0, 1]; (lo, hi), se = cluster_boot(g, a, p, 2000 if var == "bp" else 500)
            d.update({f"{coh}_r": round(r, 3), f"{coh}_lo": round(lo, 3), f"{coh}_hi": round(hi, 3), f"{coh}_n": len(np.unique(g))})
            zs.append(np.arctanh(r)); ws.append(1 / se ** 2)
        zs, ws = np.array(zs), np.array(ws); z = (zs * ws).sum() / ws.sum(); s = 1 / np.sqrt(ws.sum())
        Q = (ws * (zs - z) ** 2).sum(); k = len(zs)
        tau2 = max(0.0, (Q - (k - 1)) / (ws.sum() - (ws ** 2).sum() / ws.sum()))     # DerSimonian-Laird
        wr = 1 / (1 / ws + tau2); zr = (zs * wr).sum() / wr.sum(); sr = 1 / np.sqrt(wr.sum())
        d.update(fixed_r=round(np.tanh(z), 3), fixed_lo=round(np.tanh(z - 1.96 * s), 3), fixed_hi=round(np.tanh(z + 1.96 * s), 3),
                 pooled_r=round(np.tanh(zr), 3), pooled_lo=round(np.tanh(zr - 1.96 * sr), 3), pooled_hi=round(np.tanh(zr + 1.96 * sr), 3),
                 tau2=round(tau2, 4), Q=round(Q, 2), I2=round(max(0, (Q - (k - 1)) / Q) * 100, 0) if Q > 0 else 0)
        rows.append(d); print(key, var, d["reproduced"], d["mcd_r"], d["ppgbp_r"], d["vitaldb_r"], "pooled", d["pooled_r"], flush=True)
T = pd.DataFrame(rows); T.to_csv(O / "audit_all_models.csv", index=False)
pd.DataFrame(SEEDROWS).to_csv(O / "audit_seed_range.csv", index=False)
