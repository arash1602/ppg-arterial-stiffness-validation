"""Matched in-silico vs in-vivo comparison using the Li et al. (CMPB 2022) wrist-PPG
feature set (HR, CT, CTR, K, MTT) and finger-to-toe PPG timing.

In silico : Pulse Wave Database, radial ("wrist") PPG, digital->ant. tibial onset delay
In vivo   : Hefei cohort spreadsheet (Huawei wrist PPG, Complior cfPWV, 0.8 convention)

Usage: python matched_sim_vs_real.py <pwdb_dir> <hefei_xlsx> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

pw_dir, xlsx, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
FS = 500.0
FEATS = ["hr", "ct", "ctr", "k", "mtt"]

# ---------------------------------------------------------------- in silico
def li_features(beat, fs=FS):
    """Li et al. features on one PPG beat (onset at sample 0)."""
    b = beat[~np.isnan(beat)]
    if len(b) < 50:
        return dict(ct=np.nan, ctr=np.nan, k=np.nan, mtt=np.nan)
    T = len(b) / fs
    ipk = int(np.argmax(b))
    ct = ipk / fs
    qmin, qmax, qm = b.min(), b.max(), b.mean()
    k = (qm - qmin) / (qmax - qmin)
    d1 = np.gradient(b)
    ie = ipk + int(np.argmin(d1[ipk:]))           # point E: valley of 1st derivative (downslope)
    level = b[ie]                                  # point F amplitude
    up = b[: ipk + 1]
    ig = int(np.argmax(up >= level))               # point G: same amplitude on upstroke
    mtt = ig / fs                                  # MTT = A -> G
    return dict(ct=ct, ctr=ct / T, k=k, mtt=mtt)

def clean(d):
    d.columns = [c.strip() for c in d.columns]
    return d.set_index("Subject Number")

hp = clean(pd.read_csv(pw_dir / "pwdb_haemod_params.csv"))
on = clean(pd.read_csv(pw_dir / "pwdb_onset_times.csv"))
rad = clean(pd.read_csv(pw_dir / "csv" / "PWs_Radial_PPG.csv"))
sim = pd.DataFrame([li_features(rad.loc[s].values.astype(float)) for s in rad.index], index=rad.index)
sim["age"] = hp["age [years]"]
sim["hr"] = hp["HR [bpm]"]
sim["y"] = hp["PWV_cf [m/s]"]
sim["ft_dt"] = on["AntTibial_PPG"] - on["Digital_PPG"]
sim.loc[~sim["ft_dt"].between(0, 0.25), "ft_dt"] = np.nan
sim.to_csv(out_dir / "sim_li_features.csv")

# ---------------------------------------------------------------- in vivo
h = pd.read_excel(xlsx)
h.columns = [str(c).replace("\n", " ") for c in h.columns]
h = h[h.iloc[:, 0].astype(str).str.startswith("HW")]
C = list(h.columns); num = lambda i: pd.to_numeric(h[C[i]], errors="coerce")
real = pd.DataFrame({
    "age": num(1), "sex": num(2), "height": num(3), "weight": num(4), "bmi": num(5),
    "y": num(19),                    # cfPWV3 = 0.8 x direct distance / dT (paper convention)
    "hr": num(36), "ct": num(41), "ctr": num(42), "k": num(52), "mtt": num(39),
    "ft_dt": num(30) / 1000.0,       # finger-toe time difference [s]
})
real = real[real["y"].notna()]
real.to_csv(out_dir / "hefei_li_features.csv", index=False)

# ---------------------------------------------------------------- evaluation
def cv(X, y, model, seeds=5):
    r2, mae = [], []
    for s in range(seeds):
        p = cross_val_predict(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model),
                              X, y, cv=KFold(10, shuffle=True, random_state=s))
        r2.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()); mae.append(np.abs(y - p).mean())
    return np.mean(r2), np.mean(mae)

def boot_delta_r2(Xa, Xb, y, n=300, seed=0):
    """Subject bootstrap of out-of-fold R2(B) - R2(A) using fixed OOF predictions."""
    m = RidgeCV(alphas=np.logspace(-3, 3, 25))
    pa = cross_val_predict(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m), Xa, y, cv=KFold(10, shuffle=True, random_state=0))
    pb = cross_val_predict(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m), Xb, y, cv=KFold(10, shuffle=True, random_state=0))
    rng = np.random.default_rng(seed); ds = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); yi = y[i]; sst = ((yi - yi.mean()) ** 2).sum()
        ds.append((1 - ((yi - pb[i]) ** 2).sum() / sst) - (1 - ((yi - pa[i]) ** 2).sum() / sst))
    return np.mean(ds), np.percentile(ds, 2.5), np.percentile(ds, 97.5)

def partial_r(d, x):
    d = d[[x, "y", "age"]].dropna()
    A = np.c_[np.ones(len(d)), d["age"]]
    rx = d[x] - A @ np.linalg.lstsq(A, d[x], rcond=None)[0]
    ry = d["y"] - A @ np.linalg.lstsq(A, d["y"], rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1]), float(d[[x, "y"]].corr().iloc[0, 1]), len(d)

rows, prs, deltas = [], [], []
for name, d, demo in [("in silico (PWDB, radial PPG)", sim, ["age"]),
                      ("in vivo (Hefei, wrist PPG)", real, ["age", "sex", "bmi"])]:
    y = d["y"].values
    sets = {"demographics": demo, "wrist morphology (Li et al.)": FEATS,
            "demographics + morphology": demo + FEATS}
    for mname, model in [("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25))),
                         ("gboost", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=0))]:
        for sname, cols in sets.items():
            r2, mae = cv(d[cols].values, y, model)
            rows.append(dict(dataset=name, model=mname, features=sname, n=len(d), R2=round(r2, 3), MAE=round(mae, 3)))
            print(f"{name:30s} {mname:6s} {sname:30s} R2={r2:.3f} MAE={mae:.2f}", flush=True)
    dm, lo, hi = boot_delta_r2(d[demo].values, d[demo + FEATS].values, y)
    deltas.append(dict(dataset=name, comparison="adding wrist morphology to demographics", dR2=round(dm, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3)))
    sub = d[d["ft_dt"].notna()]
    dm, lo, hi = boot_delta_r2(sub[demo].values, sub[demo + ["ft_dt"]].values, sub["y"].values)
    deltas.append(dict(dataset=name, comparison=f"adding finger-toe timing to demographics (n={len(sub)})", dR2=round(dm, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3)))
    for f in FEATS + ["ft_dt"]:
        pr, r, nn = partial_r(d, f)
        prs.append(dict(dataset=name, feature=f, r=round(r, 3), partial_r_age=round(pr, 3), n=nn))

pd.DataFrame(rows).to_csv(out_dir / "matched_model_comparison.csv", index=False)
pd.DataFrame(prs).to_csv(out_dir / "matched_feature_correlations.csv", index=False)
pd.DataFrame(deltas).to_csv(out_dir / "matched_incremental_value.csv", index=False)
print(pd.DataFrame(prs).pivot(index="feature", columns="dataset", values=["r", "partial_r_age"]).to_string())
print(pd.DataFrame(deltas).to_string())
