"""Effect of PPG sampling rate (500 -> 100 -> 30 Hz) on finger-PPG features and
cfPWV / age prediction in the Pulse Wave Database (digital PPG).

Features are re-extracted at each rate (derivatives computed at the reduced rate,
as a real device would), with and without additive white noise (30 dB SNR).

Usage: python sim_sampling_rate.py <pwdb_dir> <out_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import resample_poly, savgol_filter, butter, filtfilt
BL, AL = butter(4, 12 / 250, btype='low')  # identical 12 Hz low-pass applied at 500 Hz before any decimation
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

pw_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2]); out_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

def clean(d):
    d.columns = [c.strip() for c in d.columns]; return d.set_index("Subject Number")
hp = clean(pd.read_csv(pw_dir / "pwdb_haemod_params.csv"))
dig = clean(pd.read_csv(pw_dir / "csv" / "PWs_Digital_PPG.csv"))

def features(b, fs):
    """Li et al. features + SDPPG (a-e) indices on one beat sampled at fs."""
    out = {}
    T = len(b) / fs
    b = (b - b.min()) / (b.max() - b.min())
    ipk = int(np.argmax(b)); out["ct"] = ipk / fs; out["ctr"] = out["ct"] / T
    out["k"] = b.mean()                                     # (Qm-Qmin)/(Qmax-Qmin) after normalisation
    d1 = np.gradient(b) * fs
    win = max(5, int(round(0.03 * fs)) | 1)                 # ~30 ms smoothing before 2nd derivative
    d2 = np.gradient(savgol_filter(d1, win, 2) if win < len(d1) else d1) * fs
    ie = ipk + int(np.argmin(d1[ipk:])); lvl = b[ie]
    out["mtt"] = int(np.argmax(b[: ipk + 1] >= lvl)) / fs
    out["max_upslope"] = d1[: ipk + 1].max()
    # SDPPG: a = max of d2 in early systole, then alternating extrema b,c,d,e
    n_sys = int(0.6 * len(b))
    ia = int(np.argmax(d2[: max(ipk, 2)]))
    pts, sign, i = [("a", ia)], -1, ia
    for name in "bcde":
        seg = d2[i + 1: n_sys]
        if len(seg) < 2: break
        # next local extremum of the required sign
        cand = np.where(np.diff(np.sign(np.diff(seg))) == (2 if sign < 0 else -2))[0]
        if len(cand) == 0: break
        i = i + 2 + cand[0]; pts.append((name, i)); sign *= -1
    v = {n: d2[j] for n, j in pts}; t = {n: j / fs for n, j in pts}
    a = v.get("a", np.nan)
    for n in "bcde":
        out[f"{n}/a"] = v.get(n, np.nan) / a if a else np.nan
        out[f"t_{n}"] = t.get(n, np.nan)
    out["agi"] = (v.get("b", np.nan) - v.get("c", np.nan) - v.get("d", np.nan) - v.get("e", np.nan)) / a if a else np.nan
    return out

def build(fs, snr_db=None):
    rows = {}
    for s in dig.index:
        b = dig.loc[s].values.astype(float); b = b[~np.isnan(b)]
        if snr_db is not None:
            sig = b - b.mean(); b = b + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** (snr_db / 10)), len(b))
        bb = filtfilt(BL, AL, np.r_[b, b, b]); n0 = len(b); b = bb[n0: 2 * n0]   # periodic, zero-phase
        if fs != 500:
            up, down = {100: (1, 5), 30: (3, 50)}[fs]
            b = resample_poly(np.r_[b, b, b], up, down)      # periodic extension avoids edge artefacts
            n = len(b) // 3; b = b[n: 2 * n]
        try: rows[s] = features(b, fs)
        except Exception: rows[s] = {}
    return pd.DataFrame.from_dict(rows, orient="index")

def cv_r2(X, y, model):
    p = cross_val_predict(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model), X, y,
                          cv=KFold(10, shuffle=True, random_state=0))
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), np.abs(y - p).mean()

ref = None; res, stab = [], []
for snr in [None, 30]:
    for fs in [500, 100, 30]:
        F = build(fs, snr); tag = f"{fs} Hz" + ("" if snr is None else f", {snr} dB SNR")
        if fs == 500 and snr is None: ref = F
        for target, col in [("cfPWV", "PWV_cf [m/s]"), ("age", "age [years]")]:
            y = hp.loc[F.index, col].values
            for mname, m in [("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25))),
                             ("gboost", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0))]:
                r2, mae = cv_r2(F.values, y, m)
                res.append(dict(condition=tag, target=target, model=mname, R2=round(r2, 3), MAE=round(mae, 3)))
                print(f"{tag:18s} {target:6s} {mname:6s} R2={r2:.3f} MAE={mae:.3f}", flush=True)
        for c in F.columns:  # agreement of each feature with its 500 Hz noise-free value
            a, b = ref[c], F[c]; ok = a.notna() & b.notna()
            stab.append(dict(condition=tag, feature=c, r_vs_500Hz=round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3) if ok.sum() > 10 else np.nan,
                             extracted=round(float(b.notna().mean()), 3),
                             r_with_cfPWV=round(float(np.corrcoef(b[ok], hp.loc[b[ok].index, "PWV_cf [m/s]"])[0, 1]), 3) if ok.sum() > 10 else np.nan))

pd.DataFrame(res).to_csv(out_dir / "sim_sampling_rate_models.csv", index=False)
st = pd.DataFrame(stab); st.to_csv(out_dir / "sim_sampling_rate_features.csv", index=False)
print(st.pivot(index="feature", columns="condition", values="r_vs_500Hz").to_string())
