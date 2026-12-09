"""PWDB radial PPG and radial pressure processed exactly like the Aurora-BP wrist signals and the finger cohorts
(beat repeated 12 times, 100 Hz, 30 dB noise, 0.5-10 Hz band-pass, onset re-detection; identical feature code); also
digital PPG for reference. Feature-age correlations (unadjusted; partial given HR; partial given HR and brachial SBP).
Usage: python 46_pwdb_radial_signals.py <pwdb_dir> <results_dir>"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from ppg_features import beat_features
P, R = Path(sys.argv[1]), Path(sys.argv[2]); rng = np.random.default_rng(7); B, A = butter(2, [0.5 / 50, 10 / 50], btype="band")
hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
sbpcol = [c for c in hp.columns if c.lower().startswith("sbp_b") or c.lower().startswith("sbp_brachial")]
print("SBP column", sbpcol[:3])
def hb(b0, snr_db=30.0, n=12):
    x = resample_poly(np.tile(b0 - b0.mean(), n), 1, 5); sig = x - x.mean(); x = x + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** (snr_db / 10)), len(x))
    x = filtfilt(B, A, x); L = len(x) // n; mid = x[5 * L: 7 * L]; on = int(np.argmin(mid[:L])); return x[5 * L + on: 6 * L + on]
F = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c"]; rows = []
for site, fn in [("PWDB radial PPG", "PWs_Radial_PPG.csv"), ("PWDB radial pressure", "PWs_Radial_P.csv"), ("PWDB digital PPG", "PWs_Digital_PPG.csv")]:
    d = pd.read_csv(P / "csv" / fn); d.columns = [c.strip() for c in d.columns]; d = d.set_index("Subject Number"); feats = []
    for s in d.index:
        b0 = d.loc[s].values.astype(float); b0 = b0[~np.isnan(b0)]
        try: f = beat_features(hb(b0), 100.0); f.update(age=hp.loc[s, "age [years]"], hr=hp.loc[s, "HR [bpm]"], sbp=hp.loc[s, sbpcol[0]] if sbpcol else np.nan); feats.append(f)
        except Exception: pass
    X = pd.DataFrame(feats)
    def pc(f, cov):
        x = X[[f, "age"] + cov].dropna(); Z = np.c_[np.ones(len(x)), x[cov].values] if cov else np.ones((len(x), 1))
        ra = x.age - Z @ np.linalg.lstsq(Z, x.age, rcond=None)[0]; rf = x[f] - Z @ np.linalg.lstsq(Z, x[f], rcond=None)[0]; return np.corrcoef(ra, rf)[0, 1]
    for f in F: rows.append(dict(signal=site, feature=f, n=len(X), r=pc(f, []), r_adj_hr=pc(f, ["hr"]), r_adj_hr_sbp=pc(f, ["hr", "sbp"])))
    print(site, len(X), flush=True)
o = pd.DataFrame(rows); o.round(3).to_csv(R / "pwdb_radial_feature_age.csv", index=False); print(o.pivot(index="feature", columns="signal", values="r").round(2))
