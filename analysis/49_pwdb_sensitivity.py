"""PWDB radial pressure and radial PPG: feature-age correlations under the same preprocessing variants as the Aurora-BP
sensitivity analysis (48_...): filters 0.5-10 [primary], 0.5-8, 0.5-15 Hz band-pass, 12 Hz low-pass; derivative windows
5 samples [primary] and 9 samples at 100 Hz. Usage: python 49_pwdb_sensitivity.py <pwdb_dir> <code_dir> <results_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, resample_poly
P, CODE, R = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
src = open(f"{CODE}/ppg_features.py").read(); FEATS = {}
for w in [0.03, 0.09]:
    ns = {}; exec(src.replace("int(round(0.03 * fs))", f"int(round({w} * fs))"), ns); FEATS[w] = ns["beat_features"]
FILT = {"bp 0.5-10 Hz": butter(2, [0.5 / 50, 10 / 50], btype="band"), "bp 0.5-8 Hz": butter(2, [0.5 / 50, 8 / 50], btype="band"),
        "bp 0.5-15 Hz": butter(2, [0.5 / 50, 15 / 50], btype="band"), "lp 12 Hz": butter(4, 12 / 50, btype="low")}
hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
rows = []
for sig, fn in [("pressure", "PWs_Radial_P.csv"), ("optical", "PWs_Radial_PPG.csv")]:
    d = pd.read_csv(P / "csv" / fn); d.columns = [c.strip() for c in d.columns]; d = d.set_index("Subject Number")
    for fname, (bb, aa) in FILT.items():
        rng = np.random.default_rng(7); F = {50: [], 90: []}; ages = []
        for s in d.index:
            b0 = d.loc[s].values.astype(float); b0 = b0[~np.isnan(b0)]
            x = resample_poly(np.tile(b0 - b0.mean(), 12), 1, 5); sg = x - x.mean(); x = x + rng.normal(0, np.sqrt(np.mean(sg ** 2) / 10 ** 3), len(x))
            x = filtfilt(bb, aa, x); L = len(x) // 12; mid = x[5 * L: 7 * L]; on = int(np.argmin(mid[:L])); b = x[5 * L + on: 6 * L + on]
            ages.append(hp.loc[s, "age [years]"])
            for w, lab in [(0.03, 50), (0.09, 90)]:
                if lab == 90 and fname != "bp 0.5-10 Hz": continue
                try: F[lab].append(FEATS[w](b, 100.0))
                except Exception: F[lab].append({})
        for lab in [50, 90]:
            if not F[lab]: continue
            X = pd.DataFrame(F[lab]); X["age"] = ages
            for k in ["ct", "ctr", "k", "max_upslope", "b/a", "c/a"]:
                x = X[[k, "age"]].dropna(); rows.append(dict(source="PWDB", filter=fname, deriv_window=f"{lab} ms", signal=sig, feature=k, n=len(x), r=np.corrcoef(x[k], x.age)[0, 1]))
        print(sig, fname, flush=True)
pd.DataFrame(rows).round(3).to_csv(R / "pwdb_sensitivity.csv", index=False)
print(pd.DataFrame(rows).pivot_table(index=["signal", "feature"], columns=["filter", "deriv_window"], values="r").round(2).to_string())
