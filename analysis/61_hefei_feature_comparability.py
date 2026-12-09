"""Comparability check for the Hefei wrist-PPG features (investigators' pipeline): compare their correlations with age to
those of the same features computed with our pipeline on independent wrist PPG (Aurora-BP, both sets) and on PWDB simulated
radial PPG. Usage: python 61_hefei_feature_comparability.py <results_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(sys.argv[1]); rng = np.random.default_rng(0); F = ["ct", "ctr", "k", "mtt"]
h = pd.read_csv(R / "hefei_li_features.csv"); rows = []
for f in F:
    d = h[[f, "age"]].dropna(); x, y = d[f].values, d.age.values
    bs = [np.corrcoef(x[i], y[i])[0, 1] for i in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
    rows.append(dict(feature=f, source="Hefei wrist PPG (investigators' pipeline)", n=len(d), r=np.corrcoef(x, y)[0, 1], lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
for fn, lab in [("aurora_feature_age_summary_auscultatory.csv", "Aurora-BP set 1 wrist PPG (our pipeline)"), ("aurora_feature_age_summary_oscillometric.csv", "Aurora-BP set 2 wrist PPG (our pipeline)")]:
    a = pd.read_csv(R / fn); a = a[a.signal == "optical"]
    for f in F: r = a[a.feature == f].iloc[0]; rows.append(dict(feature=f, source=lab, n=r.n, r=r.r, lo=r.lo, hi=r.hi))
pw = pd.read_csv(R / "pwdb_radial_feature_age.csv")
for f in F: rows.append(dict(feature=f, source="PWDB simulated radial PPG", n=4374, r=pw[(pw.signal == "PWDB radial PPG") & (pw.feature == f)].r.iloc[0], lo=np.nan, hi=np.nan))
T = pd.DataFrame(rows); T.round(3).to_csv(R / "hefei_feature_comparability.csv", index=False)
P = T.pivot(index="feature", columns="source", values="r").loc[F]; hef = P["Hefei wrist PPG (investigators' pipeline)"]
prof = {c: np.corrcoef(hef, P[c])[0, 1] for c in P.columns if not c.startswith("Hefei")}
print(P.round(2).to_string()); print("profile r with Hefei:", {k: round(v, 2) for k, v in prof.items()})
pd.Series(prof).round(3).to_csv(R / "hefei_feature_comparability_profiles.csv")
# leave-one-feature-out sensitivity of the profile correlations
lofo = [dict(source=c, left_out=f, profile_r=np.corrcoef(hef.drop(f), P[c].drop(f))[0, 1]) for c in prof for f in F]
L = pd.DataFrame(lofo); L.round(3).to_csv(R / "hefei_feature_comparability_lofo.csv", index=False)
print(L.pivot(index="left_out", columns="source", values="profile_r").round(2).to_string())
