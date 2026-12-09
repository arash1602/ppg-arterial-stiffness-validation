"""Age-adjusted partial correlations with cfPWV, after the screening rules of 24_matched_unified.py.
Usage: python 27_partials_screened.py <results_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(sys.argv[1])
sim = pd.read_csv(R / "sim_li_features.csv"); hef = pd.read_csv(R / "hefei_li_features.csv")
sim.loc[sim.ct > 0.40, ["ct", "ctr"]] = np.nan; sim.loc[sim.mtt > 0.40, "mtt"] = np.nan; hef.loc[hef.k < 0.30, "k"] = np.nan
for d in (sim, hef): d.loc[(d.ft_dt < 0.03) | (d.ft_dt > 0.25), "ft_dt"] = np.nan
rows = []
for arm, d in [("in silico", sim), ("in vivo", hef)]:
    for f in ["ft_dt", "k", "ct", "ctr", "mtt", "hr"]:
        x = d[[f, "y", "age"]].dropna(); A = np.c_[np.ones(len(x)), x.age]
        rx = x[f] - A @ np.linalg.lstsq(A, x[f], rcond=None)[0]; ry = x.y - A @ np.linalg.lstsq(A, x.y, rcond=None)[0]
        pr, pp = stats.pearsonr(rx, ry); r, p = stats.pearsonr(x[f], x.y)
        rows.append(dict(arm=arm, feature=f, n=len(x), r=round(r, 3), p_r=p, partial_r=round(pr, 3), p_partial=pp))
out = pd.DataFrame(rows); out.to_csv(R / "partials_screened.csv", index=False); print(out.round(4).to_string())
