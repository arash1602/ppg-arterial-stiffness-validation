"""Bland-Altman statistics and proportional bias for the Hefei out-of-fold predictions (Figure 2c).
Proportional bias: OLS slope of (predicted - measured) on their mean, with a 2,000-sample participant bootstrap CI.
Usage: python 62_bland_altman_proportional_bias.py <results_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(sys.argv[1]); rng = np.random.default_rng(0)
oof = np.load(R / "hefei_oof.npy", allow_pickle=True).item(); y = pd.read_csv(R / "hefei_li_features.csv").y.values
rows = []
for key in ["ridge|demographics", "ridge|demographics + PPG", "xgboost|demographics", "xgboost|demographics + PPG"]:
    p = oof[key]; e = p - y; m = (p + y) / 2; b, s = e.mean(), 1.96 * e.std(ddof=1)
    sl = np.polyfit(m, e, 1)[0]; bs = [np.polyfit(m[i], e[i], 1)[0] for i in (rng.integers(0, len(y), len(y)) for _ in range(2000))]
    rows.append(dict(model=key, n=len(y), bias=b, loa_lo=b - s, loa_hi=b + s, within_1ms=np.mean(np.abs(e) <= 1), mae=np.abs(e).mean(),
                     slope=sl, slope_lo=np.percentile(bs, 2.5), slope_hi=np.percentile(bs, 97.5)))
T = pd.DataFrame(rows); T.round(3).to_csv(R / "hefei_bland_altman.csv", index=False); print(T.round(2).to_string())
