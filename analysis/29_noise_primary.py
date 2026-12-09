"""Measurement-noise experiment with the PRIMARY learners (ridge, XGBoost) on the SCREENED in-silico features.
Gaussian noise (30/60% of each feature's SD) on CT, CTR, K, MTT (HR, a PWDB model input, left noise-free);
onset jitter (5/10 ms per site, i.e. sqrt(2)*j on the delay) on the finger-toe delay. 3 x 10-fold CV.
Usage: python 29_noise_primary.py <results_dir>"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")
R = Path(sys.argv[1]); rng = np.random.default_rng(1); F5 = ["hr", "ct", "ctr", "k", "mtt"]
sim = pd.read_csv(R / "sim_li_features.csv")
sim.loc[sim.ct > 0.40, ["ct", "ctr"]] = np.nan; sim.loc[sim.mtt > 0.40, "mtt"] = np.nan
sim.loc[(sim.ft_dt < 0.030) | (sim.ft_dt > 0.250), "ft_dt"] = np.nan
LEARN = {"ridge": lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)),
         "xgboost": lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                         random_state=0, n_jobs=8, verbosity=0)}
def cvr2(d, cols, L, reps=3):
    d = d.reset_index(drop=True); y = d.y.values; out = []
    for r in range(reps):
        p = np.zeros(len(d))
        for tr, te in KFold(10, shuffle=True, random_state=r).split(d):
            p[te] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LEARN[L]()).fit(d.loc[tr, cols].values, y[tr]).predict(d.loc[te, cols].values)
        out.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return round(float(np.mean(out)), 3)
rows = []
for noise in [0.0, 0.3, 0.6]:
    d = sim.copy()
    for c in ["ct", "ctr", "k", "mtt"]: d[c] = d[c] + rng.normal(0, noise * d[c].std(), len(d))
    for L in LEARN:
        a = cvr2(d, ["age"], L); f = cvr2(d, ["age"] + F5, L); o = cvr2(d, F5, L)
        rows.append(dict(kind="morphology noise", level=f"{int(noise*100)}% SD", learner=L, R2_only=o, R2_age=a, R2_age_plus=f, dR2=round(f - a, 3))); print(rows[-1], flush=True)
s2 = sim.dropna(subset=["ft_dt"])
for j in [0, 5, 10]:
    d = s2.copy(); d["ft_dt"] = d["ft_dt"] + rng.normal(0, np.sqrt(2) * j / 1000, len(d))
    for L in LEARN:
        a = cvr2(d, ["age"], L); f = cvr2(d, ["age", "ft_dt"], L); o = cvr2(d, ["ft_dt"], L)
        rows.append(dict(kind="timing jitter", level=f"{j} ms", learner=L, R2_only=o, R2_age=a, R2_age_plus=f, dR2=round(f - a, 3))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "noise_primary.csv", index=False)
