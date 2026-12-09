"""Robustness checks.
(1) Noise test on the SAME 5 Li et al. features (radial PPG) used in the matched comparison.
(2) Hefei: morphology vs AGE ONLY, 10-fold x 5 repeats, ridge; complete-case sensitivity.
Usage: python robustness_checks.py <results_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

R = Path(sys.argv[1]); FE = ["hr", "ct", "ctr", "k", "mtt"]; rng = np.random.default_rng(1)
pipe = lambda m: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
ridge = lambda: RidgeCV(alphas=np.logspace(-3, 3, 25))
gb = lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=10, random_state=0)

def cv(X, y, mk, reps=5):
    out = []
    for s in range(reps):
        p = cross_val_predict(pipe(mk()), X, y, cv=KFold(10, shuffle=True, random_state=s))
        out.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float(np.mean(out))

rows = []
sim = pd.read_csv(R / "sim_li_features.csv").dropna(subset=["y"])
for noise in [0.0, 0.3, 0.6]:
    d = sim.copy()
    for c in ["ct", "ctr", "k", "mtt"]:  # HR is a model input in PWDB, not PPG-derived: left noise-free
        d[c] = d[c] + rng.normal(0, noise * d[c].std(), len(d))
    for name, mk in [("ridge", ridge), ("gboost", gb)]:
        rows.append(dict(analysis="sim noise on Li radial features", condition=f"{int(noise*100)}% SD noise", model=name,
                         features="Li morphology", R2=round(cv(d[FE].values, d.y.values, mk, 3), 3)))
        print(rows[-1], flush=True)
s2 = sim.dropna(subset=["ft_dt"])
for j in [0, 5, 10]:
    d = s2.copy(); d["ft_dt"] = d["ft_dt"] + rng.normal(0, np.sqrt(2) * j / 1000, len(d))
    for name, mk in [("ridge", ridge), ("gboost", gb)]:
        rows.append(dict(analysis="sim jitter on finger-toe timing", condition=f"{j} ms per-site jitter", model=name,
                         features="ft_dt", R2=round(cv(d[["ft_dt"]].values, d.y.values, mk, 3), 3)))
        print(rows[-1], flush=True)

h = pd.read_csv(R / "hefei_li_features.csv").dropna(subset=["y"])
for label, d in [("all (median-imputed)", h), ("complete cases", h.dropna(subset=FE))]:
    for feats, nm in [(["age"], "age"), (["age"] + FE, "age+morphology"), (["age", "sex", "bmi"], "age+sex+BMI"),
                      (["age", "sex", "bmi"] + FE, "age+sex+BMI+morphology")]:
        rows.append(dict(analysis="Hefei ridge 10-fold x5", condition=f"{label}, n={len(d)}", model="ridge",
                         features=nm, R2=round(cv(d[feats].values, d.y.values, ridge, 5), 3)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "robustness_checks.csv", index=False)
