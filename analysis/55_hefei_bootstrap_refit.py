"""Sensitivity analysis for the primary Hefei result: participant bootstrap with model REFITTING.
For each of 1,000 bootstrap resamples of participants, ridge (and XGBoost) models with and without the five wrist
features are fitted on the resample and evaluated on the out-of-bag participants; dR2 = R2(full) - R2(base) on the
out-of-bag set. Reports the mean and the 2.5/97.5 percentiles, plus the optimism-corrected (.632) estimate.
Usage: python 55_hefei_bootstrap_refit.py <results_dir> <hefei_xlsx>"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")
R = Path(sys.argv[1]); rng = np.random.default_rng(55); B = 1000
F5 = ["hr", "ct", "ctr", "k", "mtt"]
hef = pd.read_csv(R / "hefei_li_features.csv")
X = pd.read_excel(sys.argv[2]); X.columns = [str(c).replace("\n", " ") for c in X.columns]; X = X[X.iloc[:, 0].astype(str).str.startswith("HW")]
C = list(X.columns); num = lambda i: pd.to_numeric(X[C[i]], errors="coerce").values
ok = np.isfinite(num(19)); hef["height"] = num(3)[ok]; hef["weight"] = num(4)[ok]; assert np.allclose(hef.y.values, num(19)[ok])
hef.loc[hef.k < 0.30, "k"] = np.nan
if "bmi" not in hef: hef["bmi"] = hef.weight / (hef.height / 100) ** 2
def pipe(m): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
LEARN = {"ridge": lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)),
         "xgboost": lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, n_jobs=4, verbosity=0)}
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
BASES = {"age": ["age"], "demographics": ["age", "sex", "height", "weight", "bmi"]}
rows = []
y = hef.y.values; n = len(y)
for lname, L in LEARN.items():
    for bname, base in BASES.items():
        full = base + F5; d_oob, d_app = [], []
        Xb, Xf = hef[base].values, hef[full].values
        mb = pipe(L()).fit(Xb, y); mf = pipe(L()).fit(Xf, y); app = r2(y, mf.predict(Xf)) - r2(y, mb.predict(Xb))
        for b in range(B if lname == "ridge" else 300):
            i = rng.integers(0, n, n); o = np.setdiff1d(np.arange(n), i)
            if len(o) < 20: continue
            mb = pipe(L()).fit(Xb[i], y[i]); mf = pipe(L()).fit(Xf[i], y[i])
            d_oob.append(r2(y[o], mf.predict(Xf[o])) - r2(y[o], mb.predict(Xb[o])))
        d = np.array(d_oob)
        rows.append(dict(learner=lname, baseline=bname, n=n, B=len(d), dR2_oob_mean=d.mean(), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                         p_gt0=float(np.mean(d > 0)), dR2_apparent=app, dR2_632=0.368 * app + 0.632 * d.mean()))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "hefei_bootstrap_refit.csv", index=False)
