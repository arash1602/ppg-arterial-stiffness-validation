"""Aurora-BP vascular-age gap (run only where the Aurora-BP data are held; outputs summary statistics only).
Age model from wrist-PPG (optical) or radial-tonometry (pressure) features (nine features + heart rate), ridge,
10 x 10-fold out-of-fold predictions; gap = predicted - chronological age; associations with SBP (reference cuff
reading of the session) and with hypertension (self-reported diagnosis), adjusted for age, sex and BMI;
participant bootstrap (1,000). Usage: python 57_aurora_age_gap.py <derived_dir>"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import statsmodels.api as sm
warnings.filterwarnings("ignore")
D = Path(sys.argv[1]); rng = np.random.default_rng(57); B = 1000
F = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c", "hr"]
def oof(X, y, reps=10):
    P = np.zeros((reps, len(y)))
    for r in range(reps):
        for tr, te in KFold(10, shuffle=True, random_state=r).split(X):
            P[r, te] = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))).fit(X[tr], y[tr]).predict(X[te])
    return P.mean(0)
def assoc(dd, outcome, logistic):
    dd = dd.dropna(subset=["gap", outcome, "age", "male", "bmi"]).copy(); dd["gz"] = dd.gap / dd.gap.std()
    X = sm.add_constant(dd[["gz", "age", "male", "bmi"]].astype(float)); y = dd[outcome].astype(float)
    fit = (lambda X_, y_: sm.Logit(y_, X_).fit(disp=0)) if logistic else (lambda X_, y_: sm.OLS(y_, X_).fit())
    est = fit(X, y).params["gz"]; bs = []
    for _ in range(B):
        i = rng.integers(0, len(dd), len(dd))
        try: bs.append(fit(X.iloc[i], y.iloc[i]).params["gz"])
        except Exception: pass
    lo, hi = np.percentile(bs, [2.5, 97.5]); f = np.exp if logistic else (lambda z: z)
    return dict(n=len(dd), n_events=int(y.sum()) if logistic else np.nan, est=float(f(est)), lo=float(f(lo)), hi=float(f(hi)), se_log=float(np.std(bs)))
rows = []
for setname, fn in [("set 1", "aurora_features.csv"), ("set 2", "aurora_features_oscillometric.csv")]:
    d = pd.read_csv(D / fn)
    for sig in ["optical", "pressure"]:
        cols = [f"{sig}_{f}" for f in F]
        ok = (d[f"{sig}_status"] == "ok") if f"{sig}_status" in d else d[cols[0]].notna()
        dd = d[ok].copy(); X = dd[cols].values.astype(float); y = dd.age.values.astype(float)
        pr = oof(X, y); dd["gap"] = pr - y
        perf = dict(set=setname, signal=sig, n=len(dd), r=float(np.corrcoef(y, pr)[0, 1]), mae=float(np.abs(pr - y).mean()))
        for outcome, lab, lg in [("sbp", "SBP (mmHg per SD gap)", False), ("htn", "hypertension (OR per SD gap)", True)]:
            rows.append(dict(**perf, outcome=lab, **assoc(dd, outcome, lg))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(D / "aurora_age_gap_summary.csv", index=False)
