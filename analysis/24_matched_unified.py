"""Primary pre-specified analysis: ONE pipeline for the in-silico (PWDB) and in-vivo (Hefei) arms.

Features   : the five wrist-PPG features available in both arms (HR, CT, CTR, K, MTT); two-site: finger-toe delay.
Baselines  : age only (both arms) and, in vivo, age + sex + height + weight + BMI.
Learners   : ridge (internal alpha CV) and XGBoost (fixed: 300 trees, depth 3, learning rate 0.05, subsample 0.8).
Validation : 10 x 10-fold cross-validation (repeats share folds across feature sets).
Inference  : increment dR2 per test fold = (SSE_base - SSE_full) / (n_test * var(y)), i.e. the fold's contribution to the
             pooled out-of-fold dR2 (avoids unstable per-fold R2 in small folds); mean over the 100 folds,
             95% CI and p from the Nadeau-Bengio corrected resampled t-test (variance x (1/k_total + n_te/n_tr)).
Screening  : implausible feature values set to missing before analysis (sensitivity: unscreened):
             PWDB crest time > 0.40 s or MTT > 0.40 s (peak/derivative detection failure); Hefei K < 0.30;
             finger-toe delay < 30 ms or > 250 ms (both arms).
Usage: python 24_matched_unified.py <results_dir> <hefei_xlsx>   (Hefei data: available from the original investigators)
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")
R = Path(sys.argv[1])
F5 = ["hr", "ct", "ctr", "k", "mtt"]

sim = pd.read_csv(R / "sim_li_features.csv"); hef = pd.read_csv(R / "hefei_li_features.csv")
x = pd.read_excel(R.parent.parent / "xu" / "data.xlsx") if (R.parent.parent / "xu" / "data.xlsx").exists() else None
# Hefei height/weight (not in hefei_li_features.csv): re-read from the spreadsheet in the same row order
X = pd.read_excel(sys.argv[2])
X.columns = [str(c).replace("\n", " ") for c in X.columns]; X = X[X.iloc[:, 0].astype(str).str.startswith("HW")]
C = list(X.columns); num = lambda i: pd.to_numeric(X[C[i]], errors="coerce").values
ok = np.isfinite(num(19)); hef["height"] = num(3)[ok]; hef["weight"] = num(4)[ok]
assert np.allclose(hef.y.values, num(19)[ok])

def screen(d, arm):
    d = d.copy()
    if arm == "sim":
        d.loc[d.ct > 0.40, ["ct", "ctr"]] = np.nan; d.loc[d.mtt > 0.40, "mtt"] = np.nan
    else:
        d.loc[d.k < 0.30, "k"] = np.nan
    d.loc[(d.ft_dt < 0.030) | (d.ft_dt > 0.250), "ft_dt"] = np.nan
    return d

def pipe(m): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
LEARN = {"ridge": lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)),
         "xgboost": lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                         colsample_bytree=0.8, random_state=0, n_jobs=8, verbosity=0)}

def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()

def compare(d, base, add, learner, reps=10, k=10):
    """Per-fold dR2 with Nadeau-Bengio correction; also pooled R2 per repeat."""
    d = d.reset_index(drop=True); y = d.y.values; n = len(d)
    deltas, Rb, Ra = [], [], []
    for rep in range(reps):
        pb = np.zeros(n); pa = np.zeros(n)
        for tr, te in KFold(k, shuffle=True, random_state=rep).split(d):
            mb = pipe(LEARN[learner]()).fit(d.loc[tr, base].values, y[tr]); ma = pipe(LEARN[learner]()).fit(d.loc[tr, base + add].values, y[tr])
            pb[te] = mb.predict(d.loc[te, base].values); pa[te] = ma.predict(d.loc[te, base + add].values)
            # fold contribution to the pooled increment: reduction in squared error scaled by total variance
            # (stable in small folds; its mean over folds equals the pooled out-of-fold dR2 of that repeat)
            deltas.append((((y[te] - pb[te]) ** 2).sum() - ((y[te] - pa[te]) ** 2).sum()) / (len(te) * y.var()))
        Rb.append(r2(y, pb)); Ra.append(r2(y, pa))
    dl = np.array(deltas); J = len(dl); m = dl.mean()
    var = dl.var(ddof=1) * (1 / J + (1 / k) / (1 - 1 / k))
    t = m / np.sqrt(var); p = 2 * stats.t.sf(abs(t), J - 1); h = stats.t.ppf(0.975, J - 1) * np.sqrt(var)
    pooled = np.mean(Ra) - np.mean(Rb)
    return dict(n=n, R2_base=round(np.mean(Rb), 3), R2_full=round(np.mean(Ra), 3), dR2_pooled=round(pooled, 3),
                dR2_fold=round(m, 3), ci_lo=round(m - h, 3), ci_hi=round(m + h, 3), p=float(p))

def only(d, cols, learner, reps=10, k=10):
    d = d.reset_index(drop=True); y = d.y.values; out = []
    for rep in range(reps):
        p = np.zeros(len(d))
        for tr, te in KFold(k, shuffle=True, random_state=rep).split(d):
            p[te] = pipe(LEARN[learner]()).fit(d.loc[tr, cols].values, y[tr]).predict(d.loc[te, cols].values)
        out.append(r2(y, p))
    return round(float(np.mean(out)), 3)

rows = []
DEMO = ["age", "sex", "height", "weight", "bmi"]
for screened in [True, False]:
    S = screen(sim, "sim") if screened else sim.copy(); H = screen(hef, "vivo") if screened else hef.copy()
    for learner in ["ridge", "xgboost"]:
        reps = 10 if screened else 3
        for arm, d, bases in [("in silico", S, [("age", ["age"])]), ("in vivo", H, [("age", ["age"]), ("demographics", DEMO)])]:
            for bname, base in bases:
                res = compare(d, base, F5, learner, reps); rows.append(dict(screened=screened, arm=arm, learner=learner, baseline=bname, added="wrist morphology (5)", **res))
                print(rows[-1], flush=True)
                dd = d[np.isfinite(d.ft_dt)]
                res = compare(dd, base, ["ft_dt"], learner, reps); rows.append(dict(screened=screened, arm=arm, learner=learner, baseline=bname, added="finger-toe delay", **res))
                print(rows[-1], flush=True)
            rows.append(dict(screened=screened, arm=arm, learner=learner, baseline="none", added="morphology only", R2_full=only(d, F5, learner, reps), n=len(d)))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "unified_matched.csv", index=False)
print(pd.DataFrame(rows).to_string())
