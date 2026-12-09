"""PPG vascular-age gap in real cohorts (reframing analysis: does the real PPG ageing signature carry information
beyond chronological age?).

PPG age model: predicts chronological age from PPG features only (no demographics), out-of-fold predictions from
10 x 10-fold cross-validation (participant-grouped), averaged over repeats. Learners: ridge (primary) and XGBoost.
Features: the nine harmonised finger-PPG features (crest time, crest-time ratio, K, MTT, maximum upslope, b/a, t(b),
c/a, t(c)) plus PPG heart rate; sensitivity: morphology only (heart rate excluded).
Vascular-age gap: OOF predicted age minus chronological age. Associations always adjust for chronological age (which
removes the regression-to-the-mean bias of the raw gap) and sex (and BMI where available):
  SBP ~ gap_SD + age + sex (+ BMI)            -> beta (mmHg per SD of gap), 95% CI from 2,000 participant bootstraps
  hypertension ~ gap_SD + age + sex (+ BMI)  -> odds ratio per SD (logistic), bootstrap CI
External variant: the age model is trained on the pooled OTHER finger cohorts and applied unchanged to the target
cohort (features z-scored within cohort, so only the age pattern, not device scaling, transfers).
Hefei: the age model uses the five wrist features (HR, CT, CTR, K, MTT); the gap is related to measured cfPWV
adjusted for age (and for age, sex, BMI), i.e. does a PPG age signal track measured stiffness beyond age.
Usage: python 56_vascular_age_gap.py <results_dir> <repro_dir>"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
import statsmodels.api as sm
warnings.filterwarnings("ignore")
R, D = Path(sys.argv[1]), Path(sys.argv[2]); rng = np.random.default_rng(56); B = 2000
F9 = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c"]
def learner(name):
    m = RidgeCV(alphas=np.logspace(-3, 3, 25)) if name == "ridge" else XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, n_jobs=4, verbosity=0)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)

def oof(X, y, g, name, reps=10, k=10):
    P = np.zeros((reps, len(y)))
    ug = np.unique(g)
    for r in range(reps):
        perm = np.random.default_rng(r).permutation(len(ug)); gmap = dict(zip(ug, perm)); gg = np.array([gmap[v] for v in g])
        for tr, te in GroupKFold(k).split(X, y, gg):
            P[r, te] = learner(name).fit(X[tr], y[tr]).predict(X[te])
    return P.mean(0)

# ---------------- cohorts (one row per participant; MCD-rPPG: resting recording)
m = pd.read_csv(R / "mcd_features.csv"); m = m[(m.step == "before") & m.ct.notna()].copy(); m["hr"] = m.hr_ppg; m["id"] = m.subject; m["htn"] = np.where(m.sbp.notna(), ((m.sbp >= 140) | (m.dbp >= 90)).astype(float), np.nan)
p = pd.read_csv(D / "ppgbp_features.csv"); p["id"] = p.subject; p["htn"] = p.htn.map({"Normal": 0, "Prehypertension": 0, "Stage 1 hypertension": 1, "Stage 2 hypertension": 1}).astype(float)
if p.hr.isna().all(): p["hr"] = p.hr_ppg
v = pd.read_csv(D / "vitaldb" / "vitaldb_features.csv"); v["id"] = v.caseid; v["hr"] = v.hr_ppg
C = {"MCD-rPPG": m, "PPG-BP": p, "VitalDB": v}
HTN_DEF = {"MCD-rPPG": "SBP >= 140 or DBP >= 90 mmHg at the visit", "PPG-BP": "stage 1-2 hypertension (dataset label)", "VitalDB": "pre-operative diagnosis of hypertension"}

def assoc(d, gap, outcome, covs, logistic=False):
    dd = d.assign(gap=gap)[["gap", outcome, "age"] + covs].dropna()
    if len(dd) < 30 or (logistic and dd[outcome].nunique() < 2): return dict(n=len(dd))
    sd = dd.gap.std(); dd["gz"] = dd.gap / sd
    X = sm.add_constant(dd[["gz", "age"] + covs].astype(float)); y = dd[outcome].astype(float)
    fit = (lambda X_, y_: sm.Logit(y_, X_).fit(disp=0)) if logistic else (lambda X_, y_: sm.OLS(y_, X_).fit())
    est = fit(X, y).params["gz"]; bs = []
    for _ in range(B):
        i = rng.integers(0, len(dd), len(dd))
        try: bs.append(fit(X.iloc[i], y.iloc[i]).params["gz"])
        except Exception: pass
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5]); f = np.exp if logistic else (lambda z: z)
    return dict(n=len(dd), n_events=int(y.sum()) if logistic else np.nan, gap_sd=sd, est=float(f(est)), lo=float(f(lo)), hi=float(f(hi)), p_le0=float(np.mean(bs <= 0)))

rows, perf = [], []
for fs_name, feats in [("morphology + HR", F9 + ["hr"]), ("morphology only", F9)]:
    for lname in ["ridge", "xgboost"]:
        for c, d in C.items():
            X = d[feats].values.astype(float); y = d.age.values.astype(float); g = d.id.values
            pr = oof(X, y, g, lname, reps=10 if lname == "ridge" else 3)
            gap = pr - y; slope = np.polyfit(y, pr, 1)[0]
            perf.append(dict(features=fs_name, learner=lname, cohort=c, variant="within-cohort CV", n=len(y), r=np.corrcoef(y, pr)[0, 1], mae=np.abs(gap).mean(), slope_pred_on_age=slope))
            covs = ["sex"] + (["bmi"] if d.bmi.notna().mean() > 0.9 else [])
            rows.append(dict(features=fs_name, learner=lname, cohort=c, variant="within-cohort CV", outcome="SBP (mmHg per SD gap)", **assoc(d, gap, "sbp", covs)))
            rows.append(dict(features=fs_name, learner=lname, cohort=c, variant="within-cohort CV", outcome="hypertension (OR per SD gap)", definition=HTN_DEF[c], **assoc(d, gap, "htn", covs, logistic=True)))
            print(fs_name, lname, c, round(perf[-1]["r"], 2), {k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-2].items() if k in ("n", "est", "lo", "hi")},
                  {k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items() if k in ("n", "est", "lo", "hi")}, flush=True)
        # external: train on pooled other cohorts (features z-scored within cohort, age kept in years)
        Z = {c: d.assign(**{f: (d[f] - d[f].mean()) / d[f].std() for f in feats}) for c, d in C.items()}
        for c, d in Z.items():
            tr = pd.concat([Z[o] for o in Z if o != c]); mdl = learner(lname).fit(tr[feats].values, tr.age.values)
            pr = mdl.predict(d[feats].values); y = d.age.values; gap = pr - y
            perf.append(dict(features=fs_name, learner=lname, cohort=c, variant="trained on other cohorts", n=len(y), r=np.corrcoef(y, pr)[0, 1], mae=np.abs(gap).mean(), slope_pred_on_age=np.polyfit(y, pr, 1)[0]))
            covs = ["sex"] + (["bmi"] if d.bmi.notna().mean() > 0.9 else [])
            rows.append(dict(features=fs_name, learner=lname, cohort=c, variant="trained on other cohorts", outcome="SBP (mmHg per SD gap)", **assoc(C[c], gap, "sbp", covs)))
            rows.append(dict(features=fs_name, learner=lname, cohort=c, variant="trained on other cohorts", outcome="hypertension (OR per SD gap)", definition=HTN_DEF[c], **assoc(C[c], gap, "htn", covs, logistic=True)))

# ---------------- Hefei: wrist-feature PPG age gap vs measured cfPWV
h = pd.read_csv(R / "hefei_li_features.csv"); h.loc[h.k < 0.30, "k"] = np.nan; h["id"] = np.arange(len(h))
for fs_name, feats in [("morphology + HR", ["hr", "ct", "ctr", "k", "mtt"]), ("morphology only", ["ct", "ctr", "k", "mtt"])]:
    for lname in ["ridge", "xgboost"]:
        pr = oof(h[feats].values, h.age.values.astype(float), h.id.values, lname, reps=10 if lname == "ridge" else 3); gap = pr - h.age.values
        perf.append(dict(features=fs_name, learner=lname, cohort="Hefei (wrist)", variant="within-cohort CV", n=len(h), r=np.corrcoef(h.age, pr)[0, 1], mae=np.abs(gap).mean(), slope_pred_on_age=np.polyfit(h.age, pr, 1)[0]))
        for covs, lab in [([], "cfPWV (m/s per SD gap), adj. age"), (["sex", "bmi"], "cfPWV (m/s per SD gap), adj. age, sex, BMI")]:
            rows.append(dict(features=fs_name, learner=lname, cohort="Hefei (wrist)", variant="within-cohort CV", outcome=lab, **assoc(h, gap, "y", covs)))
            print("Hefei", fs_name, lname, lab, {k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items() if k in ("n", "est", "lo", "hi")}, flush=True)
pd.DataFrame(perf).to_csv(R / "vascular_age_model_performance.csv", index=False)
pd.DataFrame(rows).to_csv(R / "vascular_age_gap_associations.csv", index=False)
print(pd.DataFrame(perf).round(2).to_string())
