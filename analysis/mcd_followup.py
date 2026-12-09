"""Follow-ups: rigidity incremental value without HR; rest-vs-exercise on all pairs;
sim-to-real with per-domain standardisation (removes mean/scale shift).
Usage: python mcd_followup.py <results_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
R = Path(sys.argv[1]); rows = []
df = pd.read_csv(R / "mcd_features.csv"); df = df[df.ct.notna()]
sim = pd.read_csv(R / "sim_digital_100Hz_features.csv", index_col=0)
PPG = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c", "d/a", "t_d"]
pipe = lambda m: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
g = df.subject.values; y = df.rigidity.values
r2 = lambda y, p: 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
cvp = lambda X: cross_val_predict(pipe(RidgeCV(alphas=np.logspace(-3, 3, 25))), X, y, cv=GroupKFold(10), groups=g)
for name, cols in [("age+sex+bmi", ["age", "sex", "bmi"]), ("age+sex+bmi+HR", ["age", "sex", "bmi", "hr_ppg"]),
                   ("age+sex+bmi+HR+morphology", ["age", "sex", "bmi", "hr_ppg"] + PPG), ("morphology only (no HR)", PPG)]:
    rows.append(dict(analysis="rigidity ridge grouped 10-fold", features=name, R2=round(r2(y, cvp(df[cols].values)), 3)))
w = df.pivot_table(index="subject", columns="step", values=["rigidity", "hr_ppg", "sbp", "age"]).dropna()
d = w[("rigidity", "after")] - w[("rigidity", "before")]
rows.append(dict(analysis="rigidity rest->exercise (all pairs)", n=len(d), before=round(w[("rigidity", "before")].mean(), 2),
                 after=round(w[("rigidity", "after")].mean(), 2), change=round(d.mean(), 2), p=float(stats.ttest_rel(w[("rigidity", "after")], w[("rigidity", "before")]).pvalue),
                 r_change_with_dHR=round(np.corrcoef(d, w[("hr_ppg", "after")] - w[("hr_ppg", "before")])[0, 1], 3),
                 r_change_with_dSBP=round(np.corrcoef(d, w[("sbp", "after")] - w[("sbp", "before")])[0, 1], 3),
                 test_retest_r=round(np.corrcoef(w[("rigidity", "before")], w[("rigidity", "after")])[0, 1], 3)))
feats = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c", "hr_ppg"]
Zs = (sim[feats] - sim[feats].mean()) / sim[feats].std(); Zr = (df[feats] - df[feats].mean()) / df[feats].std()
Zs, Zr = Zs.fillna(0), Zr.fillna(0)
for mn, m in [("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25))), ("gboost", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0))]:
    p = m.fit(Zs.values, sim.age.values).predict(Zr.values)
    rows.append(dict(analysis="sim->real age, per-domain standardised", model=mn, r=round(np.corrcoef(p, df.age)[0, 1], 3),
                     spearman=round(stats.spearmanr(p, df.age)[0], 3)))
    sub = df.age >= 30
    rows.append(dict(analysis="sim->real age, per-domain standardised, age>=30 only", model=mn, n=int(sub.sum()),
                     r=round(float(np.corrcoef(p[sub.values], df.age[sub])[0, 1]), 3)))
for r in rows: print(r)
pd.DataFrame(rows).to_csv(R / "mcd_followup.csv", index=False)
