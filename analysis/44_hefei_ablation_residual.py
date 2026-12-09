"""Additional analyses of the Hefei cohort (and the PWDB arm for the ablation).
(1) Heart rate vs waveform morphology: increments over the same baselines, identical folds (10 x 10-fold CV, per-fold
    SSE-based dR2, Nadeau-Bengio CI), ridge and XGBoost:
      A age | B age + HR | C age + 4 morphology (CT, CTR, K, MTT) | D age + HR + 4 | E demographics + 4 | F demographics + HR + 4
(2) Residual learning: clinical model (demographics; in the BP subset demographics + SBP + DBP) fitted in the training
    fold; a second model learns the training-fold residual (observed minus out-of-fold clinical estimate, obtained by
    inner 5-fold CV inside the training fold) from the wrist features; prediction = clinical + residual. Held-out cfPWV
    is never used for fitting. Outcomes: R2, MAE, RMSE, 95% limits of agreement, share within +/-1.0 m/s, per repeat;
    paired differences with Nadeau-Bengio CI.
Usage: python 44_hefei_ablation_residual.py <results_dir> <hefei_xlsx>
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import KFold
warnings.filterwarnings("ignore")
R = Path(sys.argv[1])
src = (Path(__file__).parent / "24_matched_unified.py").read_text()
ns = {}; exec("import numpy as np, pandas as pd\nfrom scipy import stats\nfrom sklearn.model_selection import KFold\nfrom sklearn.linear_model import RidgeCV\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.impute import SimpleImputer\nfrom xgboost import XGBRegressor\n" + src[src.index("def screen("):src.index("def only(")], ns)
screen, compare, pipe, LEARN = ns["screen"], ns["compare"], ns["pipe"], ns["LEARN"]
hef = pd.read_csv(R / "hefei_li_features.csv"); sim = pd.read_csv(R / "sim_li_features.csv")
X = pd.read_excel(sys.argv[2]); X.columns = [str(c).replace("\n", " ") for c in X.columns]; X = X[X.iloc[:, 0].astype(str).str.startswith("HW")]
C = list(X.columns); num = lambda i: pd.to_numeric(X[C[i]], errors="coerce").values
ok = np.isfinite(num(19)); assert np.allclose(hef.y.values, num(19)[ok]); hef["sbp"] = num(20)[ok]; hef["dbp"] = num(21)[ok]
d = screen(hef, "real").reset_index(drop=True); ds = screen(sim, "sim").reset_index(drop=True)
M4 = ["ct", "ctr", "k", "mtt"]; DEMO = ["age", "sex", "height", "weight", "bmi"]
rows = []
for arm, dd, specs in [("in vivo", d, [("A age", ["age"], "B + HR", ["hr"]), ("A age", ["age"], "C + 4 morphology", M4), ("A age", ["age"], "D + HR + 4 morphology", ["hr"] + M4),
                                       ("B age + HR", ["age", "hr"], "+ 4 morphology", M4), ("demographics", DEMO, "E + 4 morphology", M4), ("demographics", DEMO, "+ HR", ["hr"]),
                                       ("demographics + HR", DEMO + ["hr"], "+ 4 morphology", M4)]),
                      ("in silico", ds, [("A age", ["age"], "B + HR", ["hr"]), ("A age", ["age"], "C + 4 morphology", M4), ("A age", ["age"], "D + HR + 4 morphology", ["hr"] + M4),
                                         ("B age + HR", ["age", "hr"], "+ 4 morphology", M4)])]:
    for bn, base, an, add in specs:
        for lr in ["ridge", "xgboost"]:
            r = compare(dd, base, add, lr, reps=10 if arm == "in vivo" else 3); r.update(arm=arm, baseline=bn, added=an, learner=lr); rows.append(r)
            print(arm, bn, "|", an, lr, r["R2_base"], r["R2_full"], r["dR2_fold"], (r["ci_lo"], r["ci_hi"]), flush=True)
pd.DataFrame(rows).to_csv(R / "hefei_hr_morphology_ablation.csv", index=False)

def residual_cv(dd, base, add, learner, reps=10, k=10):
    dd = dd.reset_index(drop=True); y = dd.y.values; n = len(dd); out = []; dsse = []
    for rep in range(reps):
        pb = np.zeros(n); pf = np.zeros(n)
        for tr, te in KFold(k, shuffle=True, random_state=rep).split(dd):
            mb = pipe(LEARN["ridge"]()).fit(dd.loc[tr, base].values, y[tr])          # clinical model (linear)
            oof = np.zeros(len(tr))                                                     # out-of-fold clinical estimate inside training fold
            for itr, ite in KFold(5, shuffle=True, random_state=100 + rep).split(tr):
                oof[ite] = pipe(LEARN["ridge"]()).fit(dd.loc[tr[itr], base].values, y[tr[itr]]).predict(dd.loc[tr[ite], base].values)
            mr = pipe(LEARN[learner]()).fit(dd.loc[tr, add].values, y[tr] - oof)       # residual model on wrist features
            pb[te] = mb.predict(dd.loc[te, base].values); pf[te] = pb[te] + mr.predict(dd.loc[te, add].values)
            dsse.append((((y[te] - pb[te]) ** 2).sum() - ((y[te] - pf[te]) ** 2).sum()) / (len(te) * y.var()))
        for nm, p in [("clinical", pb), ("clinical + PPG residual", pf)]:
            e = p - y; out.append(dict(rep=rep, model=nm, R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                                       LoA=1.96 * e.std(ddof=1), within1=np.mean(np.abs(e) <= 1.0)))
    o = pd.DataFrame(out).groupby("model").mean(numeric_only=True).drop(columns="rep")
    dl = np.array(dsse); J = len(dl); var = dl.var(ddof=1) * (1 / J + (1 / k) / (1 - 1 / k)); h = stats.t.ppf(0.975, J - 1) * np.sqrt(var)
    return o, (dl.mean(), dl.mean() - h, dl.mean() + h, 2 * stats.t.sf(abs(dl.mean() / np.sqrt(var)), J - 1))
res = []
for nm, dd, base in [("all participants ($n$ = %d)" % len(d), d, DEMO), ("BP subset ($n$ = %d)" % d.sbp.notna().sum(), d[d.sbp.notna() & d.dbp.notna()], DEMO + ["sbp", "dbp"])]:
    for lr in ["ridge", "xgboost"]:
        o, (m, lo, hi, p) = residual_cv(dd, base, ["hr"] + M4, lr)
        for mdl, r in o.iterrows(): res.append(dict(sample=nm, residual_learner=lr, model=mdl, **r.round(3).to_dict(), dR2=round(m, 3), lo=round(lo, 3), hi=round(hi, 3), p=round(p, 3)))
        print(nm, lr); print(o.round(3).to_string()); print("  dR2", round(m, 3), round(lo, 3), round(hi, 3), "p", round(p, 3), flush=True)
pd.DataFrame(res).to_csv(R / "hefei_residual_learning.csv", index=False)
