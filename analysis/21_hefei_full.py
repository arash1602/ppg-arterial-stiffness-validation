"""Hefei cohort (wrist PPG + Complior cfPWV): full evaluation.

P1  Reproduction of the Li et al. (2022) protocol: XGBoost on wrist-PPG features + age, sex,
    height, weight, BMI; random 100-subject training set, remaining subjects as test (200 repeats).
    Same protocol for demographics only and PPG only.
P2  Repeated (10 x 10-fold) cross-validation with nested hyper-parameter selection (inner 5-fold),
    XGBoost and ridge; regression, Bland-Altman, CCC, 3-class (<=6.5 / 6.5-10 / >=10 m/s) accuracy and
    quadratic-weighted kappa, AUC for cfPWV >= 10 m/s; subject-bootstrap CIs for the PPG increment.
P3  Subgroups (age, sex, disease history).
P4  Two-site timing subset (finger-toe delay, n=106) and finger-toe PWV subset (n=40).
Usage: python 21_hefei_full.py <hefei_xlsx> <results_dir>
"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")

X_PATH, R = Path(sys.argv[1]), Path(sys.argv[2]); R.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)

# ------------------------------------------------------------------ data
h = pd.read_excel(X_PATH); h.columns = [str(c).replace("\n", " ") for c in h.columns]
h = h[h.iloc[:, 0].astype(str).str.startswith("HW")]; C = list(h.columns)
num = lambda i: pd.to_numeric(h[C[i]], errors="coerce").values
dis = h[C[7]].astype(str).str.strip()
d = pd.DataFrame(dict(age=num(1), sex=num(2), height=num(3), weight=num(4), bmi=num(5),
                      disease=(~dis.isin(["0", "0.0", "nan", "--", "", "0.5"])).astype(int).values,
                      y=num(19), hr=num(36), ct=num(41), ctr=num(42), k=num(52), mtt=num(39),
                      ft_dt=num(30) / 1000, ft_pwv=num(31)))
d = d[np.isfinite(d.y)].reset_index(drop=True)
d["nmtt"] = d.mtt / (d.height / 100); d["nct"] = d.ct / (d.height / 100)
DEMO = ["age", "sex", "height", "weight", "bmi"]
PPG = ["hr", "k", "mtt", "nmtt", "ct", "nct", "ctr"]
y = d.y.values; n = len(d)
flow = dict(rows_in_file=220, with_cfpwv=int(n), with_all_ppg=int(d[PPG].notna().all(1).sum()),
            with_finger_toe_dt=int(np.isfinite(d.ft_dt).sum()), with_finger_toe_pwv=int(np.isfinite(d.ft_pwv).sum()),
            disease=int(d.disease.sum()), male=int(d.sex.sum()), age_mean=round(float(d.age.mean()), 1),
            age_sd=round(float(d.age.std()), 1), cfpwv_mean=round(float(y.mean()), 2), cfpwv_sd=round(float(y.std()), 2),
            elevated_ge10=int((y >= 10).sum()), soft_le65=int((y <= 6.5).sum()))
print("flow", flow)

def xgb(): return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                               colsample_bytree=0.8, random_state=0, n_jobs=4, verbosity=0)
def pipe(m): return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
def cls3(v): return np.digitize(v, [6.5 + 1e-9, 10.0])        # 0 soft, 1 normal, 2 elevated (>=10)
def reg(yt, p):
    e = p - yt; s2 = ((yt - yt.mean()) ** 2).sum()
    ccc = 2 * np.cov(yt, p)[0, 1] / (yt.var(ddof=1) + p.var(ddof=1) + (yt.mean() - p.mean()) ** 2)
    return dict(r=float(np.corrcoef(yt, p)[0, 1]), R2=float(1 - (e ** 2).sum() / s2), MAE=float(np.abs(e).mean()),
                RMSE=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()), loa=float(1.96 * e.std(ddof=1)), CCC=float(ccc),
                acc3=float((cls3(p) == cls3(yt)).mean()), kappa3=float(cohen_kappa_score(cls3(yt), cls3(p), weights="quadratic")),
                auc10=float(roc_auc_score(yt >= 10, p)))

# ------------------------------------------------------------------ P1 Li et al. protocol
p1 = []
for rep in range(200):
    idx = rng.permutation(n); tr, te = idx[:100], idx[100:]
    for name, cols in [("demographics", DEMO), ("PPG only", PPG), ("demographics + PPG (Li et al.)", DEMO + PPG)]:
        m = pipe(xgb()).fit(d.loc[tr, cols].values, y[tr]); p = m.predict(d.loc[te, cols].values)
        p1.append(dict(rep=rep, features=name, **reg(y[te], p)))
P1 = pd.DataFrame(p1).groupby("features").agg(["mean", lambda s: s.quantile(.025), lambda s: s.quantile(.975)])
P1.columns = [f"{a}_{['mean', 'lo', 'hi'][i % 3]}" for i, (a, b) in enumerate(P1.columns)]
P1.round(3).to_csv(R / "hefei_P1_li_protocol.csv"); print(P1.filter(like="_mean").round(3).to_string())

# ------------------------------------------------------------------ P2 repeated nested CV
grid = {"xgbregressor__max_depth": [2, 3], "xgbregressor__n_estimators": [100, 300], "xgbregressor__learning_rate": [0.03, 0.1]}
SETS = [("demographics", DEMO), ("PPG only", PPG), ("demographics + PPG", DEMO + PPG)]
oof = {(mn, sn): np.zeros((10, n)) for mn in ["xgboost", "ridge"] for sn, _ in SETS}
for rep in range(10):
    for tr, te in KFold(10, shuffle=True, random_state=rep).split(d):
        for sn, cols in SETS:
            Xtr, Xte = d.loc[tr, cols].values, d.loc[te, cols].values
            g = GridSearchCV(pipe(xgb()), grid, cv=KFold(5, shuffle=True, random_state=rep), scoring="neg_mean_absolute_error").fit(Xtr, y[tr])
            oof[("xgboost", sn)][rep, te] = g.predict(Xte)
            oof[("ridge", sn)][rep, te] = pipe(RidgeCV(alphas=np.logspace(-3, 3, 25))).fit(Xtr, y[tr]).predict(Xte)
    print("P2 rep", rep, flush=True)
rows = []
for (mn, sn), P in oof.items():
    pm = P.mean(0)
    reps = pd.DataFrame([reg(y, P[r]) for r in range(10)])
    rows.append(dict(model=mn, features=sn, **{k: round(v, 3) for k, v in reg(y, pm).items()},
                     R2_rep_sd=round(reps.R2.std(), 3), MAE_rep_sd=round(reps.MAE.std(), 3)))
P2 = pd.DataFrame(rows); P2.to_csv(R / "hefei_P2_nested_cv.csv", index=False); print(P2.to_string())
np.save(R / "hefei_oof.npy", {f"{k[0]}|{k[1]}": v.mean(0) for k, v in oof.items()}, allow_pickle=True)

# subject bootstrap of the PPG increment (on repeat-averaged OOF predictions)
def boot_delta(pa, pb, B=2000):
    out = {"dR2": [], "dMAE": [], "dAUC": []}
    for _ in range(B):
        i = rng.integers(0, n, n); yi = y[i]
        if yi.min() >= 10 or yi.max() < 10: continue
        a, b = reg(yi, pa[i]), reg(yi, pb[i])
        out["dR2"].append(b["R2"] - a["R2"]); out["dMAE"].append(b["MAE"] - a["MAE"]); out["dAUC"].append(b["auc10"] - a["auc10"])
    return {k: (round(float(np.mean(v)), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)) for k, v in out.items()}
inc = {mn: boot_delta(oof[(mn, "demographics")].mean(0), oof[(mn, "demographics + PPG")].mean(0)) for mn in ["xgboost", "ridge"]}
print("increment", inc)

# ------------------------------------------------------------------ P3 subgroups (ridge, repeat-averaged OOF)
sub = []
for label, mask in [("age < 50", d.age < 50), ("age >= 50", d.age >= 50), ("female", d.sex == 0), ("male", d.sex == 1),
                    ("no disease history", d.disease == 0), ("disease history", d.disease == 1)]:
    m = mask.values
    for sn in ["demographics", "demographics + PPG"]:
        p = oof[("ridge", sn)].mean(0)[m]; yy = y[m]
        sub.append(dict(subgroup=label, n=int(m.sum()), features=sn, MAE=round(float(np.abs(p - yy).mean()), 3),
                        r=round(float(np.corrcoef(p, yy)[0, 1]), 3), bias=round(float((p - yy).mean()), 3)))
pd.DataFrame(sub).to_csv(R / "hefei_P3_subgroups.csv", index=False); print(pd.DataFrame(sub).to_string())

# ------------------------------------------------------------------ P4 two-site timing
p4 = {}
for label, col in [("finger-toe delay", "ft_dt"), ("finger-toe PWV", "ft_pwv")]:
    s = d[np.isfinite(d[col])].reset_index(drop=True); ys = s.y.values; ns = len(s)
    pa = np.zeros((10, ns)); pb = np.zeros((10, ns)); pc = np.zeros((10, ns))
    for rep in range(10):
        for tr, te in KFold(10, shuffle=True, random_state=rep).split(s):
            mk = lambda cols: pipe(RidgeCV(alphas=np.logspace(-3, 3, 25))).fit(s.loc[tr, cols].values, ys[tr]).predict(s.loc[te, cols].values)
            pa[rep, te] = mk(DEMO); pb[rep, te] = mk(DEMO + [col]); pc[rep, te] = mk(DEMO + PPG)
    pa, pb, pc = pa.mean(0), pb.mean(0), pc.mean(0)
    ds = []
    for _ in range(2000):
        i = rng.integers(0, ns, ns); yi = ys[i]; sst = ((yi - yi.mean()) ** 2).sum()
        ds.append(((yi - pa[i]) ** 2).sum() / sst - ((yi - pb[i]) ** 2).sum() / sst)
    A = np.c_[np.ones(ns), s.age]; rx = s[col] - A @ np.linalg.lstsq(A, s[col], rcond=None)[0]; ry = ys - A @ np.linalg.lstsq(A, ys, rcond=None)[0]
    pr, pp = stats.pearsonr(rx, ry)
    p4[label] = dict(n=ns, r_raw=round(float(np.corrcoef(s[col], ys)[0, 1]), 3), partial_r_age=round(float(pr), 3), p_partial=float(pp),
                     R2_demo=round(reg(ys, pa)["R2"], 3), R2_demo_plus=round(reg(ys, pb)["R2"], 3), R2_demo_plus_wristPPG=round(reg(ys, pc)["R2"], 3),
                     MAE_demo=round(reg(ys, pa)["MAE"], 3), MAE_demo_plus=round(reg(ys, pb)["MAE"], 3),
                     dR2=round(float(np.mean(ds)), 3), dR2_ci=[round(float(np.percentile(ds, 2.5)), 3), round(float(np.percentile(ds, 97.5)), 3)])
    if label == "finger-toe delay":
        np.save(R / "hefei_twosite_oof.npy", dict(y=ys, demo=pa, demo_ft=pb, age=s.age.values, ft=s[col].values), allow_pickle=True)
print("P4", p4)
json.dump(dict(flow=flow, increment=inc, two_site=p4), open(R / "hefei_summary.json", "w"), indent=2)
