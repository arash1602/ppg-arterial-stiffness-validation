"""PPG-BP external replication (218 adults, 21-86 y):
(1) published feature models (IEEE Access 2025 XGBoost cfPWV; ICRoM 2023 classifiers), trained on PWDB exactly as in
    33_repro_feature_models.py and applied unchanged: predicted cfPWV vs age, heart rate, blood pressure and hypertension
    (age-adjusted), with participant bootstrap CIs;
(2) feature-age profile: harmonised PWDB vs PPG-BP vs MCD-rPPG, identical feature code (100 Hz ensemble beat).
Usage: python 35_ppgbp_analysis.py <repro_dir> <results_dir>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
D, O = Path(sys.argv[1]), Path(sys.argv[2])
src = (Path(__file__).parent / "33_repro_feature_models.py").read_text().split('P = np.load(D / "pwdb_500.npz")')[0]
sys.argv = ["x", str(D), str(O)]; ns = {}; exec(compile(src, "33_defs", "exec"), ns)
table, access_features, icrom_features = ns["table"], ns["access_features"], ns["icrom_features"]
from xgboost import XGBRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC

P = np.load(D / "pwdb_500.npz"); B = np.load(D / "ppgbp_500.npz"); F = pd.read_csv(D / "ppgbp_features.csv")
assert (B["rec_subject"] == F.subject.values).all()
AGES = np.array([25, 35, 45, 55, 65, 75]); cls = np.searchsorted(AGES, P["age"])
n, k, _ = B["bp_x"].shape; out = F[["subject", "age", "sex", "sbp", "dbp", "hr", "bmi", "htn", "diabetes", "cvd"]].copy()
rows = []
for site in ["digital", "radial"]:
    Xf = table(P[f"{site}_x"], access_features); cols = list(Xf.columns)
    m = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, objective="reg:squarederror", n_jobs=8, verbosity=0).fit(Xf, P["pwv"])
    for v in ["bp", "lp"]:
        T_ = table(B[f"{v}_x"].astype(np.float32).reshape(n * k, -1), access_features)
        out[f"access_{site}_{v}"] = m.predict(T_[cols]).reshape(n, k).mean(1)
Xi = table(P["digital_x"], icrom_features); ci = list(Xi.columns)
svm = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SelectKBest(f_classif, k=10), SVC(kernel="rbf", C=55, probability=True, random_state=0)).fit(Xi, cls)
for v in ["bp", "lp"]:
    T_ = table(B[f"{v}_x"].astype(np.float32).reshape(n * k, -1), icrom_features)
    out[f"icrom_svm_{v}"] = svm.predict_proba(T_[ci]).reshape(n, k, 6).mean(1) @ AGES
out["htn_any"] = (out.htn != "Normal").astype(int); out["htn_stage"] = out.htn.map({"Normal": 0, "Prehypertension": 1, "Stage 1 hypertension": 2, "Stage 2 hypertension": 3})
out.to_csv(O / "ppgbp_predictions.csv", index=False)

rng = np.random.default_rng(0)
def boot_r(x, y, B_=2000):
    i = rng.integers(0, len(x), (B_, len(x))); r = [np.corrcoef(x[j], y[j])[0, 1] for j in i]; return np.percentile(r, [2.5, 97.5])
def partial(x, y, Z):
    Z = np.c_[np.ones(len(x)), Z]; rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]; return stats.pearsonr(rx, ry)
REF = {"<30": 6.2, "30-39": 6.5, "40-49": 7.2, "50-59": 8.3, "60-69": 10.3, ">=70": 10.9}   # Reference Values 2010, normal values (median)
for c in [c for c in out.columns if c.startswith(("access", "icrom"))]:
    x, a = out[c].values, out.age.values.astype(float)
    r, p = stats.pearsonr(x, a); lo, hi = boot_r(x, a)
    pr_hr = partial(x, a, out.hr.values); pr_sbp = partial(x, out.sbp.values.astype(float), np.c_[a, out.hr.values])
    fit = smf.ols(f"{c} ~ age + hr + htn_any", data=out).fit()
    d = dict(model=c, n=len(out), r_age=round(r, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3), p=float(p), spearman=round(stats.spearmanr(x, a)[0], 3),
             partial_age_given_hr=round(pr_hr[0], 3), partial_sbp_given_age_hr=round(pr_sbp[0], 3), p_sbp=float(pr_sbp[1]),
             htn_coef_adj=round(fit.params["htn_any"], 3), htn_ci_lo=round(fit.conf_int().loc["htn_any", 0], 3), htn_ci_hi=round(fit.conf_int().loc["htn_any", 1], 3),
             htn_p=float(fit.pvalues["htn_any"]), mean_pred=round(float(x.mean()), 2), sd_pred=round(float(x.std()), 2))
    rows.append(d); print(json.dumps(d))
pd.DataFrame(rows).to_csv(O / "ppgbp_published_models.csv", index=False)
bands = pd.cut(out.age, [0, 29, 39, 49, 59, 69, 120], labels=list(REF))
bt = out.groupby(bands, observed=True).agg(n=("age", "size"), access_digital_bp=("access_digital_bp", "mean"), access_digital_lp=("access_digital_lp", "mean"),
                                            sbp=("sbp", "mean")).round(2); bt["reference_cfPWV"] = [REF[b] for b in bt.index]
bt.to_csv(O / "ppgbp_age_bands.csv"); print(bt.to_string())

# (2) feature-age profile, three domains
h = pd.read_csv(O / "harmonised_feature_age.csv", index_col=0); mcd = pd.read_csv(O / "sens_feature_age_ci.csv", index_col=0)
prof = pd.DataFrame({c: dict(r_sim=h.loc[c, "r_age_sim_harmonised"], r_mcd=mcd.loc[c, "r_real"], r_ppgbp=F[[c, "age"]].corr().iloc[0, 1],
                             ppgbp_lo=boot_r(F[c].values, F.age.values.astype(float))[0] if F[c].notna().all() else np.nan,
                             ppgbp_hi=boot_r(F[c].values, F.age.values.astype(float))[1] if F[c].notna().all() else np.nan,
                             n_ppgbp=int(F[c].notna().sum())) for c in h.index}).T.astype(float).round(3)
for c in prof.index:
    if prof.loc[c, "n_ppgbp"] < len(F):
        g = F[[c, "age"]].dropna(); lo, hi = boot_r(g[c].values, g.age.values.astype(float)); prof.loc[c, ["ppgbp_lo", "ppgbp_hi"]] = round(lo, 3), round(hi, 3)
def rev(a, b): return (abs(a) >= 0.1) and (abs(b) >= 0.1) and np.sign(a) != np.sign(b)
prof["rev_sim_ppgbp"] = [rev(a, b) for a, b in zip(prof.r_sim, prof.r_ppgbp)]; prof["rev_sim_mcd"] = [rev(a, b) for a, b in zip(prof.r_sim, prof.r_mcd)]
prof.to_csv(O / "ppgbp_feature_age.csv"); print(prof.to_string())
def fisher(r, n): z = np.arctanh(r); s = 1 / np.sqrt(n - 3); return np.round(np.tanh([z - 1.96 * s, z + 1.96 * s]), 2)
for a, b in [("r_sim", "r_ppgbp"), ("r_sim", "r_mcd"), ("r_mcd", "r_ppgbp")]:
    r = np.corrcoef(prof[a], prof[b])[0, 1]; print(f"profile {a} vs {b}: r = {r:.2f}, 95% CI {fisher(r, len(prof))}")
