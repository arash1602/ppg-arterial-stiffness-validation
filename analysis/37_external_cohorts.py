"""External real cohorts (PPG-BP, VitalDB awake pre-induction): published feature models applied unchanged, and the
multi-cohort feature-age profile.

(1) IEEE Access 2025 XGBoost (cfPWV; trained on PWDB radial and digital exactly as published) and ICRoM 2023 SVM
    (21 Table-I features, min-max, RBF C=800; 6 age groups; digital) applied unchanged to 8 beats per participant (500 Hz format; bp and lp variants).
    Outcomes: r with age (participant bootstrap CI), partial r with age given HR, partial r with SBP given age and HR,
    and the age- and HR-adjusted difference in predicted cfPWV with diagnosed hypertension.
    Hypertension: PPG-BP stage 1 or 2 (prehypertension counted as not hypertensive; sensitivity: any category above
    normal); VitalDB pre-operative hypertension.
(2) Feature-age profile across PWDB (harmonised), MCD-rPPG, PPG-BP and VitalDB (identical feature code, 100 Hz
    ensemble beat), pairwise profile correlations with Fisher CIs, reversals (opposite sign, both |r| >= 0.1).
Usage: python 37_external_cohorts.py <repro_dir> <results_dir>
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

P = np.load(D / "pwdb_500.npz"); AGES = np.array([25, 35, 45, 55, 65, 75]); cls = np.searchsorted(AGES, P["age"])
MODELS = {}
for site in ["digital", "radial"]:
    Xf = table(P[f"{site}_x"], access_features)
    MODELS[f"access_{site}"] = ("reg", list(Xf.columns), access_features,
                                XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, objective="reg:squarederror", n_jobs=8, verbosity=0).fit(Xf, P["pwv"]))
Xi = table(P["digital_x"], icrom_features)
from sklearn.preprocessing import MinMaxScaler
MODELS["icrom_svm"] = ("cls", list(Xi.columns), icrom_features,
                       make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), SelectKBest(f_classif, k=21), SVC(kernel="rbf", C=800, probability=True, random_state=0)).fit(Xi, cls))
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
for nm, est in [("icrom_dt", DecisionTreeClassifier(max_depth=19, random_state=0)), ("icrom_knn", KNeighborsClassifier(n_neighbors=1))]:
    MODELS[nm] = ("cls", list(Xi.columns), icrom_features, make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), SelectKBest(f_classif, k=21), est).fit(Xi, cls))

def load(name):
    if name == "ppgbp":
        Z = np.load(D / "ppgbp_500.npz"); F = pd.read_csv(D / "ppgbp_features.csv")
        F["htn_dx"] = F.htn.isin(["Stage 1 hypertension", "Stage 2 hypertension"]).astype(int); F["htn_any"] = (F.htn != "Normal").astype(int)
        F["hr_use"] = F.hr; F["id"] = F.subject
    else:
        Z = np.load(D / "vitaldb" / "vitaldb_500.npz"); F = pd.read_csv(D / "vitaldb" / "vitaldb_features.csv")
        F["htn_dx"] = F.htn; F["htn_any"] = F.htn; F["hr_use"] = F.hr_ppg; F["id"] = F.caseid
    assert (Z["rec_subject"] == F["id"].values).all()
    return Z, F

rng = np.random.default_rng(0)
def boot_r(x, y, B=2000):
    i = rng.integers(0, len(x), (B, len(x))); return np.percentile([np.corrcoef(x[j], y[j])[0, 1] for j in i], [2.5, 97.5])
def partial(x, y, Z):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1); x, y, Z = x[ok], y[ok], Z[ok]
    Z = np.c_[np.ones(len(x)), Z]; rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    r, p = stats.pearsonr(rx, ry); return r, p, int(ok.sum())

rows, feats = [], {}
for coh in ["ppgbp", "vitaldb"]:
    Z, F = load(coh); n, k, _ = Z["bp_x"].shape; out = F[["id", "age", "sbp", "hr_use", "htn_dx", "htn_any"]].copy()
    for key, (task, cols, fn, m) in MODELS.items():
        for v in ["bp", "lp"]:
            T_ = table(Z[f"{v}_x"].astype(np.float32).reshape(n * k, -1), fn)[cols]
            out[f"{key}_{v}"] = m.predict(T_).reshape(n, k).mean(1) if task == "reg" else m.predict_proba(T_).reshape(n, k, 6).mean(1) @ AGES
    out.to_csv(O / f"external_{coh}_predictions.csv", index=False)
    for c in [c for c in out.columns if c.startswith(("access", "icrom"))]:
        x, a = out[c].values, out.age.values.astype(float)
        r, p = stats.pearsonr(x, a); lo, hi = boot_r(x, a)
        ph = partial(x, a, out[["hr_use"]].values.astype(float)); ps = partial(x, out.sbp.values.astype(float), out[["age", "hr_use"]].values.astype(float))
        d = dict(cohort=coh, model=c, n=len(out), r_age=round(r, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3), p_age=float(p),
                 partial_age_given_hr=round(ph[0], 3), partial_sbp_given_age_hr=round(ps[0], 3), p_sbp=float(ps[1]), n_sbp=ps[2])
        for h in ["htn_dx", "htn_any"]:
            g = out.dropna(subset=["hr_use"]); fit = smf.ols(f"{c} ~ age + hr_use + {h}", data=g).fit(); ci = fit.conf_int().loc[h]
            d.update({f"{h}_diff": round(fit.params[h], 3), f"{h}_lo": round(ci[0], 3), f"{h}_hi": round(ci[1], 3), f"{h}_p": float(fit.pvalues[h]), f"{h}_n": int(g[h].sum())})
        rows.append(d); print(json.dumps(d), flush=True)
    feats[coh] = F
pd.DataFrame(rows).to_csv(O / "external_published_models.csv", index=False)

# (2) multi-cohort feature-age profile
h = pd.read_csv(O / "harmonised_feature_age.csv", index_col=0); mcd = pd.read_csv(O / "sens_feature_age_ci.csv", index_col=0)
prof = pd.DataFrame(index=h.index); prof["PWDB"] = h.r_age_sim_harmonised; prof["MCD-rPPG"] = mcd.r_real
for coh, lab in [("ppgbp", "PPG-BP"), ("vitaldb", "VitalDB")]:
    F = feats[coh]; prof[lab] = [F[[c, "age"]].dropna().corr().iloc[0, 1] for c in h.index]
    ci = [boot_r(F[[c, "age"]].dropna()[c].values, F[[c, "age"]].dropna().age.values.astype(float)) for c in h.index]
    prof[f"{lab} lo"] = [x[0] for x in ci]; prof[f"{lab} hi"] = [x[1] for x in ci]
prof["MCD-rPPG lo"] = mcd.lo; prof["MCD-rPPG hi"] = mcd.hi
prof.round(3).to_csv(O / "feature_age_four_cohorts.csv"); print(prof.round(2).to_string())
def fisher(r, n): z = np.arctanh(r); s = 1 / np.sqrt(n - 3); return np.tanh([z - 1.96 * s, z + 1.96 * s])
pairs = []
C = ["PWDB", "MCD-rPPG", "PPG-BP", "VitalDB"]
for i in range(4):
    for j in range(i + 1, 4):
        r = np.corrcoef(prof[C[i]], prof[C[j]])[0, 1]; lo, hi = fisher(r, len(prof))
        rev = int(sum((abs(a) >= 0.1) and (abs(b) >= 0.1) and np.sign(a) != np.sign(b) for a, b in zip(prof[C[i]], prof[C[j]])))
        pairs.append(dict(a=C[i], b=C[j], r=round(r, 3), lo=round(lo, 2), hi=round(hi, 2), reversals=rev))
pd.DataFrame(pairs).to_csv(O / "feature_age_profile_pairs.csv", index=False); print(pd.DataFrame(pairs).to_string())
