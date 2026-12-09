"""Sex as a biological variable: (1) feature-age correlations by sex in the real finger-PPG cohorts with sex
recorded (MCD-rPPG, PPG-BP, VitalDB); (2) Hefei primary analysis (ridge, 10 x 10-fold CV, Nadeau-Bengio CI) within women
and men, and the sex-by-feature interaction. Usage: python 52_sex_stratified.py <repro_dir> <results_dir> <hefei_xlsx>"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
D, R = Path(sys.argv[1]), Path(sys.argv[2]); rng = np.random.default_rng(0)
C = {"MCD-rPPG": pd.read_csv(R / "mcd_features.csv").assign(id=lambda x: x.subject), "PPG-BP": pd.read_csv(D / "ppgbp_features.csv").assign(id=lambda x: x.subject),
     "VitalDB": pd.read_csv(D / "vitaldb" / "vitaldb_features.csv").assign(id=lambda x: x.caseid)}
F = ["ct", "ctr", "k", "max_upslope", "b/a", "c/a"]; rows = []
def boot(d, f):
    u, inv = np.unique(d.id.values, return_inverse=True); g = [np.where(inv == i)[0] for i in range(len(u))]; out = []
    for _ in range(1000):
        j = np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]); x = d.iloc[j][[f, "age"]].dropna(); out.append(np.corrcoef(x[f], x.age)[0, 1])
    return np.percentile(out, [2.5, 97.5])
for c, d in C.items():
    d = d[d[F[0]].notna()]
    ns_ = d.groupby("id").sex.nunique(); d = d[d.id.isin(ns_[ns_ == 1].index)]  # drop participants whose recordings disagree on sex (2 in MCD-rPPG)
    for sex, lab in [(0, "female"), (1, "male")]:
        s = d[d.sex == sex]
        for f in F:
            x = s[[f, "age"]].dropna(); lo, hi = boot(s, f); rows.append(dict(cohort=c, sex=lab, feature=f, n=s.id.nunique(), r=np.corrcoef(x[f], x.age)[0, 1], lo=lo, hi=hi))
T = pd.DataFrame(rows); T.round(3).to_csv(R / "sex_feature_age.csv", index=False)
print(T.pivot_table(index=["feature"], columns=["cohort", "sex"], values="r").round(2).to_string())
src = (Path(__file__).parent / "24_matched_unified.py").read_text(); ns = {}
exec("import numpy as np, pandas as pd\nfrom scipy import stats\nfrom sklearn.model_selection import KFold\nfrom sklearn.linear_model import RidgeCV\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.impute import SimpleImputer\nfrom xgboost import XGBRegressor\n" + src[src.index("def screen("):src.index("def only(")], ns)
hef = ns["screen"](pd.read_csv(R / "hefei_li_features.csv"), "real")
X = pd.read_excel(sys.argv[3]); X.columns = [str(c).replace("\n", " ") for c in X.columns]; X = X[X.iloc[:, 0].astype(str).str.startswith("HW")]
num = lambda i: pd.to_numeric(X[list(X.columns)[i]], errors="coerce").values; ok = np.isfinite(num(19)); hef["height"] = num(3)[ok]; hef["weight"] = num(4)[ok]
F5 = ["hr", "ct", "ctr", "k", "mtt"]; DEMO = ["age", "height", "weight", "bmi"]; out = []
for sex, lab in [(0, "female"), (1, "male")]:
    s = hef[hef.sex == sex].reset_index(drop=True)
    for bn, base in [("age", ["age"]), ("age + anthropometry", DEMO)]:
        r = ns["compare"](s, base, F5, "ridge"); r.update(sex=lab, baseline=bn); out.append(r); print(lab, bn, r["n"], r["R2_base"], r["dR2_fold"], r["ci_lo"], r["ci_hi"], flush=True)
h2 = hef.copy(); 
for f in F5: h2[f"{f}_x_sex"] = h2[f] * h2.sex
r = ns["compare"](h2.reset_index(drop=True), ["age", "sex"] + F5, [f"{f}_x_sex" for f in F5], "ridge"); r.update(sex="interaction", baseline="age + sex + 5 features"); out.append(r); print("interaction", r["dR2_fold"], r["ci_lo"], r["ci_hi"])
pd.DataFrame(out).to_csv(R / "sex_hefei.csv", index=False)
