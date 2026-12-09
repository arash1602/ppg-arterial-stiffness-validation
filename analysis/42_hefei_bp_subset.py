"""Exploratory: incremental value of wrist PPG over a baseline that includes blood pressure, in the Hefei participants with
recorded blood pressure. Same features, screening, learners and inference as the primary analysis
(24_matched_unified.py): 10 x 10-fold CV, per-fold SSE-based dR2, Nadeau-Bengio corrected CI. Ridge only (small n).
Baselines: age + SBP; age + MAP; demographics (age, sex, height, weight, BMI) + SBP + DBP.  Added: HR, CT, CTR, K, MTT.
Usage: python 42_hefei_bp_subset.py <results_dir> <hefei_xlsx>
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R = Path(sys.argv[1])
src = (Path(__file__).parent / "24_matched_unified.py").read_text()
defs = src[src.index("def screen("):src.index("def only(")]
ns = {}; exec("import numpy as np, pandas as pd\nfrom scipy import stats\nfrom sklearn.model_selection import KFold\nfrom sklearn.linear_model import RidgeCV\nfrom sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.impute import SimpleImputer\nfrom xgboost import XGBRegressor\n" + defs, ns)
hef = pd.read_csv(R / "hefei_li_features.csv")
X = pd.read_excel(sys.argv[2]); X.columns = [str(c).replace("\n", " ") for c in X.columns]; X = X[X.iloc[:, 0].astype(str).str.startswith("HW")]
C = list(X.columns); num = lambda i: pd.to_numeric(X[C[i]], errors="coerce").values
ok = np.isfinite(num(19)); assert np.allclose(hef.y.values, num(19)[ok])
hef["sbp"] = num(20)[ok]; hef["dbp"] = num(21)[ok]; hef["map"] = hef.dbp + (hef.sbp - hef.dbp) / 3
d = ns["screen"](hef, "real"); d = d[d.sbp.notna() & d.dbp.notna()].reset_index(drop=True)
print("participants with cfPWV and BP:", len(d), "age", d.age.min(), "-", d.age.max(), "cfPWV", round(d.y.mean(), 2), round(d.y.std(), 2))
print("r(cfPWV, SBP) =", round(np.corrcoef(d.y, d.sbp)[0, 1], 2), " r(cfPWV, age) =", round(np.corrcoef(d.y, d.age)[0, 1], 2))
F5 = ["hr", "ct", "ctr", "k", "mtt"]; DEMO = ["age", "sex", "height", "weight", "bmi"]; rows = []
for nm, base in [("age", ["age"]), ("age + SBP", ["age", "sbp"]), ("age + MAP", ["age", "map"]), ("demographics + SBP + DBP", DEMO + ["sbp", "dbp"])]:
    r = ns["compare"](d, base, F5, "ridge"); r.update(baseline=nm, added="5 wrist features"); rows.append(r); print(r)
for nm, base in [("age", ["age"]), ("demographics", DEMO)]:
    r = ns["compare"](d, base, ["sbp"], "ridge"); r.update(baseline=nm, added="SBP"); rows.append(r); print(r)
pd.DataFrame(rows).to_csv(R / "hefei_bp_subset.csv", index=False)
