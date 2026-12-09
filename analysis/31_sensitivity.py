"""Sensitivity analyses.
(1) Hefei complete cases (all five wrist features observed, no imputation): primary increments, ridge + XGBoost, 10x10 CV.
(2) MCD-rPPG feature-age correlations with subject-cluster bootstrap CIs (both states of a participant resampled together),
    and the rest-only correlations; Fisher CI for the sim-vs-real profile correlation (9 features).
Usage: python 31_sensitivity.py <results_dir>"""
import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
R = Path(sys.argv[1]); C = Path(__file__).parent
spec = importlib.util.spec_from_file_location("u", C / "24_matched_unified.py")
src = (C / "24_matched_unified.py").read_text().split("rows = []")[0]   # reuse definitions (data, screen, compare) only
sys.argv = ["x", str(R)]; ns = {}; exec(compile(src, "24_defs", "exec"), ns)
H = ns["screen"](ns["hef"], "vivo"); F5 = ns["F5"]; DEMO = ["age", "sex", "height", "weight", "bmi"]
cc = H.dropna(subset=F5); rows = []
for L in ["ridge", "xgboost"]:
    for bn, base in [("age", ["age"]), ("demographics", DEMO)]:
        r = ns["compare"](cc, base, F5, L, 10); rows.append(dict(analysis="Hefei complete cases", learner=L, baseline=bn, **r)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "sens_complete_cases.csv", index=False)
# (2)
m = pd.read_csv(R / "mcd_features.csv"); m = m[m.ct.notna()]
h = pd.read_csv(R / "harmonised_feature_age.csv", index_col=0)
cols = list(h.index); rng = np.random.default_rng(0); subs = m.subject.unique(); idx = {s: np.where(m.subject.values == s)[0] for s in subs}
boot = {c: [] for c in cols}
for b in range(2000):
    ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))]); mm = m.iloc[ii]
    for c in cols: boot[c].append(mm[[c, "age"]].corr().iloc[0, 1])
rest = m[m.step == "before"]
out = pd.DataFrame({c: dict(r_sim=h.loc[c, "r_age_sim_harmonised"], r_real=m[[c, "age"]].corr().iloc[0, 1], lo=np.percentile(boot[c], 2.5),
                            hi=np.percentile(boot[c], 97.5), r_real_rest=rest[[c, "age"]].corr().iloc[0, 1]) for c in cols}).T.round(3)
pr = np.corrcoef(out.r_sim, out.r_real)[0, 1]; z = np.arctanh(pr); se = 1 / np.sqrt(len(cols) - 3)
out.attrs = {}; out.to_csv(R / "sens_feature_age_ci.csv")
print(out.to_string()); print("profile r", round(pr, 3), "95% CI", round(np.tanh(z - 1.96 * se), 2), round(np.tanh(z + 1.96 * se), 2),
      "rest-only profile r", round(np.corrcoef(out.r_sim, out.r_real_rest)[0, 1], 3))
