"""PWDB factorial sensitivity of the published cfPWV models (do the models respond to arterial
stiffness at fixed age, or to other simulated physiology?). PWDB varies six parameters (aortic/arterial PWV, arterial
diameter DIA, HR, LVET, SV, MBP) at -1/0/+1 SD in a full factorial design at each of six ages. For each model, out-of-
sample predictions of cfPWV are (1) correlated with the true model cfPWV within each age, and (2) regressed on the six
coded factors with age fixed effects; the same regression of the TRUE cfPWV gives the response a perfect estimator
would have. Feature model: IEEE Access XGBoost (5-fold out-of-fold); deep models: saved networks' test-set predictions
(insilico_test_<key>.csv from reproduce_published.py --predict_only), if present.
Usage: python 50_pwdb_factorial_sensitivity.py <repro_dir> <pwdb_dir> <results_dir> [gpu_repro_dir]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
D, PW, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); G = Path(sys.argv[4]) if len(sys.argv) > 4 else None
v = pd.read_csv(PW / "pwdb_model_variations.csv"); v.columns = [c.strip() for c in v.columns]; v = v.set_index("SUBJECT NUMBER")
FAC = ["PWV", "DIA", "HR", "LVET", "SV", "MBP"]
preds = {}
oof = O / "pwdb_access_oof.csv"
if not oof.exists():
    src = (Path(__file__).parent / "33_repro_feature_models.py").read_text().split('P = np.load(D / "pwdb_500.npz")')[0]
    sys.argv = ["x", str(D), str(O)]; ns = {}; exec(compile(src, "33_defs", "exec"), ns)
    from xgboost import XGBRegressor
    from sklearn.model_selection import StratifiedKFold
    P = np.load(D / "pwdb_500.npz"); out = pd.DataFrame({"subject": P["subject"], "age": P["age"], "pwv": P["pwv"]})
    yb = pd.qcut(P["pwv"], 10, labels=False)
    for site in ["radial", "digital"]:
        X = ns["table"](P[f"{site}_x"], ns["access_features"]); p = np.zeros(len(X))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, yb):
            p[te] = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, objective="reg:squarederror", n_jobs=8, verbosity=0).fit(X.iloc[tr], P["pwv"][tr]).predict(X.iloc[te])
        out[f"access_{site}"] = p
    out.to_csv(oof, index=False)
A = pd.read_csv(oof)
for k in ["access_radial", "access_digital"]: preds[k] = A[["subject", "age", "pwv", k]].rename(columns={k: "pred"})
if G is not None:
    for k in ["sivip_1d", "sivip_spec", "embc_resnet18"]:
        f = G / f"insilico_test_{k}.csv"
        if f.exists(): preds[k] = pd.read_csv(f)
rows, coef = [], []
for k, d in preds.items():
    d = d.copy(); d["subject"] = d.subject.astype(int); d = d.join(v[FAC], on="subject")
    r_within = [np.corrcoef(g.pred, g.pwv)[0, 1] for _, g in d.groupby("age")]
    ages = pd.get_dummies(d.age.astype(int), prefix="a", drop_first=True).astype(float)
    Z = np.c_[np.ones(len(d)), d[FAC].values, ages.values]
    bp = np.linalg.lstsq(Z, d.pred.values, rcond=None)[0][1:7]; bt = np.linalg.lstsq(Z, d.pwv.values, rcond=None)[0][1:7]
    res_p = d.pred.values - Z @ np.linalg.lstsq(Z, d.pred.values, rcond=None)[0]
    rows.append(dict(model=k, n=len(d), R2=1 - ((d.pwv - d.pred) ** 2).sum() / ((d.pwv - d.pwv.mean()) ** 2).sum(), r_within_age_mean=np.mean(r_within), r_within_age_min=np.min(r_within)))
    for f_, a_, b_ in zip(FAC, bp, bt): coef.append(dict(model=k, factor=f_, response_model=a_, response_true=b_, difference=a_ - b_))
R = pd.DataFrame(rows); C = pd.DataFrame(coef)
R.round(4).to_csv(O / "pwdb_factorial_summary.csv", index=False); C.round(4).to_csv(O / "pwdb_factorial_coefficients.csv", index=False)
print(R.round(3).to_string()); print(C.pivot(index="factor", columns="model", values="response_model").round(3).join(C[C.model == C.model.iloc[0]].set_index("factor").response_true.round(3).rename("TRUE cfPWV")).to_string())
