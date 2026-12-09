"""MCD-rPPG analyses.
(1) What is 'rigidity'? Agreement with our PPG stiffness index SI = height / dT(sys->dia).
(2) Incremental value of PPG features over demographics for rigidity (subject-grouped CV).
(3) Rest vs post-exercise: change in rigidity, HR, SI.
(4) Sim-to-real: models trained on PWDB digital-PPG features at 100 Hz (identical extraction code)
    applied to MCD beats; age prediction compared with models trained on MCD itself.
Usage: python mcd_analysis.py <pwdb_dir> <results_dir>
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.signal import resample_poly, butter, filtfilt
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppg_features import beat_features

P, R = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(0)
df = pd.read_csv(R / "mcd_features.csv")
df = df[df.ct.notna()].copy()
PPG = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c", "d/a", "t_d", "hr_ppg"]
DEMO = ["age", "sex", "bmi"]
out = {}

def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
pipe = lambda m: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
ridge = lambda: RidgeCV(alphas=np.logspace(-3, 3, 25))
gb = lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=0)

# ---------- (1) rigidity vs our SI
ok = df.si.notna()
r_si, p_si = stats.pearsonr(df.si[ok], df.rigidity[ok]); rho_si = stats.spearmanr(df.si[ok], df.rigidity[ok])[0]
inv_dt = 1 / df.dt_sys_dia[ok]
out["rigidity_vs_SI"] = dict(n=int(ok.sum()), pearson=round(r_si, 3), spearman=round(rho_si, 3),
                            r_height=round(df.rigidity.corr(df.height), 3), r_inv_dt=round(np.corrcoef(inv_dt, df.rigidity[ok])[0, 1], 3),
                            r_age=round(df.rigidity.corr(df.age), 3), r_hr=round(df.rigidity.corr(df.hr_ppg), 3),
                            rigidity_mean_sd=f"{df.rigidity.mean():.2f}+-{df.rigidity.std():.2f}", si_mean_sd=f"{df.si.mean():.2f}+-{df.si.std():.2f}")
print("(1)", out["rigidity_vs_SI"], flush=True)

# ---------- (3) rest vs exercise
w = df.pivot_table(index="subject", columns="step", values=["rigidity", "hr_ppg", "si", "sbp"])
w = w.dropna()
chg = {}
for v in ["rigidity", "hr_ppg", "si", "sbp"]:
    d = w[(v, "after")] - w[(v, "before")]
    chg[v] = dict(n=int(len(d)), before=round(w[(v, "before")].mean(), 2), after=round(w[(v, "after")].mean(), 2),
                  mean_change=round(d.mean(), 2), p=float(stats.ttest_rel(w[(v, "after")], w[(v, "before")]).pvalue),
                  identical_frac=round(float((d.abs() < 1e-9).mean()), 3))
dR = w[("rigidity", "after")] - w[("rigidity", "before")]; dS = w[("si", "after")] - w[("si", "before")]
chg["corr_change_rigidity_vs_change_SI"] = round(float(np.corrcoef(dR, dS)[0, 1]), 3)
out["rest_vs_exercise"] = chg; print("(3)", chg, flush=True)

# ---------- (2) incremental value for rigidity and for age (subject-grouped 10-fold)
g = df.subject.values
def cvp(X, y, mk):
    return cross_val_predict(pipe(mk()), X, y, cv=GroupKFold(10), groups=g)
def boot_dr2(y, pa, pb, n=500):
    subs = np.unique(g); idx = {s: np.where(g == s)[0] for s in subs}; ds = []
    for _ in range(n):
        ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
        ds.append(r2(y[ii], pb[ii]) - r2(y[ii], pa[ii]))
    return np.mean(ds), np.percentile(ds, 2.5), np.percentile(ds, 97.5)
rows = []
for target, demo in [("rigidity", DEMO), ("rigidity", DEMO + ["sbp", "dbp"]), ("age", ["sex", "bmi"])]:
    y = df[target].values
    for mname, mk in [("ridge", ridge), ("gboost", gb)]:
        pa = cvp(df[demo].values, y, mk); pp = cvp(df[PPG].values, y, mk); pb = cvp(df[demo + PPG].values, y, mk)
        dm, lo, hi = boot_dr2(y, pa, pb)
        rows.append(dict(target=target, baseline="+".join(demo), model=mname, R2_baseline=round(r2(y, pa), 3),
                         R2_ppg=round(r2(y, pp), 3), R2_both=round(r2(y, pb), 3), dR2=round(dm, 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                         MAE_baseline=round(np.abs(y - pa).mean(), 2), MAE_both=round(np.abs(y - pb).mean(), 2)))
        print("(2)", rows[-1], flush=True)
# rigidity with our SI added (circularity check)
y = df.rigidity.values
pa = cvp(df[DEMO + PPG].values, y, ridge); pb = cvp(df[DEMO + PPG + ["si", "dt_sys_dia"]].values, y, ridge)
rows.append(dict(target="rigidity", baseline="demo+PPG", model="ridge", R2_baseline=round(r2(y, pa), 3), R2_both=round(r2(y, pb), 3),
                 dR2=round(r2(y, pb) - r2(y, pa), 3), note="adding SI and dT(sys-dia)"))
print("(2b)", rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "mcd_incremental_value.csv", index=False)

# ---------- (4) sim-to-real: PWDB digital PPG at 100 Hz, identical feature code
hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
dig = pd.read_csv(P / "csv" / "PWs_Digital_PPG.csv"); dig.columns = [c.strip() for c in dig.columns]; dig = dig.set_index("Subject Number")
BL, AL = butter(4, 12 / 250, btype="low")
srows = {}
for s in dig.index:
    b = dig.loc[s].values.astype(float); b = b[~np.isnan(b)]; n0 = len(b)
    sig = b - b.mean(); b = b + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** 3), n0)  # 30 dB
    b = filtfilt(BL, AL, np.r_[b, b, b])[n0:2 * n0]
    b = resample_poly(np.r_[b, b, b], 1, 5); m = len(b) // 3; b = b[m:2 * m]
    try:
        f = beat_features(b, 100.0); f["hr_ppg"] = hp.loc[s, "HR [bpm]"]; srows[s] = f
    except Exception: pass
sim = pd.DataFrame.from_dict(srows, orient="index")
sim["age"] = hp.loc[sim.index, "age [years]"]; sim["pwv"] = hp.loc[sim.index, "PWV_cf [m/s]"]
sim.to_csv(R / "sim_digital_100Hz_features.csv")

feats = [c for c in PPG if sim[c].notna().mean() > 0.9 and df[c].notna().mean() > 0.9]
res = []
Xs, Xr = sim[feats].values, df[feats].values
for mname, mk in [("ridge", ridge), ("gboost", gb),
                  ("MLP", lambda: MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=2000, early_stopping=True, random_state=0))]:
    # sim -> real, age
    m = pipe(mk()).fit(Xs, sim.age.values); pr = m.predict(Xr)
    res.append(dict(model=mname, train="PWDB (sim)", test="MCD (real)", target="age", r=round(np.corrcoef(pr, df.age)[0, 1], 3),
                    R2=round(r2(df.age.values, pr), 3), MAE=round(np.abs(df.age.values - pr).mean(), 2)))
    # sim cfPWV model -> real rigidity / age (association only)
    m2 = pipe(mk()).fit(Xs, sim.pwv.values); pw = m2.predict(Xr)
    res.append(dict(model=mname, train="PWDB (sim)", test="MCD (real)", target="predicted cfPWV vs rigidity",
                    r=round(np.corrcoef(pw, df.rigidity)[0, 1], 3), r_vs_age=round(np.corrcoef(pw, df.age)[0, 1], 3)))
    # real -> real, age (grouped CV)
    pc = cvp(Xr, df.age.values, mk)
    res.append(dict(model=mname, train="MCD (real, CV)", test="MCD (real)", target="age", r=round(np.corrcoef(pc, df.age)[0, 1], 3),
                    R2=round(r2(df.age.values, pc), 3), MAE=round(np.abs(df.age.values - pc).mean(), 2)))
    # sim in-domain reference (10-fold)
    from sklearn.model_selection import KFold
    ps = cross_val_predict(pipe(mk()), Xs, sim.age.values, cv=KFold(10, shuffle=True, random_state=0))
    res.append(dict(model=mname, train="PWDB (sim, CV)", test="PWDB (sim)", target="age", r=round(np.corrcoef(ps, sim.age)[0, 1], 3),
                    R2=round(r2(sim.age.values, ps), 3), MAE=round(np.abs(sim.age.values - ps).mean(), 2)))
    for x in res[-4:]: print("(4)", x, flush=True)
# feature distribution shift sim vs real
shift = pd.DataFrame({c: dict(sim_mean=sim[c].mean(), sim_sd=sim[c].std(), real_mean=df[c].mean(), real_sd=df[c].std(),
                              smd=(df[c].mean() - sim[c].mean()) / sim[c].std(),
                              r_age_sim=sim[[c, "age"]].corr().iloc[0, 1], r_age_real=df[[c, "age"]].corr().iloc[0, 1]) for c in feats}).T
shift.round(3).to_csv(R / "sim_vs_mcd_feature_shift.csv")
print(shift.round(2).to_string())
pd.DataFrame(res).to_csv(R / "sim_to_real_transfer.csv", index=False)
import json; json.dump(out, open(R / "mcd_summary.json", "w"), indent=2, default=float)
print("age dist MCD:", df.age.describe().round(1).to_dict(), " >=40:", int((df.age >= 40).sum()))
