"""Robustness of the multi-cohort PPG ageing signature.
(1) PWDB harmonised per-subject features (same processing and random stream as 25_harmonised_sim.py).
(2) Feature-age correlations (a) unadjusted, all ages; (b) common age range 25-68 y, partial r given heart rate and
    sex (PWDB: heart rate only); (c) (b) + systolic BP where available; (d) age-matched subsamples: equal numbers per
    age band (25-34, 35-44, 45-54, 55-68) drawn 200 times from PPG-BP, VitalDB and NUS (MCD-rPPG has too few older
    participants; NUS: unadjusted, no covariates released).
(3) Profile agreement between sources with participant-bootstrap CIs (2,000 resamples of participants within every
    source, participant-cluster for MCD-rPPG; the profile correlation is recomputed in every resample).
Usage: python 41_signature_robustness.py <pwdb_dir> <repro_dir> <results_dir>
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppg_features import beat_features
P, D, R = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FEATS = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c"]
RATIO = ["ctr", "k", "b/a", "c/a", "max_upslope"]

pw_file = R / "pwdb_harmonised_features.csv"
if not pw_file.exists():
    rng = np.random.default_rng(7); B, A = butter(2, [0.5 / 50, 10 / 50], btype="band")
    hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
    dig = pd.read_csv(P / "csv" / "PWs_Digital_PPG.csv"); dig.columns = [c.strip() for c in dig.columns]; dig = dig.set_index("Subject Number")
    def hb(b0, snr_db=30.0, n=12):
        x = resample_poly(np.tile(b0, n), 1, 5); sig = x - x.mean(); x = x + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** (snr_db / 10)), len(x))
        x = filtfilt(B, A, x); L = len(x) // n; mid = x[5 * L: 7 * L]; on = int(np.argmin(mid[:L])); return x[5 * L + on: 6 * L + on]
    rows = []
    for s in dig.index:
        b0 = dig.loc[s].values.astype(float); b0 = b0[~np.isnan(b0)]
        for k in range(8):
            b = hb(b0)
            if k == 0:
                try: f = beat_features(b, 100.0); f.update(subject=s, age=hp.loc[s, "age [years]"], hr=hp.loc[s, "HR [bpm]"]); rows.append(f)
                except Exception: pass
    pd.DataFrame(rows).to_csv(pw_file, index=False)
C = {}
x = pd.read_csv(pw_file); x["id"] = x.subject; x["sex"] = np.nan; x["sbp"] = np.nan; C["PWDB"] = x
x = pd.read_csv(R / "mcd_features.csv"); x = x[x.ct.notna()].copy(); x["id"] = x.subject; x["hr"] = x.hr_ppg; C["MCD-rPPG"] = x
x = pd.read_csv(D / "ppgbp_features.csv"); x["id"] = x.subject; C["PPG-BP"] = x
x = pd.read_csv(D / "vitaldb" / "vitaldb_features.csv"); x["id"] = x.caseid; x["hr"] = x.hr_ppg; C["VitalDB"] = x
x = pd.read_csv(D / "nus" / "nus_features.csv"); x["id"] = x.subject; x["hr"] = np.nan; x["sex"] = np.nan; x["sbp"] = np.nan; C["NUS"] = x

def pcor(df, f, cov):
    cov = [c for c in cov if df[c].notna().any()]; d = df[[f, "age"] + cov].dropna()
    if len(d) < 15 or f not in df: return np.nan, len(d)
    Z = np.c_[np.ones(len(d)), d[cov].values] if cov else np.ones((len(d), 1))
    ra = d.age.values - Z @ np.linalg.lstsq(Z, d.age.values, rcond=None)[0]; rf = d[f].values - Z @ np.linalg.lstsq(Z, d[f].values, rcond=None)[0]
    return float(np.corrcoef(ra, rf)[0, 1]), len(d)
def prof(df, cov, feats):
    return np.array([pcor(df, f, cov)[0] if f in df else np.nan for f in feats])
SPECS = {"unadjusted, all ages": (None, []), "25-68 y, adj. HR + sex": ((25, 68), ["hr", "sex"]), "25-68 y, adj. HR + sex + SBP": ((25, 68), ["hr", "sex", "sbp"])}
rows = []
for spec, (rng_, cov) in SPECS.items():
    for c, df in C.items():
        d = df if rng_ is None else df[(df.age >= rng_[0]) & (df.age <= rng_[1])]
        for f in FEATS:
            if f not in d or (c == "NUS" and f in ("ct", "mtt", "t_b", "t_c")): continue
            r, n = pcor(d, f, cov); rows.append(dict(spec=spec, cohort=c, feature=f, r=r, n=n, n_participants=d.id.nunique()))
T = pd.DataFrame(rows); T.to_csv(R / "signature_adjusted.csv", index=False)
print(T.pivot_table(index=["spec", "feature"], columns="cohort", values="r").round(2).to_string())
print(T.groupby(["spec", "cohort"]).n_participants.max().to_string())

# age-matched subsamples (equal n per band) for PPG-BP, VitalDB, NUS
bands = [(25, 34), (35, 44), (45, 54), (55, 68)]
cnt = {c: [((C[c].age >= a) & (C[c].age <= b)).sum() for a, b in bands] for c in C}
print("participants per age band", cnt)
m = min(min(cnt[c]) for c in ["PPG-BP", "VitalDB", "NUS"]); rs = np.random.default_rng(3); AM = []
for it in range(200):
    for c in ["PPG-BP", "VitalDB", "NUS"]:
        idx = np.concatenate([rs.choice(np.where((C[c].age >= a) & (C[c].age <= b))[0], m, replace=False) for a, b in bands]); d = C[c].iloc[idx]
        for f in RATIO: dd = d[[f, "age"]].dropna(); AM.append(dict(cohort=c, feature=f, it=it, r=np.corrcoef(dd[f], dd.age)[0, 1]))
AM = pd.DataFrame(AM).groupby(["cohort", "feature"]).r.agg(["mean", lambda v: np.nanpercentile(v, 2.5), lambda v: np.nanpercentile(v, 97.5)])
AM.columns = ["r", "lo", "hi"]; AM["n_per_band"] = m; AM.round(3).to_csv(R / "signature_age_matched.csv"); print(AM.round(2).to_string())

# participant-bootstrap CIs for profile agreement
def boot_pairs(cohorts, feats, B=2000, seed=0, spec=(None, [])):
    rg = np.random.default_rng(seed); rng_, cov = spec
    data = {}
    for c in cohorts:
        d = C[c] if rng_ is None else C[c][(C[c].age >= rng_[0]) & (C[c].age <= rng_[1])]
        u, inv = np.unique(d.id.values, return_inverse=True); data[c] = (d.reset_index(drop=True), [np.where(inv == i)[0] for i in range(len(u))])
    est = {c: prof(data[c][0], cov, feats) for c in cohorts}
    pairs = [(a, b) for i, a in enumerate(cohorts) for b in cohorts[i + 1:]]
    bs = {p: [] for p in pairs}
    for _ in range(B):
        pr = {}
        for c in cohorts:
            d, groups = data[c]; j = np.concatenate([groups[i] for i in rg.integers(0, len(groups), len(groups))]); pr[c] = prof(d.iloc[j], cov, feats)
        for a, b in pairs: bs[(a, b)].append(np.corrcoef(pr[a], pr[b])[0, 1])
    return [dict(a=a, b=b, features=len(feats), r=np.corrcoef(est[a], est[b])[0, 1], lo=np.percentile(bs[(a, b)], 2.5), hi=np.percentile(bs[(a, b)], 97.5)) for a, b in pairs]
out = []
for nm, coh, feats, B, spec in [("9 features, all ages", ["PWDB", "MCD-rPPG", "PPG-BP", "VitalDB"], FEATS, 1000, (None, [])),
                                ("5 duration-invariant features, all ages", ["PWDB", "MCD-rPPG", "PPG-BP", "VitalDB", "NUS"], RATIO, 1000, (None, [])),
                                ("9 features, 25-68 y, adj. HR + sex", ["PWDB", "PPG-BP", "VitalDB"], FEATS, 1000, ((25, 68), ["hr", "sex"]))]:
    for d in boot_pairs(coh, feats, B=B, spec=spec): d["analysis"] = nm; out.append(d); print(nm, d["a"], d["b"], round(d["r"], 2), round(d["lo"], 2), round(d["hi"], 2), flush=True)
pd.DataFrame(out).round(3).to_csv(R / "signature_profile_bootstrap.csv", index=False)
