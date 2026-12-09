"""Aurora-BP stand-alone statistics on derived participant-level features (run where the Aurora-BP data are held). Feature-age
correlations of wrist PPG and radial pressure (participant bootstrap CI; partial r given HR and sex, and HR, sex and
SBP), and agreement of the age profiles with published SUMMARY profiles (reference_profiles.json: PWDB and finger-PPG
cohorts; summary statistics only, no records are joined). Usage: python 47_aurora_stats.py <aurora_dir> <tag>"""
import sys, json
import pandas as pd, numpy as np
A, tag = sys.argv[1], sys.argv[2]
d = pd.read_csv(f"{A}/derived/aurora_features{'' if tag == 'auscultatory' else '_' + tag}.csv")
ref = json.load(open(f"{A}/code/reference_profiles.json")); F = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c"]; rng = np.random.default_rng(0)
def pc(df, f, cov):
    x = df[[f, "age"] + cov].dropna(); Z = np.c_[np.ones(len(x)), x[cov].values] if cov else np.ones((len(x), 1))
    ra = x.age - Z @ np.linalg.lstsq(Z, x.age, rcond=None)[0]; rf = x[f] - Z @ np.linalg.lstsq(Z, x[f], rcond=None)[0]; return np.corrcoef(ra, rf)[0, 1], len(x)
rows = []
for sig in ["optical", "pressure"]:
    s = d[d[f"{sig}_status"] == "ok"].copy(); s["hr"] = s[f"{sig}_hr"]
    for f in F:
        c = f"{sig}_{f}"; r, n = pc(s, c, []); bs = [pc(s.iloc[rng.integers(0, len(s), len(s))], c, [])[0] for _ in range(1000)]
        rows.append(dict(protocol=tag, signal=sig, feature=f, n=n, r=r, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), r_adj_hr_sex=pc(s, c, ["hr", "male"])[0], r_adj_hr_sex_sbp=pc(s, c, ["hr", "male", "sbp"])[0]))
pd.DataFrame(rows).round(3).to_csv(f"{A}/derived/aurora_feature_age_summary_{tag}.csv", index=False)
d = d[(d.optical_status == "ok") & (d.pressure_status == "ok")].reset_index(drop=True)
def prof(x, sig): return np.array([x[[f"{sig}_{f}", "age"]].dropna().corr().iloc[0, 1] for f in F])
fin = np.mean([ref[c] for c in ["MCD-rPPG", "PPG-BP", "VitalDB"]], 0)
pairs = {"pressure vs optical (Aurora)": lambda o, p: np.corrcoef(p, o)[0, 1], "Aurora pressure vs PWDB radial pressure": lambda o, p: np.corrcoef(p, ref["PWDB radial pressure"])[0, 1],
         "Aurora optical vs PWDB radial PPG": lambda o, p: np.corrcoef(o, ref["PWDB radial PPG"])[0, 1], "Aurora pressure vs real finger PPG": lambda o, p: np.corrcoef(p, fin)[0, 1],
         "Aurora optical vs real finger PPG": lambda o, p: np.corrcoef(o, fin)[0, 1]}
o0, p0 = prof(d, "optical"), prof(d, "pressure"); bs = {k: [] for k in pairs}
for _ in range(1000):
    x = d.iloc[rng.integers(0, len(d), len(d))]; o, p = prof(x, "optical"), prof(x, "pressure")
    for k, f in pairs.items(): bs[k].append(f(o, p))
out = pd.DataFrame([dict(protocol=tag, comparison=k, r=f(o0, p0), lo=np.percentile(bs[k], 2.5), hi=np.percentile(bs[k], 97.5), n=len(d)) for k, f in pairs.items()])
out.round(3).to_csv(f"{A}/derived/aurora_profile_comparisons_{tag}.csv", index=False); print(out.round(2).to_string())
print(dict(n=len(d), age_mean=round(d.age.mean(), 1), age_sd=round(d.age.std(), 1), age_min=d.age.min(), age_max=d.age.max(), male=int(d.male.sum()), sbp=round(d.sbp.mean(), 1), sbp_sd=round(d.sbp.std(), 1), htn=int(d.htn.sum()),
           ppg_flipped=int((d.ppg_sign == -1).sum()), xcorr_median=round(d.ppg_pressure_xcorr.median(), 2), beats_opt=d.optical_n_beats.median(), beats_press=d.pressure_n_beats.median()))
