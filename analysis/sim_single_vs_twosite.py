"""In-silico analysis (Pulse Wave Database, Charlton et al. 2019).

Question: how much cfPWV information is in (a) age, (b) single-site finger-PPG
morphology, (c) two-site finger-to-toe PPG timing -- beyond age?
Mirrors the analysis run on the real Hefei cohort (wrist-PPG features vs.
finger-toe timing) so results can be compared side by side.

Usage: python sim_single_vs_twosite.py <pwdb_dir> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

pw_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

def load(name):
    d = pd.read_csv(pw_dir / name)
    d.columns = [c.strip() for c in d.columns]
    return d.set_index("Subject Number")

hp, on, ix = load("pwdb_haemod_params.csv"), load("pwdb_onset_times.csv"), load("pwdb_pw_indices.csv")
df = pd.DataFrame(index=hp.index)
df["age"] = hp["age [years]"]
df["hr"] = hp["HR [bpm]"]
df["pwv_cf"] = hp["PWV_cf [m/s]"]

# single-site finger PPG morphology (fiducial amplitudes/times, standard indices)
morph_cols = [c for c in ix.columns if c.startswith("Digital_PPG")] + \
             ["Digital_RI", "Digital_SI", "Digital_AGI_mod"]
morph_cols = [c for c in morph_cols if c != "Digital_PPGsys_V"]  # constant (normalised)
for c in morph_cols:
    df[c] = ix[c]

# two-site timing: toe (anterior tibial) PPG onset minus finger (digital) PPG onset [s]
df["ft_dt"] = on["AntTibial_PPG"] - on["Digital_PPG"]
# onset detection occasionally fails (wrap-around to next beat) -> exclude implausible values
ok_dt = df["ft_dt"].between(0.0, 0.25)
print(f"subjects {len(df)}, finger-toe dt plausible {ok_dt.sum()}")
df = df[ok_dt & df["pwv_cf"].notna()].copy()

def partial_r(x, y, z):
    A = np.c_[np.ones(len(z)), z]
    rx = x - A @ np.linalg.lstsq(A, x, rcond=None)[0]
    ry = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])

def cv_eval(X, y, model, seeds=3):
    r2s, maes = [], []
    for s in range(seeds):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        p = cross_val_predict(pipe, X, y, cv=KFold(10, shuffle=True, random_state=s))
        r2s.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        maes.append(np.abs(y - p).mean())
    return float(np.mean(r2s)), float(np.std(r2s)), float(np.mean(maes))

def run(df, jitter_ms=0.0, morph_noise=0.0, tag="noise-free"):
    d = df.copy()
    if jitter_ms:  # independent onset jitter at each site -> sqrt(2) on the difference
        d["ft_dt"] = d["ft_dt"] + rng.normal(0, np.sqrt(2) * jitter_ms / 1000, len(d))
    if morph_noise:  # multiplicative measurement noise on each morphology feature (fraction of its SD)
        for c in morph_cols:
            d[c] = d[c] + rng.normal(0, morph_noise * d[c].std(), len(d))
    y = d["pwv_cf"].values
    sets = {
        "age": ["age"],
        "age+HR": ["age", "hr"],
        "single-site morphology": morph_cols,
        "two-site timing": ["ft_dt"],
        "age+HR+morphology": ["age", "hr"] + morph_cols,
        "age+HR+two-site timing": ["age", "hr", "ft_dt"],
        "age+HR+morphology+timing": ["age", "hr", "ft_dt"] + morph_cols,
    }
    rows = []
    for mname, model in [("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25))),
                         ("gboost", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0))]:
        for sname, cols in sets.items():
            r2, sd, mae = cv_eval(d[cols].values, y, model)
            rows.append(dict(condition=tag, model=mname, features=sname, R2=round(r2, 3), R2_sd=round(sd, 3), MAE=round(mae, 3)))
            print(f"[{tag}] {mname:6s} {sname:28s} R2={r2:.3f} MAE={mae:.3f}", flush=True)
    pr = {c: partial_r(d[c].values, y, d["age"].values) for c in ["ft_dt"] + morph_cols if d[c].notna().all()}
    return rows, pr

all_rows, partials = [], {}
for tag, j, m in [("noise-free", 0, 0), ("realistic (5 ms jitter, 30% morph noise)", 5, 0.3),
                  ("harsh (10 ms jitter, 60% morph noise)", 10, 0.6)]:
    rows, pr = run(df, j, m, tag)
    all_rows += rows
    partials[tag] = pr

pd.DataFrame(all_rows).to_csv(out_dir / "sim_model_comparison.csv", index=False)
pr_df = pd.DataFrame(partials)
pr_df["raw_r_noise_free"] = [float(np.corrcoef(df[c], df["pwv_cf"])[0, 1]) for c in pr_df.index]
pr_df.round(3).to_csv(out_dir / "sim_partial_correlations.csv")
print(pr_df.round(2).sort_values("noise-free", key=abs, ascending=False).head(15).to_string())
json.dump({"n": int(len(df)), "age_r": float(np.corrcoef(df.age, df.pwv_cf)[0, 1])},
          open(out_dir / "sim_summary.json", "w"), indent=2)
