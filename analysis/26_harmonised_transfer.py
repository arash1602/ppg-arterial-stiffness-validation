"""Feature-based sim->real age transfer with harmonised preprocessing, plus agreement between simulated and real
feature-age association profiles. Usage: python 26_harmonised_transfer.py <results_dir> <dl_sim_harmonised_npz>"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppg_features import beat_features
R = Path(sys.argv[1]); Z = np.load(sys.argv[2])
cols = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c"]
# one harmonised beat per virtual subject (first realisation) -> features
x, dur, age, sub = Z["sim_x"], Z["sim_dur"], Z["sim_age"], Z["sim_subject"]
first = np.r_[True, sub[1:] != sub[:-1]]
rows = []
for b, d, a in zip(x[first], dur[first], age[first]):
    n = int(round(d * 100)); bb = np.interp(np.linspace(0, 127, n), np.arange(128), b)
    try: f = beat_features(bb, 100.0)
    except Exception: f = {}
    f["age"] = a; rows.append(f)
sim = pd.DataFrame(rows); real = pd.read_csv(R / "mcd_features.csv"); real = real[real.ct.notna()]
h = pd.read_csv(R / "harmonised_feature_age.csv", index_col=0)
rho = stats.pearsonr(h.r_age_sim_harmonised, h.r_age_real); rho_lp = stats.pearsonr(h.r_age_sim_lowpass, h.r_age_real)
out = [dict(analysis="profile agreement: r(sim feature-age r, real feature-age r) across 9 features", harmonised=round(rho[0], 3), p=round(rho[1], 3), lowpass=round(rho_lp[0], 3))]
for nm, mk in [("ridge", lambda: RidgeCV(alphas=np.logspace(-3, 3, 25))), ("xgboost", lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, verbosity=0))]:
    for std in [False, True]:
        Xs, Xr = sim[cols].copy(), real[cols].copy()
        if std: Xs = (Xs - Xs.mean()) / Xs.std(); Xr = (Xr - Xr.mean()) / Xr.std()
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), mk()).fit(Xs.values, sim.age.values)
        p = m.predict(Xr.values); ok = real.age.between(25, 75).values
        out.append(dict(analysis=f"sim->real age, harmonised features, {'per-domain standardised' if std else 'raw'}", model=nm,
                        r=round(np.corrcoef(p, real.age)[0, 1], 3), r_age25_75=round(np.corrcoef(p[ok], real.age[ok])[0, 1], 3), n=len(real)))
for o in out: print(o)
pd.DataFrame(out).to_csv(R / "harmonised_transfer.csv", index=False)
