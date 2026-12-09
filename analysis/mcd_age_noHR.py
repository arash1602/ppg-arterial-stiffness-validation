"""Real-data age prediction without HR. Usage: python mcd_age_noHR.py <results_dir>"""
import sys; from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
R = Path(sys.argv[1]); df = pd.read_csv(R / "mcd_features.csv"); df = df[df.ct.notna()]
F = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c"]
y = df.age.values; g = df.subject.values; rows = []
for nm, m in [("ridge", RidgeCV(alphas=np.logspace(-3, 3, 25))), ("gboost", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=0))]:
    for lab, cols in [("waveform features, no HR", F), ("waveform + HR", F + ["hr_ppg"]), ("HR only", ["hr_ppg"])]:
        p = cross_val_predict(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m), df[cols].values, y, cv=GroupKFold(10), groups=g)
        rows.append(dict(model=nm, features=lab, R2=round(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 3), r=round(np.corrcoef(p, y)[0, 1], 3)))
        print(rows[-1])
pd.DataFrame(rows).to_csv(R / "mcd_age_noHR.csv", index=False)
