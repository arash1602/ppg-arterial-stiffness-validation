"""Study B (feature models) - faithful re-implementation of the two published feature-based PWDB models, then
unchanged application to real finger PPG (real_500.npz, the same input format as the deep models).

IEEE Access 2025 : 60 interpretable PPG/SDPPG features, XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5,
                   objective='reg:squarederror'), StratifiedKFold(5, shuffle, random_state=42) on cfPWV deciles, pooled OOF
                   metrics; published on RADIAL PPG (R2 0.993). Re-run on radial (reproduction) and digital (finger, for
                   application to real finger PPG).
ICRoM 2023       : the 21 features of its Table I (SelectKBest k=21), min-max scaling, SVM (RBF, C=800), decision tree
                   (max_depth=19), KNN (k=1); 6 age groups; 5-fold CV; DIGITAL PPG; SI with assumed height 1.75 m;
                   published accuracy SVM 0.99, DT 0.67, KNN 0.76.
Feature definitions follow the papers' verbal descriptions; where a definition is incomplete the choice is documented in
FEATURE_NOTES. Usage: python 33_repro_feature_models.py <repro_dir> <results_dir>
"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import savgol_filter
from scipy.integrate import simpson
from scipy.stats import skew, kurtosis
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")
D, O = Path(sys.argv[1]), Path(sys.argv[2]); FS = 500.0
FEATURE_NOTES = {
    "fiducials": "systolic peak = global maximum; dicrotic notch = first local minimum of the PPG after the peak (else the "
                 "maximum of the second derivative after the peak); diastolic peak = maximum after the notch (else the notch); "
                 "SDPPG a-e = alternating extrema of the smoothed second derivative within 60% of the beat",
    "datum": "start/end datum lines = straight lines from onset to systolic peak and from systolic peak to beat end; datum "
             "areas = integrals of the PPG minus these lines; datum differences = PPG minus line",
    "si/ri": "SI = 1.75 m / (t_diastolic - t_systolic) (ICRoM assumption; IEEE Access used the dataset index - not available "
             "for real data, so the same definition is used throughout); RI = diastolic/systolic amplitude",
    "scaling": "ICRoM: min-max scaling of features to 0-1 (as stated)",
    "missing": "NaN where a fiducial is not found; median-imputed within training folds",
}

def unpad(x):
    nz = np.where(x > 0)[0]; return x[: nz[-1] + 1] if len(nz) else x

def fiducials(b):
    n = len(b); t = np.arange(n) / FS
    d1 = np.gradient(b) * FS; w = max(5, int(0.03 * FS) | 1)
    d2 = np.gradient(savgol_filter(d1, w, 2) if w < n else d1) * FS
    ip = int(np.argmax(b))
    seg = b[ip + 1: int(0.9 * n)]; mins = np.where((seg[1:-1] < seg[:-2]) & (seg[1:-1] <= seg[2:]))[0]
    if len(mins): inot = ip + 2 + mins[0]
    else:
        s2 = d2[ip + 1: int(0.9 * n)]; inot = ip + 1 + int(np.argmax(s2)) if len(s2) else np.nan
    idia = (inot + int(np.argmax(b[inot:]))) if np.isfinite(inot) else np.nan
    if np.isfinite(idia) and idia <= inot: idia = inot
    ia = int(np.argmax(d2[: max(ip, 2)])); pts = {"a": ia}; sign, i = -1, ia
    for nm in "bcde":
        s = d2[i + 1: int(0.6 * n)]
        if len(s) < 3: break
        c = np.where(np.diff(np.sign(np.diff(s))) == (2 if sign < 0 else -2))[0]
        if len(c) == 0: break
        i = i + 2 + c[0]; pts[nm] = i; sign *= -1
    return t, d1, d2, ip, inot, idia, pts

def sdppg_feats(d2, pts, out):
    a = d2[pts["a"]]
    for nm in "bcde":
        out[f"{nm}/a"] = d2[pts[nm]] / a if nm in pts else np.nan
        out[f"A_{nm}"] = d2[pts[nm]] if nm in pts else np.nan
    out["A_a"] = a
    g = lambda nm: d2[pts[nm]] if nm in pts else np.nan
    out["AGI"] = (g("b") - g("c") - g("d") - g("e")) / a; out["AGI_int"] = (g("b") - g("e")) / a; out["AGI_mod"] = (g("b") - g("c") - g("d")) / a
    for p, q in [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("a", "c"), ("a", "d"), ("a", "e"), ("c", "e")]:
        if p in pts and q in pts:
            dt = (pts[q] - pts[p]) / FS; out[f"t_{p}{q}"] = dt; out[f"slope_{p}{q}"] = (g(q) - g(p)) / dt if dt > 0 else np.nan
        else: out[f"t_{p}{q}"] = out[f"slope_{p}{q}"] = np.nan

def access_features(b):
    """IEEE Access 2025 feature set (60 features)."""
    b = (b - b.min()) / (np.ptp(b) + 1e-12); n = len(b); t, d1, d2, ip, inot, idia, pts = fiducials(b); o = {}
    o["AUC"] = simpson(b, x=t); o["S_AUC"] = simpson(b[: ip + 1], x=t[: ip + 1]) if ip > 1 else np.nan
    o["D_AUC"] = simpson(b[ip:], x=t[ip:]) if n - ip > 2 else np.nan; o["AUC_ratio"] = o["S_AUC"] / o["D_AUC"] if o["D_AUC"] else np.nan
    o["rise_time"] = t[ip]; o["decay_time"] = t[-1] - t[ip]; o["rise_decay_ratio"] = o["decay_time"] / o["rise_time"] if o["rise_time"] else np.nan
    o["amplitude"] = 0.5 * (b.max() - b.min())
    h = b[ip] - b[0]; o["upslope"] = h / t[ip] if t[ip] else np.nan; o["downslope"] = (b[-1] - b[ip]) / o["decay_time"] if o["decay_time"] else np.nan
    o["up_length"] = np.hypot(t[ip], h); o["down_length"] = np.hypot(o["decay_time"], b[ip] - b[-1])
    o["onset_end_slope"] = (b[-1] - b[0]) / t[-1]; o["slope_ratio"] = o["upslope"] / abs(o["downslope"]) if o["downslope"] else np.nan
    o["length_height_ratio"] = (o["up_length"] + o["down_length"]) / (b.max() - b.min()); o["slope_length_ratio"] = o["upslope"] / o["up_length"]
    o["upslope_length_ratio"] = o["up_length"] / (o["up_length"] + o["down_length"]); o["downslope_length_ratio"] = o["down_length"] / (o["up_length"] + o["down_length"])
    ls = np.interp(t[: ip + 1], [t[0], t[ip]], [b[0], b[ip]]); le = np.interp(t[ip:], [t[ip], t[-1]], [b[ip], b[-1]])
    ds, de = b[: ip + 1] - ls, b[ip:] - le
    o["start_datum_area"] = simpson(ds, x=t[: ip + 1]) if ip > 1 else np.nan; o["end_datum_area"] = simpson(de, x=t[ip:]) if n - ip > 2 else np.nan
    o["datum_area_ratio"] = o["start_datum_area"] / o["end_datum_area"] if o["end_datum_area"] else np.nan
    o["max_start_datum_diff"] = ds.max(); o["med_start_datum_diff"] = np.median(ds); o["max_end_datum_diff"] = de.max(); o["med_end_datum_diff"] = np.median(de)
    half = b.min() + 0.5 * (b.max() - b.min()); above = np.where(b >= half)[0]
    if len(above):
        i0, i1 = above[0], above[-1]
        o["pulse_width"] = (i1 - i0) / FS; o["systolic_width"] = (ip - i0) / FS; o["diastolic_width"] = (i1 - ip) / FS
        o["width_ratio"] = o["systolic_width"] / o["diastolic_width"] if o["diastolic_width"] else np.nan
    else: o["pulse_width"] = o["systolic_width"] = o["diastolic_width"] = o["width_ratio"] = np.nan
    o["variance"] = b.var(); o["skewness"] = skew(b); o["kurtosis"] = kurtosis(b); o["PIR"] = np.diff(b).max() / np.mean(np.abs(b))
    o["SI"] = 1.75 / ((idia - ip) / FS) if np.isfinite(idia) and idia > ip else np.nan
    o["RI"] = b[int(idia)] / b[ip] if np.isfinite(idia) else np.nan
    sdppg_feats(d2, pts, o)
    for k in ["A_a", "A_b", "A_c", "A_d", "A_e", "AGI", "t_bc", "t_cd", "slope_bc", "slope_cd", "t_ac", "slope_ac", "t_ce", "slope_ce"]: o.pop(k, None)
    return o

def icrom_features(b):
    """ICRoM 2023 - exactly the 21 features of Table I (digital PPG; derivatives per sample as in the paper's figures;
    times in s from pulse onset; T = cycle duration; SI with assumed height 1.75 m)."""
    b = (b - b.min()) / (np.ptp(b) + 1e-12); n = len(b); t, d1s, d2s, ip, inot, idia, pts = fiducials(b)
    x1 = np.gradient(b); w = max(5, int(0.03 * FS) | 1); x2 = np.gradient(savgol_filter(x1, w, 2) if w < n else x1)
    T = n / FS; o = {}; ok = np.isfinite(inot) and np.isfinite(idia)
    o["dic"] = b[int(inot)] if ok else np.nan; o["dia"] = b[int(idia)] if ok else np.nan
    o["t_dia"] = T - inot / FS if ok else np.nan                      # Table I: t_dia = T - t_dic
    o["RI"] = b[int(idia)] / b[ip] if ok else np.nan
    o["SI"] = 1.75 / ((idia - ip) / FS) if ok and idia > ip else np.nan
    ims = int(np.argmax(x1[: ip + 1])); o["ms"] = x1[ims] / b[ip]
    g = lambda nm: x2[pts[nm]] if nm in pts else np.nan; tt = lambda nm: pts[nm] / FS if nm in pts else np.nan
    a = g("a")
    o["a"], o["d"], o["e"] = a, g("d"), g("e"); o["d/a"] = g("d") / a; o["e/a"] = g("e") / a
    o["AGI_int"] = (g("b") - g("e")) / a; o["AGI_mod"] = (g("b") - g("c") - g("d")) / a
    o["t_a"], o["t_b"], o["t_c"] = tt("a"), tt("b"), tt("c")
    o["t_a-c"] = tt("a") - tt("c"); o["t_c-d"] = tt("c") - tt("d"); o["t_c-e"] = tt("c") - tt("e"); o["t_d-e"] = tt("d") - tt("e")
    o["slope_a-d"] = (g("a") - g("d")) / (tt("d") - tt("a")); o["slope_d-e"] = (g("d") - g("e")) / (tt("d") - tt("e"))
    return o

def table(X, fn):
    return pd.DataFrame([fn(unpad(x.astype(float))) for x in X]).replace([np.inf, -np.inf], np.nan)

P = np.load(D / "pwdb_500.npz"); Rz = np.load(D / "real_500.npz"); age = P["age"]; pwv = P["pwv"]
AGES = np.array([25, 35, 45, 55, 65, 75]); cls = np.searchsorted(AGES, age)
real = {v: Rz[f"{v}_x"].astype(np.float32) for v in ["bp", "lp"]}; nrec, kb, _ = real["bp"].shape; rec_age = Rz["rec_age"]
rows = []; realcols = {"subject": Rz["rec_subject"], "age": rec_age, "after": Rz["rec_after"]}

def real_tables(fn):
    return {v: table(real[v].reshape(nrec * kb, -1), fn) for v in real}

# ---------------- IEEE Access 2025 (XGBoost, cfPWV)
RT_A = real_tables(access_features)
for site in ["radial", "digital"]:
    Xf = table(P[f"{site}_x"], access_features); cols = list(Xf.columns)
    yb = pd.qcut(pwv, 10, labels=False); oof = np.zeros(len(pwv)); r2s = []
    mk = lambda: XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, objective="reg:squarederror", n_jobs=8, verbosity=0)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Xf, yb):
        m = mk().fit(Xf.iloc[tr], pwv[tr]); oof[te] = m.predict(Xf.iloc[te])
        r2s.append(1 - ((pwv[te] - oof[te]) ** 2).sum() / ((pwv[te] - pwv[te].mean()) ** 2).sum())
    r2 = 1 - ((pwv - oof) ** 2).sum() / ((pwv - pwv.mean()) ** 2).sum()
    d = dict(model=f"access_xgb_{site}", kind="in silico CV", n=len(pwv), n_features=len(cols), R2=round(r2, 4), R2_fold_sd=round(float(np.std(r2s)), 4),
             MAE=round(float(np.abs(pwv - oof).mean()), 4), RMSE=round(float(np.sqrt(((pwv - oof) ** 2).mean())), 4)); rows.append(d); print(json.dumps(d), flush=True)
    m = mk().fit(Xf, pwv)
    for v in real:
        p = m.predict(RT_A[v][cols]).reshape(nrec, kb).mean(1); realcols[f"access_xgb_{site}_{v}"] = p
        d = dict(model=f"access_xgb_{site}", kind=f"real {v}", n=nrec, r_age=round(float(np.corrcoef(rec_age, p)[0, 1]), 4), mean_pred=round(float(p.mean()), 3), sd_pred=round(float(p.std()), 3))
        rows.append(d); print(json.dumps(d), flush=True)

# ---------------- ICRoM 2023 (SelectKBest k=10 + SVM / DT / KNN, 6 age groups, digital)
Xf = table(P["digital_x"], icrom_features); cols = list(Xf.columns); RT_I = real_tables(icrom_features)
from sklearn.preprocessing import MinMaxScaler
MODELS = {"svm": lambda: SVC(kernel="rbf", C=800, probability=True, random_state=0), "dt": lambda: DecisionTreeClassifier(max_depth=19, random_state=0),
          "knn": lambda: KNeighborsClassifier(n_neighbors=1)}
for name, mk in MODELS.items():
    pipe = lambda: make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler(), SelectKBest(f_classif, k=21), mk())
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Xf, cls):
        m = pipe().fit(Xf.iloc[tr], cls[tr]); accs.append(float((m.predict(Xf.iloc[te]) == cls[te]).mean()))
    m = pipe().fit(Xf, cls)
    d = dict(model=f"icrom_{name}", kind="in silico CV", n=len(cls), acc=round(float(np.mean(accs)), 4), acc_sd=round(float(np.std(accs)), 4), n_features=len(cols)); rows.append(d); print(json.dumps(d), flush=True)
    for v in real:
        pr = m.predict_proba(RT_I[v][cols]).reshape(nrec, kb, 6).mean(1); ea = pr @ AGES
        realcols[f"icrom_{name}_{v}"] = ea; realcols[f"icrom_{name}_{v}_cls"] = AGES[pr.argmax(1)]
        d = dict(model=f"icrom_{name}", kind=f"real {v}", n=nrec, r_age=round(float(np.corrcoef(rec_age, ea)[0, 1]), 4), mean_pred=round(float(ea.mean()), 3), sd_pred=round(float(ea.std()), 3))
        rows.append(d); print(json.dumps(d), flush=True)
pd.DataFrame(rows).to_csv(O / "repro_feature_models.csv", index=False); pd.DataFrame(realcols).to_csv(O / "repro_feature_models_real.csv", index=False)
json.dump(FEATURE_NOTES, open(O / "repro_feature_notes.json", "w"), indent=1)
print("done")
