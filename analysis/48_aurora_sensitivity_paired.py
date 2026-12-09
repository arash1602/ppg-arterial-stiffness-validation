"""Aurora-BP (stand-alone, run where the Aurora-BP data are held). Sensitivity and paired analyses:
(1) Preprocessing sensitivity: the feature-age correlations of radial pressure and wrist PPG recomputed with three
    filters (0.5-10 Hz band-pass [primary], 0.5-8 Hz, 0.5-15 Hz band-pass, 12 Hz low-pass with per-recording detrend)
    and two derivative smoothing windows (Savitzky-Golay 5 samples = 50 ms [primary; the 30 ms setting rounds up to the 5-sample minimum at 100 Hz], 9 samples = 90 ms).
(2) Paired pressure-vs-optical analysis: per participant, optical minus pressure for crest time, crest-time ratio,
    K and maximum upslope (primary processing), related to age, SBP and signal quality (partial r given HR and sex).
Only summary statistics are written. Usage: python 48_aurora_sensitivity_paired.py <aurora_dir> <code_dir> <protocol>
"""
import sys, io, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample_poly
A, CODE, PROT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
src = open(f"{CODE}/ppg_features.py").read()
FEATS = {}
for w in [0.03, 0.09]:
    ns = {}; exec(src.replace("int(round(0.03 * fs))", f"int(round({w} * fs))"), ns); FEATS[w] = ns["beat_features"]
FS = 100.0
FILT = {"bp 0.5-10 Hz": butter(2, [0.5 / 50, 10 / 50], btype="band"), "bp 0.5-8 Hz": butter(2, [0.5 / 50, 8 / 50], btype="band"),
        "bp 0.5-15 Hz": butter(2, [0.5 / 50, 15 / 50], btype="band"), "lp 12 Hz": butter(4, 12 / 50, btype="low")}
def mm(b): return (b - b.min()) / (np.ptp(b) + 1e-9)
def r128(b): return mm(np.interp(np.linspace(0, len(b) - 1, 128), np.arange(len(b)), b))
z = zipfile.ZipFile(A / f"measurements_{PROT}.zip"); names = set(z.namelist())
m = pd.read_csv(A / f"measurements_{PROT}.tsv", sep="\t")
m = m[(m.phase == "initial") & m.measurement.str.startswith("Calibration start" if PROT == "auscultatory" else "Supine")]
base = pd.read_csv(A / "derived" / f"aurora_features{'' if PROT == 'auscultatory' else '_' + PROT}.csv").set_index("pid")
def beats(x):
    pk, _ = find_peaks(x, distance=int(0.33 * FS), prominence=0.3 * np.std(x))
    if len(pk) < 4: return []
    on = [int(np.argmin(x[a:b])) + a for a, b in zip(pk[:-1], pk[1:])]
    return [x[a:b] for a, b in zip(on[:-1], on[1:]) if 0.33 * FS <= b - a <= 1.5 * FS]
rows = []
for pid in sorted(m.pid.unique()):
    if pid not in base.index: continue
    raw = {"optical": [], "pressure": []}
    for _, r in m[m.pid == pid].iterrows():
        fn = f"measurements_{PROT}/{pid}/{pid}.initial.{r.measurement.replace(' ', '_')}.tsv"
        if fn not in names: continue
        d = pd.read_csv(io.BytesIO(z.read(fn)), sep="\t")
        if len(d) < 500 * 8 or d[["optical", "pressure"]].isna().mean().max() > 0.1: continue
        for c in raw:
            x = d[c].interpolate().bfill().ffill().values.astype(float); x = x - np.linspace(x[0], x[-1], len(x)); x = x - x.mean(); raw[c].append(resample_poly(x, 1, 5))
    out = dict(pid=pid)
    for fname, (bb, aa) in FILT.items():
        for c in raw:
            sg = base.loc[pid, "ppg_sign"] if c == "optical" else 1
            bl = [b for x in raw[c] for b in beats(sg * filtfilt(bb, aa, x))]
            if len(bl) < 10: continue
            rs = np.array([r128(b) for b in bl]); tm = np.median(rs, 0); good = np.where(np.array([np.corrcoef(r, tm)[0, 1] for r in rs]) >= 0.9)[0]
            if len(good) < 10: continue
            Lm = int(np.median([len(bl[j]) for j in good]))
            ens = np.mean([np.interp(np.linspace(0, 1, Lm), np.linspace(0, 1, len(bl[j])), mm(bl[j])) for j in good], 0)
            for w in ([0.03, 0.09] if fname == "bp 0.5-10 Hz" else [0.03]):
                try: f = FEATS[w](ens, FS)
                except Exception: continue
                for k in ["ct", "ctr", "k", "max_upslope", "b/a", "c/a"]: out[f"{fname}|{50 if w == 0.03 else 90} ms|{c}|{k}"] = f[k]
    rows.append(out)
V = pd.DataFrame(rows).set_index("pid").join(base[["age", "male", "sbp", "optical_hr", "pressure_hr", "q_optical", "q_pressure", "ppg_pressure_xcorr"]])
res = []
for col in [c for c in V.columns if "|" in c]:
    fl, dw, sig, k = col.split("|"); x = V[[col, "age"]].dropna()
    res.append(dict(protocol=PROT, filter=fl, deriv_window=dw, signal=sig, feature=k, n=len(x), r=np.corrcoef(x[col], x.age)[0, 1]))
pd.DataFrame(res).round(3).to_csv(A / "derived" / f"aurora_sensitivity_{PROT}.csv", index=False)
# paired optical - pressure
def pc(df, x, y, cov):
    d = df[[x, y] + cov].dropna(); Z = np.c_[np.ones(len(d)), d[cov].values] if cov else np.ones((len(d), 1))
    rx = d[x] - Z @ np.linalg.lstsq(Z, d[x], rcond=None)[0]; ry = d[y] - Z @ np.linalg.lstsq(Z, d[y], rcond=None)[0]; return np.corrcoef(rx, ry)[0, 1], len(d)
B = base[(base.optical_status == "ok") & (base.pressure_status == "ok")].copy(); B["hr"] = B[["optical_hr", "pressure_hr"]].mean(1); rng = np.random.default_rng(0); pr = []
for k in ["ct", "ctr", "k", "max_upslope"]:
    B[f"d_{k}"] = B[f"optical_{k}"] - B[f"pressure_{k}"]
    for y, cov in [("age", ["hr", "male"]), ("age", ["hr", "male", "q_optical", "ppg_pressure_xcorr"]), ("sbp", ["age", "hr", "male"]), ("q_optical", ["age", "hr", "male"]), ("ppg_pressure_xcorr", ["age", "hr", "male"])]:
        r, n = pc(B, f"d_{k}", y, cov); bs = [pc(B.iloc[rng.integers(0, len(B), len(B))], f"d_{k}", y, cov)[0] for _ in range(500)]
        pr.append(dict(protocol=PROT, feature=k, mean_optical=B[f"optical_{k}"].mean(), mean_pressure=B[f"pressure_{k}"].mean(), mean_diff=B[f"d_{k}"].mean(), sd_diff=B[f"d_{k}"].std(),
                       versus=y, adjusted_for="+".join(cov), partial_r=r, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), n=n))
pd.DataFrame(pr).round(4).to_csv(A / "derived" / f"aurora_paired_{PROT}.csv", index=False)
print(pd.DataFrame(res).pivot_table(index=["signal", "feature"], columns=["filter", "deriv_window"], values="r").round(2).to_string())
print(pd.DataFrame(pr)[["feature", "mean_diff", "versus", "partial_r", "lo", "hi", "n"]].round(3).to_string())
counts = dict(protocol=PROT, measurements_participants=int(m.pid.nunique()), optical_ok=int((base.optical_status == "ok").sum()), pressure_ok=int((base.pressure_status == "ok").sum()), both_ok=int(len(B)))
pd.DataFrame([counts]).to_csv(A / "derived" / f"aurora_counts_{PROT}.csv", index=False); print(counts)
