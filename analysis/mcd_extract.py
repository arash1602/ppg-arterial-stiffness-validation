"""MCD-rPPG: read raw 100 Hz finger PPG (.PW), segment beats, quality-control, ensemble-average,
extract features. Writes one row per subject-state + the average beats.

.PW format (reverse-engineered): ASCII, one line per sample: "<int 0-255>   <host timestamp>".
Exactly 100 samples/s over ~180 s; timestamps are packet arrival times (bursty), so samples are
treated as uniformly spaced at 100 Hz. Values are light intensity (inverted PPG): we negate them.

Usage: python mcd_extract.py <mcd_dir> <out_dir>
"""
import sys, glob, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppg_features import beat_features

M, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
FS = 100.0
B, A = butter(2, [0.5 / 50, 10 / 50], btype="band")

db = pd.read_csv(M / "db.csv")
lab = db.groupby(["patient_id", "step"]).first().reset_index()

def read_pw(f):
    v = pd.read_csv(f, sep=r"\s{2,}", header=None, engine="python", usecols=[0]).iloc[:, 0].values.astype(float)
    return v

def process(v):
    sat = float(np.mean((v <= 0) | (v >= 255)))
    x = filtfilt(B, A, -v)
    pk, _ = find_peaks(x, distance=int(0.33 * FS), prominence=0.3 * np.std(x))
    if len(pk) < 20: return None, dict(sat=sat, n_beats=len(pk), n_good=0)
    on = [int(np.argmin(x[p0:p1])) + p0 for p0, p1 in zip(pk[:-1], pk[1:])]
    beats = [x[a:b] for a, b in zip(on[:-1], on[1:]) if 0.33 * FS <= b - a <= 1.5 * FS]
    if len(beats) < 20: return None, dict(sat=sat, n_beats=len(beats), n_good=0)
    L = int(np.median([len(b) for b in beats]))
    rs = np.array([np.interp(np.linspace(0, len(b) - 1, L), np.arange(len(b)), b) for b in beats])
    rs = (rs - rs.min(1, keepdims=True)) / (np.ptp(rs, 1, keepdims=True) + 1e-9)
    tmpl = np.median(rs, 0)
    cc = np.array([np.corrcoef(r, tmpl)[0, 1] for r in rs])
    good = rs[cc > 0.9]
    q = dict(sat=sat, n_beats=len(beats), n_good=int(len(good)), med_corr=float(np.median(cc)),
             amp_counts=float(np.median([np.ptp(b) for b in beats])), beat_len=L)
    if len(good) < 30: return None, q
    return good.mean(0), q

rows, avg = [], {}
for f in sorted(glob.glob(str(M / "ppg" / "*.PW"))):
    sid, step = Path(f).stem.split("_")
    v = read_pw(f)
    beat, q = process(v)
    r = dict(subject=int(sid), step=step, **q)
    L = lab[(lab.patient_id == int(sid)) & (lab.step == step)]
    if len(L):
        L = L.iloc[0]
        r.update(age=L.age, sex=1 if L.sex == "M" else 0, bmi=L.bmi, height=L.height, sbp=L.upper_ap, dbp=L.lower_ap,
                 rigidity=L.rigidity, pulse=L.pulse)
    if beat is not None:
        r.update(beat_features(beat, FS, height_m=r.get("height", np.nan) / 100 if "height" in r else None))
        r["hr_ppg"] = 60 * FS / q["beat_len"]
        avg[f"{sid}_{step}"] = beat
    rows.append(r)

df = pd.DataFrame(rows); df.to_csv(O / "mcd_features.csv", index=False)
np.savez_compressed(O / "mcd_avg_beats.npz", **avg)
print(df.describe().T[["count", "mean", "std", "min", "max"]].round(3).to_string())
print("usable recordings", int(df.ct.notna().sum()), "of", len(df), "; subjects with both states",
      int(df[df.ct.notna()].groupby("subject").size().eq(2).sum()))
