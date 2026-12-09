"""Aurora-BP (Mieloszyk et al., IEEE JBHI 2022), stand-alone analysis run where the Aurora-BP data are held (data-use agreement: no
joining with other data). Supine rest measurements of the auscultatory protocol ('Calibration start 1-3', after 10 min
supine rest): wrist green-light PPG ('optical', 250 Hz native) and radial tonometry ('pressure', 200 Hz native), both on
a 500 Hz timebase. Each signal is processed exactly like the finger-PPG cohorts: 100 Hz, 0.5-10 Hz band-pass,
onset-to-onset beats 0.33-1.5 s, template correlation >= 0.9 (beats pooled over the three recordings), ensemble beat,
identical feature code (ppg_features.beat_features). PPG polarity: the sign whose band-passed signal correlates positively
with the pressure waveform (lag 0-0.3 s). Only participant-level derived features are written.
Usage: python 45_aurora_features.py <aurora_dir> <code_dir> <out_csv> [start] [stop] [protocol]
protocol: auscultatory (supine "Calibration start 1-3", default) or oscillometric (supine "Supine 1-2"; replication set)
"""
import sys, io, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample_poly
A, CODE, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
start = int(sys.argv[4]) if len(sys.argv) > 4 else 0; stop = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 6
sys.path.insert(0, CODE); from ppg_features import beat_features
FS = 100.0; B, Aa = butter(2, [0.5 / 50, 10 / 50], btype="band")
def mm(b): return (b - b.min()) / (np.ptp(b) + 1e-9)
def r128(b): return mm(np.interp(np.linspace(0, len(b) - 1, 128), np.arange(len(b)), b))
PROT = sys.argv[6] if len(sys.argv) > 6 else "auscultatory"
z = zipfile.ZipFile(A / f"measurements_{PROT}.zip"); names = set(z.namelist())
m = pd.read_csv(A / f"measurements_{PROT}.tsv", sep="\t")
m = m[(m.phase == "initial") & m.measurement.str.startswith("Calibration start" if PROT == "auscultatory" else "Supine")]
P = pd.read_csv(A / "participants.tsv", sep="\t").set_index("pid")
def beats(x):
    pk, _ = find_peaks(x, distance=int(0.33 * FS), prominence=0.3 * np.std(x))
    if len(pk) < 4: return []
    on = [int(np.argmin(x[a:b])) + a for a, b in zip(pk[:-1], pk[1:])]
    return [x[a:b] for a, b in zip(on[:-1], on[1:]) if 0.33 * FS <= b - a <= 1.5 * FS]
rows = []
pids = sorted(m.pid.unique())[start:stop]
for pid in pids:
    g = m[m.pid == pid]; sig = {"optical": [], "pressure": []}; sbp = g.sbp.mean(); dbp = g.dbp.mean()
    for _, r in g.iterrows():
        fn = f"measurements_{PROT}/{pid}/{pid}.initial.{r.measurement.replace(' ', '_')}.tsv"
        if fn not in names: continue
        d = pd.read_csv(io.BytesIO(z.read(fn)), sep="\t")
        if len(d) < 500 * 8 or d[["optical", "pressure"]].isna().mean().max() > 0.1: continue
        for c in sig:
            x = d[c].interpolate().bfill().ffill().values.astype(float); x = x - np.linspace(x[0], x[-1], len(x)); x = x - x.mean()   # remove offset before resampling (edge transients)
            sig[c].append(filtfilt(B, Aa, resample_poly(x, 1, 5)))
    if not sig["pressure"]: continue
    p_all = np.concatenate(sig["pressure"]); o_all = np.concatenate(sig["optical"])
    L = int(0.3 * FS); a_ = (o_all - o_all.mean()) / o_all.std(); b_ = (p_all - p_all.mean()) / p_all.std()
    xc = np.array([np.mean(a_[max(0, -k): len(a_) - max(0, k)] * b_[max(0, k): len(b_) - max(0, -k)]) for k in range(-L, L + 1)])
    sgn = 1 if xc[np.argmax(np.abs(xc))] > 0 else -1; xcmax = float(np.max(np.abs(xc)))
    out = dict(pid=pid, age=P.loc[pid, "age"], male=int(P.loc[pid, "gender"] == "M"), height_m=P.loc[pid, "height"] * 0.0254, bmi=703 * P.loc[pid, "weight"] / P.loc[pid, "height"] ** 2,
               htn=int(P.loc[pid, "high_blood_pressure"] == 1), cvd_meds=int(P.loc[pid, "cvd_meds"] == 1), sbp=sbp, dbp=dbp, ppg_sign=sgn, ppg_pressure_xcorr=xcmax,
               q_optical=g.optical_quality.mean(), q_pressure=g.pressure_quality.mean())
    for c, xs in [("optical", [sgn * x for x in sig["optical"]]), ("pressure", sig["pressure"])]:
        bl = [b for x in xs for b in beats(x)]
        if len(bl) < 10: out[f"{c}_status"] = "few beats"; continue
        rs = np.array([r128(b) for b in bl]); tm = np.median(rs, 0); cc_ = np.array([np.corrcoef(r, tm)[0, 1] for r in rs]); good = np.where(cc_ >= 0.9)[0]
        if len(good) < 10: out[f"{c}_status"] = "beat QC"; continue
        Lm = int(np.median([len(bl[j]) for j in good]))
        ens = np.mean([np.interp(np.linspace(0, 1, Lm), np.linspace(0, 1, len(bl[j])), mm(bl[j])) for j in good], 0)
        try: f = beat_features(ens, FS)
        except Exception: out[f"{c}_status"] = "features"; continue
        out[f"{c}_status"] = "ok"; out[f"{c}_n_beats"] = len(good); out[f"{c}_hr"] = 60 * FS / Lm
        out.update({f"{c}_{k}": v for k, v in f.items()})
    rows.append(out)
df = pd.DataFrame(rows)
if OUT.exists() and start > 0: df = pd.concat([pd.read_csv(OUT), df])
df.to_csv(OUT, index=False); print("participants", len(df), "this chunk", len(rows), pd.Series([r.get("optical_status") for r in rows]).value_counts().to_dict(), pd.Series([r.get("pressure_status") for r in rows]).value_counts().to_dict())
