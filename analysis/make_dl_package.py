"""Build the beat-level dataset for the deep-learning experiments .
Real: MCD-rPPG raw 100 Hz finger PPG -> up to 32 quality-checked beats per recording.
Sim : PWDB digital PPG -> 100 Hz, 30 dB SNR, 8 noise realisations per virtual subject.
Every beat: onset-to-onset, min-max normalised, resampled to 128 points; beat duration kept separately.
Subject-grouped 5-fold assignment for MCD is fixed here (seed 0) so all models share folds.
Usage: python make_dl_package.py <mcd_dir> <pwdb_dir> <out_npz>
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample_poly

M, P, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FS, L, NB = 100.0, 128, 32
rng = np.random.default_rng(0)
B, A = butter(2, [0.5 / 50, 10 / 50], btype="band")

def norm_resample(b):
    r = np.interp(np.linspace(0, len(b) - 1, L), np.arange(len(b)), b)
    return (r - r.min()) / (np.ptp(r) + 1e-9)

# ---------------- real
db = pd.read_csv(M / "db.csv"); lab = db.groupby(["patient_id", "step"]).first()
rx, rdur, rrec = [], [], []; recs = []
for f in sorted(glob.glob(str(M / "ppg" / "*.PW"))):
    sid, step = Path(f).stem.split("_")
    v = pd.read_csv(f, sep=r"\s{2,}", header=None, engine="python", usecols=[0]).iloc[:, 0].values.astype(float)
    x = filtfilt(B, A, -v)
    pk, _ = find_peaks(x, distance=int(0.33 * FS), prominence=0.3 * np.std(x))
    if len(pk) < 20: continue
    on = [int(np.argmin(x[a:b])) + a for a, b in zip(pk[:-1], pk[1:])]
    beats = [x[a:b] for a, b in zip(on[:-1], on[1:]) if 0.33 * FS <= b - a <= 1.5 * FS]
    if len(beats) < 20: continue
    rs = np.array([norm_resample(b) for b in beats]); tmpl = np.median(rs, 0)
    cc = np.array([np.corrcoef(r, tmpl)[0, 1] for r in rs]); good = np.where(cc > 0.9)[0]
    if len(good) < 30: continue
    pick = rng.choice(good, NB, replace=False)
    ri = len(recs)
    lb = lab.loc[(int(sid), step)]
    recs.append(dict(subject=int(sid), step=step, age=float(lb.age), sex=int(lb.sex == "M"), rigidity=float(lb.rigidity)))
    for j in pick:
        rx.append(rs[j]); rdur.append(len(beats[j]) / FS); rrec.append(ri)
recs = pd.DataFrame(recs)
subs = np.array(sorted(recs.subject.unique())); perm = rng.permutation(len(subs))
fold_of = {s: i % 5 for s, i in zip(subs[perm], range(len(subs)))}
recs["fold"] = recs.subject.map(fold_of)
print("real recordings", len(recs), "beats", len(rx))

# ---------------- sim
hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
dig = pd.read_csv(P / "csv" / "PWs_Digital_PPG.csv"); dig.columns = [c.strip() for c in dig.columns]; dig = dig.set_index("Subject Number")
BL, AL = butter(4, 12 / 250, btype="low")
sx, sdur, sage, spwv, ssub = [], [], [], [], []
for s in dig.index:
    b0 = dig.loc[s].values.astype(float); b0 = b0[~np.isnan(b0)]; n0 = len(b0)
    for k in range(8):
        sig = b0 - b0.mean(); b = b0 + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** 3), n0)
        b = filtfilt(BL, AL, np.r_[b, b, b])[n0:2 * n0]
        b = resample_poly(np.r_[b, b, b], 1, 5); m = len(b) // 3; b = b[m:2 * m]
        sx.append(norm_resample(b)); sdur.append(len(b) / FS)
        sage.append(hp.loc[s, "age [years]"]); spwv.append(hp.loc[s, "PWV_cf [m/s]"]); ssub.append(s)
print("sim beats", len(sx))

np.savez_compressed(OUT,
    real_x=np.array(rx, np.float32), real_dur=np.array(rdur, np.float32), real_rec=np.array(rrec, np.int32),
    rec_subject=recs.subject.values.astype(np.int32), rec_age=recs.age.values.astype(np.float32),
    rec_fold=recs.fold.values.astype(np.int32), rec_after=(recs.step == "after").values.astype(np.int8),
    rec_rigidity=recs.rigidity.values.astype(np.float32),
    sim_x=np.array(sx, np.float32), sim_dur=np.array(sdur, np.float32), sim_age=np.array(sage, np.float32),
    sim_pwv=np.array(spwv, np.float32), sim_subject=np.array(ssub, np.int32))
print("saved", OUT)
