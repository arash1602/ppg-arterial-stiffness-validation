"""VitalDB (Lee et al. 2022; open, PhysioNet): awake pre-induction finger PPG of adult surgical patients.

Selection: adults (>= 18 y; '>89' coded 90), general anaesthesia, >= 60 s of recording before anaesthesia start
(anestart - casestart). Window: from casestart + 5 s to anestart - 5 s (at most the last 120 s before induction).
Signal: SNUADC/PLETH (500 Hz). Processing identical to MCD-rPPG: 100 Hz, 0.5-10 Hz band-pass, onset-to-onset beats of
0.33-1.5 s, template correlation >= 0.9, >= 10 accepted beats. Non-invasive SBP/DBP: first Solar8000 NIBP value
within the window or the 10 min before induction (else missing).
Outputs (same formats as the other cohorts): vitaldb_features.csv, dl_vitaldb.npz, vitaldb_500.npz.
Each .vital file is deleted after extraction.
Usage: python 36_vitaldb_build.py <vitaldb_dir> <out_dir> [n_workers]
"""
import sys, os, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppg_features import beat_features
import vitaldb

V, O = Path(sys.argv[1]), Path(sys.argv[2]); NW = int(sys.argv[3]) if len(sys.argv) > 3 else 4
FS = 100.0; L = 487
B, A = butter(2, [0.5 / 50, 10 / 50], btype="band")
B5, A5 = butter(2, [0.5 / 250, 10 / 250], btype="band"); BL5, AL5 = butter(4, 12 / 250, btype="low")
def mm(b): return (b - b.min()) / (np.ptp(b) + 1e-9)
def r128(b): return mm(np.interp(np.linspace(0, len(b) - 1, 128), np.arange(len(b)), b))
def pad500(y):
    m = len(y)
    if m > L: y = np.interp(np.linspace(0, m - 1, L), np.arange(m), y)
    out = np.zeros(L, np.float32); out[:min(m, L)] = mm(y); return out

c = pd.read_csv(V / "clinical_data.csv"); c["age_n"] = pd.to_numeric(c.age, errors="coerce").fillna(90)
sel = c[(c.age_n >= 18) & (c.anestart - c.casestart >= 60) & (c.ane_type == "General")].copy()
print("selected cases", len(sel), flush=True)

def process(row):
    cid = int(row.caseid); f = V / f"{cid:04d}.vital"
    try:
        if not f.exists():
            subprocess.run(["curl", "-sS", "-L", "-m", "600", "-o", str(f), f"https://physionet.org/files/vitaldb/1.0.0/vital_files/{cid:04d}.vital"], check=True)
        vf = vitaldb.VitalFile(str(f), ["SNUADC/PLETH", "Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP"])
        pl = vf.to_numpy(["SNUADC/PLETH"], 1 / 500.0)[:, 0]
        nb = vf.to_numpy(["Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP"], 1.0)
    except Exception as e:
        return dict(caseid=cid, status=f"read error {e!r}"[:80])
    finally:
        if f.exists(): f.unlink()
    t0 = max(row.casestart + 5, row.anestart - 125); t1 = row.anestart - 5
    x5 = pl[int(t0 * 500): int(t1 * 500)]
    x5 = pd.Series(x5).interpolate(limit=50).bfill().ffill().values if np.isfinite(x5).any() else x5
    if len(x5) < 500 * 30 or not np.isfinite(x5).all() or np.ptp(x5) == 0: return dict(caseid=cid, status="no usable PPG")
    s = nb[max(0, int(row.anestart - 600)): int(t1)]; sbp = dbp = np.nan
    if len(s):
        ok = np.isfinite(s[:, 0]) & (s[:, 0] > 50)
        if ok.any(): sbp, dbp = s[ok][0, 0], s[ok][0, 1]
    x = filtfilt(B, A, resample_poly(x5, 1, 5))
    pk, _ = find_peaks(x, distance=int(0.33 * FS), prominence=0.3 * np.std(x))
    if len(pk) < 12: return dict(caseid=cid, status="few peaks")
    on = [int(np.argmin(x[a:b])) + a for a, b in zip(pk[:-1], pk[1:])]
    seg = [(a, b) for a, b in zip(on[:-1], on[1:]) if 0.33 * FS <= b - a <= 1.5 * FS]
    if len(seg) < 10: return dict(caseid=cid, status="few beats")
    rs = np.array([r128(x[a:b]) for a, b in seg]); tm = np.median(rs, 0)
    cc = np.array([np.corrcoef(r, tm)[0, 1] for r in rs]); good = np.where(cc >= 0.9)[0]
    if len(good) < 10: return dict(caseid=cid, status="beat QC")
    rng = np.random.default_rng(cid); pick32 = rng.choice(good, min(32, len(good)), replace=False); pick8 = rng.choice(good, 8, replace=len(good) < 8)
    xb5 = filtfilt(B5, A5, x5); xl5 = filtfilt(BL5, AL5, x5)
    def b500(sig, a, b, lp):
        y = sig[5 * a: 5 * b + 1].astype(float)
        if lp: y = y - np.linspace(y[0], y[-1], len(y))
        return y[:-1]
    Lm = int(np.median([seg[j][1] - seg[j][0] for j in good]))
    ens = np.mean([np.interp(np.linspace(0, 1, Lm), np.linspace(0, 1, seg[j][1] - seg[j][0]), mm(x[seg[j][0]:seg[j][1]])) for j in good], 0)
    f = beat_features(ens, FS, height_m=row.height / 100 if row.height > 0 else None)
    out = dict(caseid=cid, status="ok", n_beats=len(good), age=float(row.age_n), sex=int(row.sex == "M"), height=row.height, weight=row.weight, bmi=row.bmi,
               htn=int(row.preop_htn), dm=int(row.preop_dm), asa=row.asa, sbp=sbp, dbp=dbp, hr_ppg=60 * FS / Lm, awake_s=float(row.anestart - row.casestart), **f)
    out["_dl"] = (np.array([r128(x[seg[j][0]:seg[j][1]]) for j in pick32], np.float32), np.array([(seg[j][1] - seg[j][0]) / FS for j in pick32], np.float32))
    out["_500"] = {"bp": np.array([pad500(b500(xb5, *seg[j], False)) for j in pick8], np.float16), "lp": np.array([pad500(b500(xl5, *seg[j], True)) for j in pick8], np.float16)}
    Lm5 = 5 * Lm
    for v, sig, lp in [("bp", xb5, False), ("lp", xl5, True)]:
        e = np.mean([np.interp(np.linspace(0, 1, Lm5), np.linspace(0, 1, 5 * (seg[j][1] - seg[j][0])), mm(b500(sig, *seg[j], lp))) for j in good], 0)
        out[f"_ens_{v}"] = pad500(e).astype(np.float16)
    return out

with ThreadPoolExecutor(NW) as ex:
    res = []
    for i, r in enumerate(ex.map(process, [r for _, r in sel.iterrows()])):
        res.append(r)
        if i % 25 == 0: print(i, r.get("caseid"), r.get("status"), flush=True)
ok = [r for r in res if r.get("status") == "ok"]
print("usable", len(ok), "of", len(res), pd.Series([r["status"] for r in res]).value_counts().to_dict(), flush=True)
F = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in ok]); F.to_csv(O / "vitaldb_features.csv", index=False)
pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in res if r.get("status") != "ok"]).to_csv(O / "vitaldb_excluded.csv", index=False)
DX, DD, DR = [], [], []
for i, r in enumerate(ok):
    X, Dd = r["_dl"]; DX.append(X); DD.append(Dd); DR.append(np.full(len(X), i, np.int32))
np.savez_compressed(O / "dl_vitaldb.npz", real_x=np.concatenate(DX), real_dur=np.concatenate(DD), real_rec=np.concatenate(DR),
                    rec_age=F.age.values.astype(np.float32), rec_subject=F.caseid.values.astype(np.int32))
np.savez_compressed(O / "vitaldb_500.npz", bp_x=np.array([r["_500"]["bp"] for r in ok]), lp_x=np.array([r["_500"]["lp"] for r in ok]),
                    bp_ens=np.array([r["_ens_bp"] for r in ok]), lp_ens=np.array([r["_ens_lp"] for r in ok]),
                    rec_subject=F.caseid.values.astype(np.int32), rec_age=F.age.values.astype(np.float32), rec_after=np.zeros(len(F), np.int8))
print("done", len(F))
