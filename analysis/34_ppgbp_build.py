"""PPG-BP (Liang et al. 2018; 219 adults aged 21-86, three 2.1-s finger-PPG segments at 1 kHz each): beat extraction
into the SAME formats used for MCD-rPPG, so every model and analysis can be applied unchanged.

  ppgbp_500.npz : published-model input format (500 Hz, min-max, zero-padded to 487), variants bp / lp, 8 beats per
                  participant (accepted beats cycled if fewer) + ensemble beat
  dl_ppgbp.npz  : deep-learning format of our transfer experiments (100 Hz, 0.5-10 Hz band-pass, 128 points + duration)
  ppgbp_features.csv : participant-level clinical data + features of the ensemble beat at 100 Hz (identical code to MCD-rPPG)
Beat QC: systolic peaks >= 0.33 s apart; onset = minimum in the 0.5 s before each peak; complete onset-to-onset beats of
0.33-1.5 s; beats correlating < 0.8 with the participant's median beat removed; participants need >= 1 accepted beat.
Usage: python 34_ppgbp_build.py <ppgbp_dir> <out_dir>
"""
import sys, os, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample_poly
from scipy.interpolate import CubicSpline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppg_features import beat_features

D, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
FS0 = 1000.0; L = 487
BB, AB = butter(2, [0.5 / 500, 10 / 500], btype="band"); BL, AL = butter(4, 12 / 500, btype="low")
def mm(b): return (b - b.min()) / (np.ptp(b) + 1e-9)
def to500(b1k):
    y = b1k[::2]; m = len(y)
    if m > L: y = np.interp(np.linspace(0, m - 1, L), np.arange(m), y)
    out = np.zeros(L, np.float32); out[:min(m, L)] = mm(y); return out, m > L
def r128(b): return mm(np.interp(np.linspace(0, len(b) - 1, 128), np.arange(len(b)), b))

meta = pd.read_excel(D / "Data File" / "PPG-BP dataset.xlsx", header=1)
meta.columns = ["num", "subject", "sex", "age", "height", "weight", "sbp", "dbp", "hr", "bmi", "htn", "diabetes", "infarction", "cerebrovascular"]
R = {"bp": [], "lp": []}; E = {"bp": [], "lp": []}; keep, rows = [], []; DX, DD, DR = [], [], []; ncomp = 0; nbeat = 0
rng = np.random.default_rng(0)
for _, s in meta.iterrows():
    beats = {"bp": [], "lp": []}
    for seg in sorted(glob.glob(str(D / "Data File" / "0_subject" / f"{int(s.subject)}_*.txt"))):
        x = np.loadtxt(seg).astype(float)
        if len(x) < 1000 or np.ptp(x) == 0: continue
        xb = filtfilt(BB, AB, x, padtype="even", padlen=999); xl = filtfilt(BL, AL, x, padtype="even")
        pk, _ = find_peaks(xb, distance=int(0.33 * FS0), prominence=0.3 * np.ptp(xb))
        on = []
        for p in pk:
            a = max(0, p - int(0.5 * FS0)); on.append(a + int(np.argmin(xb[a:p + 1])))
        for a, b in zip(on[:-1], on[1:]):
            if 0.33 * FS0 <= b - a <= 1.5 * FS0 and a > 0:
                beats["bp"].append(xb[a:b])
                yl = xl[a:b + 1]; yl = yl - np.linspace(yl[0], yl[-1], len(yl)); beats["lp"].append(yl[:-1])
    if not beats["bp"]: continue
    tm = np.median([r128(b) for b in beats["bp"]], 0)
    ok = [i for i, b in enumerate(beats["bp"]) if np.corrcoef(r128(b), tm)[0, 1] >= 0.8]
    if not ok: continue
    keep.append(int(s.subject)); nbeat += len(ok)
    idx = [ok[i % len(ok)] for i in range(8)]
    for var in ["bp", "lp"]:
        rr = []
        for i in idx:
            y, c = to500(beats[var][i]); rr.append(y); ncomp += int(c and var == "bp")
        R[var].append(np.array(rr, np.float16))
        Lm = int(np.median([len(beats[var][i]) for i in ok]))
        ens = np.mean([np.interp(np.linspace(0, 1, Lm), np.linspace(0, 1, len(beats[var][i])), mm(beats[var][i])) for i in ok], 0)
        E[var].append(to500(ens)[0].astype(np.float16))
    # deep-learning format and 100 Hz features (identical to the MCD-rPPG pipeline: 100 Hz, band-pass beats)
    b100 = [resample_poly(beats["bp"][i], 1, 10) for i in ok]
    ri = len(keep) - 1
    for b in b100: DX.append(r128(b).astype(np.float32)); DD.append(len(b) / 100.0); DR.append(ri)
    Lm = int(np.median([len(b) for b in b100])); ens100 = np.mean([np.interp(np.linspace(0, 1, Lm), np.linspace(0, 1, len(b)), mm(b)) for b in b100], 0)
    f = beat_features(ens100, 100.0, height_m=s.height / 100)
    rows.append(dict(subject=int(s.subject), n_beats=len(ok), age=s.age, sex=int(s.sex == "Male"), height=s.height, weight=s.weight, bmi=s.bmi,
                     sbp=s.sbp, dbp=s.dbp, hr=s.hr, htn=s.htn, diabetes=int(pd.notna(s.diabetes) and str(s.diabetes).strip() != ""),
                     cvd=int(pd.notna(s.infarction) or pd.notna(s.cerebrovascular)), hr_ppg=60 * 100.0 / Lm, **f))
F = pd.DataFrame(rows)
F.to_csv(O / "ppgbp_features.csv", index=False)
ages = F.age.values.astype(np.float32)
np.savez_compressed(O / "ppgbp_500.npz", bp_x=np.array(R["bp"]), lp_x=np.array(R["lp"]), bp_ens=np.array(E["bp"]), lp_ens=np.array(E["lp"]),
                    rec_subject=F.subject.values.astype(np.int32), rec_age=ages, rec_after=np.zeros(len(F), np.int8))
np.savez_compressed(O / "dl_ppgbp.npz", real_x=np.array(DX, np.float32), real_dur=np.array(DD, np.float32), real_rec=np.array(DR, np.int32),
                    rec_age=ages, rec_subject=F.subject.values.astype(np.int32))
print(f"PPG-BP: {len(F)} of {len(meta)} participants, {nbeat} accepted beats (median {int(F.n_beats.median())} per participant), "
      f"compressed to L: {ncomp}; age {F.age.min()}-{F.age.max()}")
