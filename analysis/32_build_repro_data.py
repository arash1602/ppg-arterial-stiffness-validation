"""Data packages for the faithful reproduction of the published PWDB models (Study B) and for the
domain-randomisation experiment (Study C).

pwdb_500.npz   : PWDB digital and radial PPG beats exactly as distributed (500 Hz, one cycle), min-max 0-1,
                 post-zero-padded to the longest beat (L = 487), with length, age, cfPWV, subject.
real_500.npz   : MCD-rPPG recordings in the SAME order as dl_real.npz (same QC), 8 accepted single beats + the
                 ensemble beat per recording, converted to the published models' input format: up-sampled
                 100 -> 500 Hz (cubic spline), min-max 0-1, zero-padded to L (beats longer than L are time-compressed
                 to L; the fraction is reported). Two preprocessing variants:
                   bp : 0.5-10 Hz band-pass (our real-data pipeline)
                   lp : 12 Hz low-pass only + linear detrend per beat (closest to the clean PWDB beats)
dl_sim_dr.npz  : domain-randomised simulated beats in the deep-learning format (128 points + duration), 12 per subject.
Usage: python 32_build_repro_data.py <pwdb_dir> <mcd_dir> <out_dir>
"""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample_poly
from scipy.interpolate import CubicSpline

P, M, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); O.mkdir(parents=True, exist_ok=True)
FS = 100.0; L = 487
B, A = butter(2, [0.5 / 50, 10 / 50], btype="band")
BL, AL = butter(4, 12 / 50, btype="low")

def mm(b): return (b - b.min()) / (np.ptp(b) + 1e-9)
def pad(b):
    out = np.zeros(L, np.float32); out[:len(b)] = b; return out
def to500(b):
    n = len(b); t = np.arange(n); f = CubicSpline(t, b)
    m = 5 * (n - 1) + 1; y = f(np.linspace(0, n - 1, m))
    comp = m > L
    if comp: y = np.interp(np.linspace(0, m - 1, L), np.arange(m), y)
    return pad(mm(y)), comp, min(m, L)

# ---------------------------------------------------------------- PWDB
hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
out = {}
for site in ["Digital", "Radial"]:
    d = pd.read_csv(P / "csv" / f"PWs_{site}_PPG.csv"); d.columns = [c.strip() for c in d.columns]; d = d.set_index("Subject Number")
    X, N = [], []
    for s in d.index:
        b = d.loc[s].values.astype(float); b = b[~np.isnan(b)]; X.append(pad(mm(b))); N.append(len(b))
    out[f"{site.lower()}_x"] = np.array(X, np.float32); out[f"{site.lower()}_len"] = np.array(N, np.int32)
    idx = d.index
out["age"] = hp.loc[idx, "age [years]"].values.astype(np.float32); out["pwv"] = hp.loc[idx, "PWV_cf [m/s]"].values.astype(np.float32)
out["height"] = hp.loc[idx, "height [m]"].values.astype(np.float32) if "height [m]" in hp.columns else np.full(len(idx), np.nan, np.float32)
out["subject"] = np.array(idx, np.int32)
np.savez_compressed(O / "pwdb_500.npz", **out); print("pwdb_500", {k: v.shape for k, v in out.items()})

# ---------------------------------------------------------------- MCD-rPPG (same order and QC as make_dl_package.py)
rng = np.random.default_rng(0); NB = 8
db = pd.read_csv(M / "db.csv"); lab = db.groupby(["patient_id", "step"]).first()
R = {v: [] for v in ["bp", "lp"]}; E = {v: [] for v in ["bp", "lp"]}; recs = []; ncomp = 0; nb = 0; lens = []
def norm_resample(b, n=128):
    r = np.interp(np.linspace(0, len(b) - 1, n), np.arange(len(b)), b); return mm(r)
for f in sorted(glob.glob(str(M / "ppg" / "*.PW"))):
    sid, step = Path(f).stem.split("_")
    v = pd.read_csv(f, sep=r"\s{2,}", header=None, engine="python", usecols=[0]).iloc[:, 0].values.astype(float)
    x = filtfilt(B, A, -v); xl = filtfilt(BL, AL, -v)
    pk, _ = find_peaks(x, distance=int(0.33 * FS), prominence=0.3 * np.std(x))
    if len(pk) < 20: continue
    on = [int(np.argmin(x[a:b])) + a for a, b in zip(pk[:-1], pk[1:])]
    seg = [(a, b) for a, b in zip(on[:-1], on[1:]) if 0.33 * FS <= b - a <= 1.5 * FS]
    if len(seg) < 20: continue
    rs = np.array([norm_resample(x[a:b]) for a, b in seg]); tmpl = np.median(rs, 0)
    cc = np.array([np.corrcoef(r, tmpl)[0, 1] for r in rs]); good = np.where(cc > 0.9)[0]
    if len(good) < 30: continue
    pick = rng.choice(good, NB, replace=False)
    lb = lab.loc[(int(sid), step)]
    recs.append(dict(subject=int(sid), step=step, age=float(lb.age)))
    Lm = int(np.median([seg[j][1] - seg[j][0] for j in good]))
    for var, sig in [("bp", x), ("lp", xl)]:
        def beat(a, b):
            y = sig[a:b + 1].astype(float)
            if var == "lp": y = y - np.linspace(y[0], y[-1], len(y))   # remove baseline drift across the cycle
            return y[:-1] if len(y) > 1 else y
        rows = []
        for j in pick:
            y, c, n = to500(beat(*seg[j])); rows.append(y)
            if var == "bp": ncomp += int(c); nb += 1; lens.append(n)
        R[var].append(np.array(rows, np.float16))
        ens = np.mean([np.interp(np.linspace(0, 1, Lm), np.linspace(0, 1, seg[j][1] - seg[j][0]), mm(beat(*seg[j]))) for j in good], 0)
        E[var].append(to500(ens)[0].astype(np.float16))
recs = pd.DataFrame(recs)
np.savez_compressed(O / "real_500.npz", bp_x=np.array(R["bp"]), lp_x=np.array(R["lp"]), bp_ens=np.array(E["bp"]), lp_ens=np.array(E["lp"]),
                    rec_subject=recs.subject.values.astype(np.int32), rec_age=recs.age.values.astype(np.float32),
                    rec_after=(recs.step == "after").values.astype(np.int8))
print("real_500 recordings", len(recs), "beats compressed to L:", ncomp, "of", nb, f"({100 * ncomp / nb:.1f}%)")

# ---------------------------------------------------------------- domain-randomised simulated beats (Study C)
dig = pd.read_csv(P / "csv" / "PWs_Digital_PPG.csv"); dig.columns = [c.strip() for c in dig.columns]; dig = dig.set_index("Subject Number")
rng = np.random.default_rng(11); K = 12; NC = 12
def dr_beat(b0):
    """One randomised realisation: the beat is repeated, distorted the way a real finger sensor and acquisition chain
    might distort it, and then processed EXACTLY like the real MCD-rPPG signal (0.5-10 Hz band-pass, onset re-detection)."""
    n0 = len(b0)
    warp = rng.uniform(-0.08, 0.08)                                   # systolic/diastolic time-warp (morphology variability)
    t = np.linspace(0, 1, n0); tw = np.clip(t + warp * np.sin(np.pi * t) * (1 - t), 0, 1)
    b = np.interp(tw, t, b0)
    x = np.tile(b, NC)
    x = x * (1 + rng.normal(0, 0.03, NC).repeat(n0))                   # beat-to-beat amplitude variability
    fc = rng.uniform(4, 15); o = int(rng.integers(1, 5))              # tissue / sensor low-pass
    bb, aa = butter(o, fc / 250, btype="low"); x = filtfilt(bb, aa, x)
    x = mm(x); g = rng.uniform(0.7, 1.4); x = x ** g                   # optical non-linearity
    T = np.arange(len(x)) / 500.0
    x = x + rng.uniform(0, 0.3) * np.sin(2 * np.pi * rng.uniform(0.05, 0.4) * T + rng.uniform(0, 6.3))   # baseline wander
    x = resample_poly(x, 1, 5)                                        # 500 -> 100 Hz
    sig = x - x.mean(); x = x + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** (rng.uniform(15, 40) / 10)), len(x))
    gain = rng.uniform(20, 120); x = np.round(x * gain) / gain        # 8-bit-like quantisation at random gain
    x = filtfilt(B, A, x)                                             # identical band-pass to the real signal
    Lb = len(x) // NC; mid = x[5 * Lb: 7 * Lb]; on = int(np.argmin(mid[:Lb]))
    return x[5 * Lb + on: 6 * Lb + on]
X, D, AG, PW, SU = [], [], [], [], []
for s in dig.index:
    b0 = dig.loc[s].values.astype(float); b0 = b0[~np.isnan(b0)]
    for k in range(K):
        b = dr_beat(b0); X.append(norm_resample(b).astype(np.float16)); D.append(len(b) / FS)
        AG.append(hp.loc[s, "age [years]"]); PW.append(hp.loc[s, "PWV_cf [m/s]"]); SU.append(s)
np.savez_compressed(O / "dl_sim_dr.npz", sim_x=np.array(X), sim_dur=np.array(D, np.float32), sim_age=np.array(AG, np.float32),
                    sim_pwv=np.array(PW, np.float32), sim_subject=np.array(SU, np.int32))
print("dl_sim_dr", len(X))
