"""Leave-one-out ablation of the domain-randomised (DR) simulated source: six variants of dl_sim_dr.npz, each with one
randomisation step switched off (identical code and ranges to 32_build_repro_data.py otherwise).
Steps: warp (time-warp + beat amplitude variability), lowpass (tissue/sensor low-pass), nonlin (optical non-linearity),
wander (baseline wander), noise (SNR 15-40 dB -> fixed 30 dB), quant (quantisation).
Output: dl_sim_dr_no_<step>.npz (same format as dl_sim_dr.npz).  Usage: python 40_build_dr_ablation.py <pwdb_dir> <out_dir> [step ...]
"""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, resample_poly
P, O = Path(sys.argv[1]), Path(sys.argv[2]); STEPS = sys.argv[3:] or ["warp", "lowpass", "nonlin", "wander", "noise", "quant"]
FS = 100.0; K = 12; NC = 12
B, A = butter(2, [0.5 / 50, 10 / 50], btype="band")
def mm(b): return (b - b.min()) / (np.ptp(b) + 1e-9)
def norm_resample(b, n=128): return mm(np.interp(np.linspace(0, len(b) - 1, n), np.arange(len(b)), b))
hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
dig = pd.read_csv(P / "csv" / "PWs_Digital_PPG.csv"); dig.columns = [c.strip() for c in dig.columns]; dig = dig.set_index("Subject Number")

def dr_beat(b0, rng, off):
    n0 = len(b0); b = b0
    if off != "warp":
        warp = rng.uniform(-0.08, 0.08); t = np.linspace(0, 1, n0); tw = np.clip(t + warp * np.sin(np.pi * t) * (1 - t), 0, 1); b = np.interp(tw, t, b0)
    x = np.tile(b, NC)
    if off != "warp": x = x * (1 + rng.normal(0, 0.03, NC).repeat(n0))
    if off != "lowpass":
        fc = rng.uniform(4, 15); o = int(rng.integers(1, 5)); bb, aa = butter(o, fc / 250, btype="low"); x = filtfilt(bb, aa, x)
    x = mm(x)
    if off != "nonlin": x = x ** rng.uniform(0.7, 1.4)
    T = np.arange(len(x)) / 500.0
    if off != "wander": x = x + rng.uniform(0, 0.3) * np.sin(2 * np.pi * rng.uniform(0.05, 0.4) * T + rng.uniform(0, 6.3))
    x = resample_poly(x, 1, 5)
    snr = 30.0 if off == "noise" else rng.uniform(15, 40)
    sig = x - x.mean(); x = x + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** (snr / 10)), len(x))
    if off != "quant": gain = rng.uniform(20, 120); x = np.round(x * gain) / gain
    x = filtfilt(B, A, x)
    Lb = len(x) // NC; mid = x[5 * Lb: 7 * Lb]; on = int(np.argmin(mid[:Lb]))
    return x[5 * Lb + on: 6 * Lb + on]

def build(off):
    rng = np.random.default_rng(11)
    X, D, AG, PW, SU = [], [], [], [], []
    for s in dig.index:
        b0 = dig.loc[s].values.astype(float); b0 = b0[~np.isnan(b0)]
        for k in range(K):
            b = dr_beat(b0, rng, off); X.append(norm_resample(b).astype(np.float16)); D.append(len(b) / FS)
            AG.append(hp.loc[s, "age [years]"]); PW.append(hp.loc[s, "PWV_cf [m/s]"]); SU.append(s)
    np.savez_compressed(O / f"dl_sim_dr_no_{off}.npz", sim_x=np.array(X), sim_dur=np.array(D, np.float32), sim_age=np.array(AG, np.float32),
                        sim_pwv=np.array(PW, np.float32), sim_subject=np.array(SU, np.int32))
    return off, len(X)
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        for r in ex.map(build, STEPS): print("built", *r, flush=True)
