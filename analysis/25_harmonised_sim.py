"""Harmonised preprocessing check: process PWDB digital beats with the SAME
0.5-10 Hz band-pass (2nd-order Butterworth, zero phase) used for the real MCD-rPPG signal, applied to a
periodic train of the beat at 100 Hz, then onset-to-onset segmentation, as for real beats.
Outputs: (1) feature-age correlations (sim harmonised vs real) and (2) dl_sim_harmonised.npz for the GPU run.
Usage: python 25_harmonised_sim.py <pwdb_dir> <results_dir> <out_npz>
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppg_features import beat_features

P, R, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rng = np.random.default_rng(7)
B, A = butter(2, [0.5 / 50, 10 / 50], btype="band")
hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
dig = pd.read_csv(P / "csv" / "PWs_Digital_PPG.csv"); dig.columns = [c.strip() for c in dig.columns]; dig = dig.set_index("Subject Number")

def harmonised_beat(b0, snr_db=30.0, n_cycles=12):
    x = np.tile(b0, n_cycles)                                   # periodic train (one beat repeated)
    x = resample_poly(x, 1, 5)                                  # 500 -> 100 Hz
    sig = x - x.mean(); x = x + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** (snr_db / 10)), len(x))
    x = filtfilt(B, A, x)                                       # identical band-pass to the real signal
    L = len(x) // n_cycles; mid = x[5 * L: 7 * L]               # take a central beat, re-find onset as for real beats
    on = int(np.argmin(mid[: L])); return x[5 * L + on: 6 * L + on]

feats, X, D, AGE, PWV, SUB = {}, [], [], [], [], []
for s in dig.index:
    b0 = dig.loc[s].values.astype(float); b0 = b0[~np.isnan(b0)]
    for k in range(8):
        b = harmonised_beat(b0)
        if k == 0:
            try: f = beat_features(b, 100.0); f["hr_ppg"] = hp.loc[s, "HR [bpm]"]; feats[s] = f
            except Exception: pass
        r = np.interp(np.linspace(0, len(b) - 1, 128), np.arange(len(b)), b); r = (r - r.min()) / (np.ptp(r) + 1e-9)
        X.append(r.astype(np.float32)); D.append(len(b) / 100.0); AGE.append(hp.loc[s, "age [years]"]); PWV.append(hp.loc[s, "PWV_cf [m/s]"]); SUB.append(s)
F = pd.DataFrame.from_dict(feats, orient="index"); F["age"] = hp.loc[F.index, "age [years]"]
real = pd.read_csv(R / "mcd_features.csv"); real = real[real.ct.notna()]
cols = ["ct", "ctr", "k", "mtt", "max_upslope", "b/a", "t_b", "c/a", "t_c"]
old = pd.read_csv(R / "sim_vs_mcd_feature_shift.csv", index_col=0)
out = pd.DataFrame({c: dict(r_age_sim_lowpass=old.loc[c, "r_age_sim"], r_age_sim_harmonised=F[[c, "age"]].corr().iloc[0, 1],
                            r_age_real=real[[c, "age"]].corr().iloc[0, 1]) for c in cols}).T
def rev(a, b): return (abs(a) >= 0.1) and (abs(b) >= 0.1) and (np.sign(a) != np.sign(b))
out["reversed_lowpass"] = [rev(a, b) for a, b in zip(out.r_age_sim_lowpass, out.r_age_real)]
out["reversed_harmonised"] = [rev(a, b) for a, b in zip(out.r_age_sim_harmonised, out.r_age_real)]
out.round(3).to_csv(R / "harmonised_feature_age.csv"); print(out.round(2).to_string())
print("reversals (|r|>=0.1 both, opposite sign): low-pass", int(out.reversed_lowpass.sum()), " harmonised", int(out.reversed_harmonised.sum()))
np.savez_compressed(OUT, sim_x=np.array(X), sim_dur=np.array(D, np.float32), sim_age=np.array(AGE, np.float32),
                    sim_pwv=np.array(PWV, np.float32), sim_subject=np.array(SUB, np.int32))
print("saved", OUT)
