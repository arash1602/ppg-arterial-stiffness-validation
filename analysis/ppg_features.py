"""Shared single-beat PPG feature extraction (identical code for simulated and real beats)."""
import numpy as np
from scipy.signal import savgol_filter


def beat_features(b, fs, height_m=None):
    """Li et al. features + SDPPG (a-e) + stiffness index on one onset-to-onset beat."""
    out = {}
    T = len(b) / fs
    b = (b - b.min()) / (b.max() - b.min())
    ipk = int(np.argmax(b)); out["ct"] = ipk / fs; out["ctr"] = out["ct"] / T
    out["k"] = b.mean()
    d1 = np.gradient(b) * fs
    win = max(5, int(round(0.03 * fs)) | 1)
    d2 = np.gradient(savgol_filter(d1, win, 2) if win < len(d1) else d1) * fs
    ie = ipk + int(np.argmin(d1[ipk:])); lvl = b[ie]
    out["mtt"] = int(np.argmax(b[: ipk + 1] >= lvl)) / fs
    out["max_upslope"] = d1[: ipk + 1].max()
    # SDPPG a-e
    n_sys = int(0.6 * len(b))
    ia = int(np.argmax(d2[: max(ipk, 2)]))
    pts, sign, i = [("a", ia)], -1, ia
    for name in "bcde":
        seg = d2[i + 1: n_sys]
        if len(seg) < 2: break
        cand = np.where(np.diff(np.sign(np.diff(seg))) == (2 if sign < 0 else -2))[0]
        if len(cand) == 0: break
        i = i + 2 + cand[0]; pts.append((name, i)); sign *= -1
    v = {n: d2[j] for n, j in pts}; t = {n: j / fs for n, j in pts}
    a = v.get("a", np.nan)
    for n in "bcde":
        out[f"{n}/a"] = v.get(n, np.nan) / a if a else np.nan
        out[f"t_{n}"] = t.get(n, np.nan)
    out["agi"] = (v.get("b", np.nan) - v.get("c", np.nan) - v.get("d", np.nan) - v.get("e", np.nan)) / a if a else np.nan
    # diastolic point: first local max of d1 after the post-systolic d1 minimum (inflection / diastolic peak)
    lo, hi = ie + 1, int(0.85 * len(b))
    seg = d1[lo:hi]
    pk = np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]))[0]
    if len(pk):
        idia = lo + 1 + pk[0]
        out["dt_sys_dia"] = (idia - ipk) / fs
        out["ri"] = b[idia]
        if height_m:
            out["si"] = height_m / out["dt_sys_dia"]
    else:
        out["dt_sys_dia"] = out["ri"] = np.nan
        if height_m: out["si"] = np.nan
    return out
