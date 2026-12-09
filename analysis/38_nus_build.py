"""NUS fingertip PPG (Yilmaz et al., PLOS Digit Health 2026; OSF 7TZCG): overnight clinical fingertip PPG, beats
duration-normalised to 200 samples by the authors (beat length not released). Per participant (both nights pooled):
median ensemble beat of all quality-passed waveforms, plus 200 randomly drawn single beats for a per-beat check.
Only duration-invariant features are analysed: crest-time ratio, K, b/a, c/a, relative t(b)/T and t(c)/T, and maximum
upslope in normalised time (amplitude per cycle). Features computed with the same code as the other cohorts by treating
the beat as one cycle of nominal duration 1 s (fs = 200 Hz); time features are then fractions of the cycle.
Usage: python 38_nus_build.py <parquet> <out_dir>
"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppg_features import beat_features
src, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
f = pq.ParquetFile(src); cols = [f"Var{i}" for i in range(1, 201)]
meta = pq.read_table(src, columns=["SubID", "ChronoAge"]).to_pandas()          # read column by column (memory)
g = meta.groupby("SubID").indices; rng = np.random.default_rng(0)
samp = {sid: np.sort(rng.choice(ix, min(200, len(ix)), replace=False)) for sid, ix in g.items()}
allidx = np.concatenate(list(samp.values()))
codes = meta.SubID.astype("category").cat.codes.values; cats = meta.SubID.astype("category").cat.categories
ENS = np.zeros((len(cats), 200)); SB = np.zeros((len(allidx), 200), np.float32)
# per-beat min/max normalisation needs all columns of a row; do two passes: min and max per row first
mn = np.full(len(meta), np.inf, np.float32); mx = np.full(len(meta), -np.inf, np.float32)
for c in cols:
    v = pq.read_table(src, columns=[c]).column(0).to_numpy().astype(np.float32); np.minimum(mn, v, out=mn); np.maximum(mx, v, out=mx)
rngv = mx - mn + 1e-9; cnt = np.bincount(codes)
for j, c in enumerate(cols):
    v = (pq.read_table(src, columns=[c]).column(0).to_numpy().astype(np.float32) - mn) / rngv
    ENS[:, j] = np.bincount(codes, weights=v) / cnt; SB[:, j] = v[allidx]
acc = {}; pos = 0
for sid, ix in samp.items():
    k = list(cats).index(sid)
    acc[sid] = dict(age=float(meta.ChronoAge.iloc[ix[0]]), n=int(cnt[k]), ens=ENS[k], beats=SB[pos:pos + len(ix)]); pos += len(ix)
rows = []
for sid, a in acc.items():
    ens = a["ens"]; f_ = beat_features(ens, 200.0)
    beats = a["beats"]
    fb = pd.DataFrame([beat_features(x, 200.0) for x in beats]).median()
    r = dict(subject=sid, age=a["age"], n_waveforms=a["n"])
    for k in ["ctr", "k", "b/a", "c/a", "t_b", "t_c", "max_upslope", "ct", "mtt"]:
        r[k] = f_.get(k, np.nan); r[f"{k}_beatmed"] = fb.get(k, np.nan)
    rows.append(r)
F = pd.DataFrame(rows); F.to_csv(O / "nus_features.csv", index=False)
print(len(F), "participants; age", F.age.min(), "-", F.age.max(), "; median waveforms", int(F.n_waveforms.median()))
