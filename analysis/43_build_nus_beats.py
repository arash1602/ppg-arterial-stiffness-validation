"""NUS fingertip PPG beats in the deep-learning format (128 points, min-max), 200 random quality-passed beats per
participant (seed 0, as 38_nus_build.py), for self-supervised pre-training only (beat duration is not released).
Usage: python 43_build_nus_beats.py <parquet> <out_npz>"""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
src, out = sys.argv[1], sys.argv[2]
cols = [f"Var{i}" for i in range(1, 201)]
meta = pq.read_table(src, columns=["SubID", "ChronoAge"]).to_pandas()
g = meta.groupby("SubID").indices; rng = np.random.default_rng(0)
samp = {sid: np.sort(rng.choice(ix, min(200, len(ix)), replace=False)) for sid, ix in g.items()}
allidx = np.concatenate(list(samp.values())); SB = np.zeros((len(allidx), 200), np.float32)
for j, c in enumerate(cols):
    SB[:, j] = pq.read_table(src, columns=[c]).column(0).to_numpy()[allidx]
SB = (SB - SB.min(1, keepdims=True)) / (np.ptp(SB, 1, keepdims=True) + 1e-9)
X = np.array([np.interp(np.linspace(0, 199, 128), np.arange(200), b) for b in SB], np.float32)
sub = np.concatenate([[sid] * len(v) for sid, v in samp.items()]); age = meta.ChronoAge.values[allidx]
codes = pd.Series(sub).astype("category").cat.codes.values.astype(np.int32)
np.savez_compressed(out, real_x=X.astype(np.float16), subject_code=codes, age=age.astype(np.float32))
print("beats", X.shape, "participants", len(samp))
