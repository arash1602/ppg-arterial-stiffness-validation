"""Subject-cluster bootstrap for the deep models: seed-averaged per-recording predictions; 2,000 resamples of
participants (both recordings of a participant kept together). Reports r and R2 with 95% CI for E1, E2, E3 and the
paired difference E3 - E1 (simulation pre-training minus real-only training).
Usage: python 30_dl_bootstrap.py <dl_results_dir> <results_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
DL, R = Path(sys.argv[1]), Path(sys.argv[2]); rng = np.random.default_rng(0); B = 2000
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
rows = []
for model in ["cnn_bilstm_attn", "cnn1d"]:
    fs = sorted(DL.glob(f"predictions_{model}_seed*.csv")); P = [pd.read_csv(f) for f in fs]
    if not P: continue
    d = P[0][["subject", "age"]].copy()
    for e in ["E1", "E2", "E3"]: d[e] = np.mean([p[e].values for p in P], axis=0)
    for sub_name, dd in [("all", d), ("age 25-75", d[(d.age >= 25) & (d.age <= 75)])]:
        subs = dd.subject.unique(); idx = {s: np.where(dd.subject.values == s)[0] for s in subs}
        y = dd.age.values; st = {k: [] for k in ["r_E1", "r_E2", "r_E3", "R2_E1", "R2_E3", "dR2_E3_E1", "dr_E3_E1"]}
        for b in range(B):
            ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))]); yy = y[ii]
            for e in ["E1", "E2", "E3"]: st[f"r_{e}"].append(np.corrcoef(yy, dd[e].values[ii])[0, 1])
            a, c = r2(yy, dd.E1.values[ii]), r2(yy, dd.E3.values[ii]); st["R2_E1"].append(a); st["R2_E3"].append(c); st["dR2_E3_E1"].append(c - a)
            st["dr_E3_E1"].append(st["r_E3"][-1] - st["r_E1"][-1])
        pt = {"r_E1": np.corrcoef(y, dd.E1)[0, 1], "r_E2": np.corrcoef(y, dd.E2)[0, 1], "r_E3": np.corrcoef(y, dd.E3)[0, 1],
              "R2_E1": r2(y, dd.E1.values), "R2_E3": r2(y, dd.E3.values)}
        pt["dR2_E3_E1"] = pt["R2_E3"] - pt["R2_E1"]; pt["dr_E3_E1"] = pt["r_E3"] - pt["r_E1"]
        for k, v in st.items():
            v = np.array(v); rows.append(dict(model=model, subset=sub_name, n_rec=len(dd), n_subj=len(subs), stat=k, est=round(pt[k], 3),
                                              lo=round(np.percentile(v, 2.5), 3), hi=round(np.percentile(v, 97.5), 3), p_le0=round(float((v <= 0).mean()), 4)))
out = pd.DataFrame(rows); out.to_csv(R / "dl_bootstrap.csv", index=False); print(out.to_string())
