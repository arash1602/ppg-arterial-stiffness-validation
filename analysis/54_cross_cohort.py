"""Cross-cohort transfer: seed-averaged predictions, Pearson r with age and participant-cluster bootstrap CI; also
zero-shot (simulation-only) reference. Usage: python 54_cross_cohort.py <results_sim2real_dir> <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
D, O = Path(sys.argv[1]), Path(sys.argv[2]); rng = np.random.default_rng(7)
z = np.load(D / "preds_cross_cohort.npz", allow_pickle=True); a = np.load(D / "preds_few_shot_draws.npz", allow_pickle=True)
rows = []
for tr in ["mcd", "ppgbp", "vitaldb"]:
    for te in ["mcd", "ppgbp", "vitaldb"]:
        if tr == te: continue
        y = a[f"{te}_age"].astype(float); s = a[f"{te}_subject"]; u, inv = np.unique(s, return_inverse=True)
        mem = [np.where(inv == k)[0] for k in range(len(u))]
        for c in ["scratch", "lowpass", "dr"]:
            P = [z[k].astype(float) for k in z.files if k.startswith(f"{tr}_to_{te}_{c}_s")]
            if not P: continue
            p = np.mean(P, 0); ok = np.isfinite(p); r = np.corrcoef(y[ok], p[ok])[0, 1]
            bs = []
            for _ in range(2000):
                ii = np.concatenate([mem[k] for k in rng.integers(0, len(u), len(u))]); ii = ii[ok[ii]]; bs.append(np.corrcoef(y[ii], p[ii])[0, 1])
            ytr = a[f"{tr}_age"].astype(float); lo_, hi_ = np.percentile(ytr, 5), np.percentile(ytr, 95); cm = ok & (y >= lo_) & (y <= hi_)
            def r2(yy, pp): return 1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean()) ** 2)
            rows.append(dict(train=tr, test=te, condition=c, seeds=len(P), r=r, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             mae=np.abs(p[ok] - y[ok]).mean(), bias=(p[ok] - y[ok]).mean(), R2=r2(y[ok], p[ok]),
                             common_lo=lo_, common_hi=hi_, n_common=int(cm.sum()), n_all=int(ok.sum()),
                             r_common=np.corrcoef(y[cm], p[cm])[0, 1] if cm.sum() > 10 else np.nan,
                             mae_common=np.abs(p[cm] - y[cm]).mean() if cm.sum() else np.nan, bias_common=(p[cm] - y[cm]).mean() if cm.sum() else np.nan,
                             R2_common=r2(y[cm], p[cm]) if cm.sum() > 10 else np.nan))
T = pd.DataFrame(rows); T.to_csv(O / "cross_cohort_summary.csv", index=False); print(T.round(2).to_string())
