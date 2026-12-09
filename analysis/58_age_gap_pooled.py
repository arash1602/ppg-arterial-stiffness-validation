"""Pools the vascular-age-gap associations across independent real cohorts (primary specification: ridge,
morphology + heart rate, within-cohort cross-validation; Aurora-BP: wrist PPG). DerSimonian-Laird random effects on
the beta (SBP) or log-OR (hypertension) scale, SE from the bootstrap percentile interval.
Usage: python 58_age_gap_pooled.py <results_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(sys.argv[1])
a = pd.read_csv(R / "vascular_age_gap_associations.csv"); a = a[(a.features == "morphology + HR") & (a.learner == "ridge") & (a.variant == "within-cohort CV") & ~a.cohort.str.startswith("Hefei")]
u = pd.read_csv(R / "aurora_age_gap_summary.csv"); u = u[u.signal == "optical"].assign(cohort=lambda x: "Aurora-BP " + x["set"])
T = pd.concat([a[["cohort", "outcome", "n", "n_events", "est", "lo", "hi"]], u[["cohort", "outcome", "n", "n_events", "est", "lo", "hi"]]], ignore_index=True)
def dl(est, se):
    w = 1 / se ** 2; z = (w * est).sum() / w.sum(); Q = (w * (est - z) ** 2).sum(); k = len(est)
    t2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())); wr = 1 / (se ** 2 + t2); zr = (wr * est).sum() / wr.sum(); s = 1 / np.sqrt(wr.sum())
    return zr, zr - 1.96 * s, zr + 1.96 * s, t2, Q
rows = []
for out, lg in [("SBP (mmHg per SD gap)", False), ("hypertension (OR per SD gap)", True)]:
    for lab, excl in [("all cohorts", []), ("excluding MCD-rPPG (young)", ["MCD-rPPG"])]:
        t = T[(T.outcome == out) & ~T.cohort.isin(excl)]
        e = np.log(t.est.values) if lg else t.est.values; lo = np.log(t.lo.values) if lg else t.lo.values; hi = np.log(t.hi.values) if lg else t.hi.values
        se = (hi - lo) / 3.92; z, l, h, t2, Q = dl(e, se); f = np.exp if lg else (lambda x: x)
        rows.append(dict(outcome=out, pool=lab, k=len(t), n=int(t.n.sum()), est=f(z), lo=f(l), hi=f(h), tau2=t2, Q=Q))
P = pd.DataFrame(rows); P.to_csv(R / "age_gap_pooled.csv", index=False); T.to_csv(R / "age_gap_by_cohort.csv", index=False)
print(T.round(2).to_string()); print(P.round(3).to_string())
