"""Inference for the few-shot experiments.
(1) Repeated age-stratified draws (few_shot_draws): two-level bootstrap - resample draws (with replacement) and
    participants (cluster) - of the draw-averaged gain in R2 over training from scratch; also MAE by age band for
    the 120-participant models and Bland-Altman summaries.
(2) VitalDB few-shot (3 seeds, one fixed subset per size) and the MCD-rPPG DR leave-one-out ablation: paired
    participant-cluster bootstrap of seed-averaged predictions.
Usage: python 53_fewshot_bootstrap.py <results_sim2real_dir> <out_dir>"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
D, O = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True)
B = 2000; rng = np.random.default_rng(20261105); rng2 = None

def r2(y, p): return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)

def cluster_index(subj, rng):
    u, inv = np.unique(subj, return_inverse=True); members = [np.where(inv == k)[0] for k in range(len(u))]
    pick = rng.integers(0, len(u), len(u)); return np.concatenate([members[k] for k in pick])

# ---------------- (1) repeated draws
z = np.load(D / "preds_few_shot_draws.npz", allow_pickle=True)
rows, band_rows, ba_rows = [], [], []
for coh in ["mcd", "ppgbp", "vitaldb"]:
    y = z[f"{coh}_age"].astype(float); s = z[f"{coh}_subject"]
    for n in [24, 48, 120]:
        draws = sorted({int(k.split("_d")[-1]) for k in z.keys() if k.startswith(f"{coh}_scratch_n{n}_d")})
        P = {c: np.stack([z[f"{coh}_{c}_n{n}_d{d}"].astype(float) for d in draws]) for c in ["scratch", "lowpass", "dr", "ssl"]}
        ok = np.all([np.isfinite(P[c]).all(0) for c in P], axis=0)
        yy, ss = y[ok], s[ok]; PP = {c: v[:, ok] for c, v in P.items()}
        point = {c: np.mean([r2(yy, PP[c][d]) for d in range(len(draws))]) for c in PP}
        boots = {c: [] for c in ["lowpass", "dr", "ssl"]}
        for b in range(B):
            dd = rng.integers(0, len(draws), len(draws)); ii = cluster_index(ss, rng)
            base = np.mean([r2(yy[ii], PP["scratch"][d][ii]) for d in dd])
            for c in boots: boots[c].append(np.mean([r2(yy[ii], PP[c][d][ii]) for d in dd]) - base)
        for c in ["lowpass", "dr", "ssl"]:
            bb = np.array(boots[c]); per = [r2(yy, PP[c][d]) - r2(yy, PP["scratch"][d]) for d in range(len(draws))]
            rows.append(dict(cohort=coh, train_participants=n, condition=c, n_draws=len(draws), n_records=int(ok.sum()),
                             R2_scratch=point["scratch"], R2_cond=point[c], dR2=point[c] - point["scratch"],
                             ci_lo=np.percentile(bb, 2.5), ci_hi=np.percentile(bb, 97.5), p_le0=float(np.mean(bb <= 0)),
                             draw_min=min(per), draw_max=max(per), draws_positive=int(np.sum(np.array(per) > 0))))
        if n == 120:
            edges = [18, 30, 45, 60, 75, 120]
            for c in ["scratch", "dr", "ssl"]:
                pm = PP[c].mean(0); e = pm - yy
                ba_rows.append(dict(cohort=coh, condition=c, bias=e.mean(), loa=1.96 * e.std(ddof=1), mae=np.abs(e).mean(),
                                    slope_err_vs_age=np.polyfit(yy, e, 1)[0]))
                for lo, hi in zip(edges[:-1], edges[1:]):
                    m = (yy >= lo) & (yy < hi)
                    if m.sum() >= 5: band_rows.append(dict(cohort=coh, condition=c, band=f"{lo}-{hi - 1}", n=int(m.sum()), mae=np.abs(e[m]).mean(), bias=e[m].mean()))
pd.DataFrame(rows).to_csv(O / "fewshot_draws_bootstrap.csv", index=False)
pd.DataFrame(band_rows).to_csv(O / "fewshot_draws_mae_by_age.csv", index=False)
pd.DataFrame(ba_rows).to_csv(O / "fewshot_draws_bland_altman.csv", index=False)

# ---------------- (2) seed-averaged paired bootstrap: VitalDB few-shot and MCD ablation
out = []
for fname, tag in [("preds_few_shot.npz", "mcd_fixed"), ("preds_few_shot_vitaldb.npz", "vitaldb"), ("preds_few_shot_ablation.npz", "mcd_ablation")]:
    z = np.load(D / fname, allow_pickle=True); y = z["age"].astype(float)
    s = z["subject"] if "subject" in z.files else np.arange(len(y))
    keys = [k for k in z.files if re.match(r".+_n\d+_s\d+$", k)]
    combos = sorted({(re.sub(r"_n\d+_s\d+$", "", k), int(re.search(r"_n(\d+)_", k).group(1))) for k in keys})
    for n in sorted({c[1] for c in combos}):
        conds = [c for c, nn in combos if nn == n]
        avg = {c: np.mean([z[k].astype(float) for k in keys if k.startswith(c + f"_n{n}_s")], axis=0) for c in conds}
        ok = np.all([np.isfinite(v) for v in avg.values()], axis=0); yy, ss = y[ok], s[ok]
        idx = [cluster_index(ss, rng) for _ in range(B)]
        for c in conds:
            if c == "scratch": continue
            for ref in (["scratch"] + (["dr"] if tag == "mcd_ablation" and c != "dr" else [])):
                d = np.array([r2(yy[i], avg[c][ok][i]) - r2(yy[i], avg[ref][ok][i]) for i in idx])
                out.append(dict(experiment=tag, train_participants=n, condition=c, reference=ref, R2_cond=r2(yy, avg[c][ok]),
                                R2_ref=r2(yy, avg[ref][ok]), dR2=r2(yy, avg[c][ok]) - r2(yy, avg[ref][ok]),
                                ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
pd.DataFrame(out).to_csv(O / "fewshot_paired_bootstrap_all.csv", index=False)
leg = pd.DataFrame(out); leg = leg[(leg.experiment == "mcd_fixed") & (leg.reference == "scratch")]
leg.rename(columns={"condition": "cond", "train_participants": "n", "ci_lo": "lo", "ci_hi": "hi"})[["cond", "n", "dR2", "lo", "hi", "R2_cond", "R2_ref"]].to_csv(O / "fewshot_paired_bootstrap.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string()); print(pd.DataFrame(out).round(3).to_string())
print(pd.DataFrame(ba_rows).round(2).to_string())
