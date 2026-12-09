"""Code-to-paper audit: recompute each key number reported in the main text from the saved result files and check that
the rounded value appears in the manuscript sources. Usage: python 60_number_audit.py <results_dir> <paper_dir>"""
import sys, re
from pathlib import Path
import pandas as pd, numpy as np
R, P = Path(sys.argv[1]), Path(sys.argv[2])
txt = "\n".join((P / f).read_text() for f in ["main_results.tex", "main_discussion.tex", "make_submission.py", "tab_primary.tex", "tab_agegap.tex", "tab_audit.tex"])
txt = txt.replace("$-$", "-").replace("$+$", "+").replace("−", "-")
def f(v, d=2): s = f"{v:.{d}f}"; return "0.00" if s in ("-0.00",) else s
rows = []
def chk(claim, val, d=2, show=None):
    s = show or f(val, d); ok = s in txt; rows.append((claim, s, "found" if ok else "NOT FOUND")); return ok
u = pd.read_csv(R / "unified_matched.csv"); u = u[u.screened == True]
g = lambda arm, lr, base: u[(u.arm == arm) & (u.learner == lr) & (u.baseline == base) & (u.added == "wrist morphology (5)")].iloc[0]
for arm, lr, base in [("in silico", "ridge", "age"), ("in silico", "xgboost", "age"), ("in vivo", "ridge", "age"), ("in vivo", "xgboost", "age"), ("in vivo", "ridge", "demographics"), ("in vivo", "xgboost", "demographics")]:
    r = g(arm, lr, base); chk(f"Q1 dR2 {arm} {lr} vs {base}", r.dR2_fold); chk(f"  lower CI", r.ci_lo); chk(f"  upper CI", r.ci_hi)
b = pd.read_csv(R / "hefei_bootstrap_refit.csv"); r = b[(b.learner == "ridge") & (b.baseline == "age")].iloc[0]
chk("refit bootstrap ridge vs age", r.dR2_oob_mean); chk("  lower", r.lo); chk("  upper", r.hi)
h = pd.read_csv(R / "hefei_hr_morphology_ablation.csv"); print(h[["added", "learner", "baseline", "dR2_fold", "ci_lo", "ci_hi"]].to_string())
bp = pd.read_csv(R / "hefei_bp_subset.csv"); print(bp[["baseline", "added", "dR2_fold", "ci_lo", "ci_hi"]].to_string())
p1 = pd.read_csv(R / "hefei_P1_li_protocol.csv").set_index("features"); chk("Li protocol demographics r", p1.loc["demographics", "r_mean"]); chk("Li protocol both r", p1.loc["demographics + PPG (Li et al.)", "r_mean"])
pc = pd.read_csv(R / "partials_screened.csv")
for ft in ["ct", "ctr", "k"]: chk(f"in-silico partial r {ft}", pc[(pc.arm == "in silico") & (pc.feature == ft)].partial_r.iloc[0])
chk("finger-toe partial r in vivo", pc[(pc.arm == "in vivo") & (pc.feature == "ft_dt")].partial_r.iloc[0])
f4 = pd.read_csv(R / "feature_age_four_cohorts.csv", index_col=0)
chk("max upslope PWDB r", f4.loc["max_upslope", "PWDB"], show="+" + f(f4.loc["max_upslope", "PWDB"]))
for c in ["MCD-rPPG", "PPG-BP", "VitalDB"]: rows.append((f"max upslope {c} r (range -0.37 to -0.51 in text)", f(f4.loc["max_upslope", c]), "info"))
P_ = pd.read_csv(R / "age_gap_pooled.csv"); q = P_[(P_.outcome.str.startswith("hyper")) & (P_.pool.str.startswith("excluding"))].iloc[0]
chk("pooled OR", q.est); chk("  lower", q.lo); chk("  upper", q.hi); chk("  heterogeneity Q", q.Q)
q = P_[(P_.outcome.str.startswith("SBP")) & (P_.pool.str.startswith("excluding"))].iloc[0]; chk("pooled SBP mmHg/SD", q.est, 1); chk("  lower", q.lo, 1); chk("  upper", q.hi, 1)
a = pd.read_csv(R / "age_gap_bp_adjusted_pooled.csv"); chk("BP-adjusted pooled OR before", a.est.iloc[0]); chk("BP-adjusted pooled OR after", a.est.iloc[1]); chk("  lower", a.lo.iloc[1]); chk("  upper", a.hi.iloc[1])
v = pd.read_csv(R / "vascular_age_gap_associations.csv"); hh = v[v.cohort.str.startswith("Hefei") & (v.learner == "ridge") & (v.features == "morphology + HR") & (v.outcome.str.endswith("adj. age"))].iloc[0]
chk("Hefei age gap vs cfPWV", hh.est); chk("  lower", hh.lo); chk("  upper", hh.hi)
pa = pd.read_csv(R / "aurora_profile_comparisons_auscultatory.csv"); print(pa.to_string())
au = pd.read_csv(R / "audit_all_models.csv"); au = au[au.variant == "bp"].set_index("key")
for k_, s_ in [("access_radial", None), ("access_digital", None), ("embc_resnet18", None), ("sivip_spec", None), ("iet_cnn2d", None), ("iet_vgg16", None)]: chk(f"audit pooled r {k_}", au.loc[k_, "pooled_r"])
chk("VGG-16 lower", au.loc["iet_vgg16", "pooled_lo"]); chk("VGG-16 upper", au.loc["iet_vgg16", "pooled_hi"])
fs = pd.read_csv(R / "pwdb_factorial_summary.csv"); rows.append(("factorial within-age r range", f"{fs.r_within_age_mean.min():.3f} to {fs.r_within_age_mean.max():.3f}", "info"))
cc = pd.read_csv(R / "cross_cohort_summary.csv"); s = cc[cc.condition == "scratch"]; chk("cross-cohort r min", s.r.min()); chk("cross-cohort r max", s.r.max())
d = pd.read_csv(R / "fewshot_draws_bootstrap.csv"); r = d[(d.cohort == "mcd") & (d.condition == "dr") & (d.train_participants == 120)].iloc[0]; chk("DR few-shot MCD 120", r.dR2)
out = pd.DataFrame(rows, columns=["claim", "value", "status"]); print(out.to_string()); out.to_csv(R / "number_audit.csv", index=False)
print("\nnot found:", (out.status == "NOT FOUND").sum(), "of", (out.status != "info").sum())
