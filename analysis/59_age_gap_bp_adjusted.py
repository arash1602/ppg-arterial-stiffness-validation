"""Is the PPG vascular-age gap more than blood pressure? Hypertension ~ gap + age + sex (+ BMI) + SBP, in the cohorts
where hypertension is a diagnosis rather than a blood-pressure reading at the recording visit (VitalDB pre-operative
diagnosis; Aurora-BP self-report: run by 57_aurora_age_gap.py with --sbp where the Aurora-BP data are held). In PPG-BP and
MCD-rPPG hypertension is defined from the same visit's pressure, so adjustment for SBP is circular and not done.
Primary specification as in 56 (ridge, morphology + HR, within-cohort CV). Usage: python 59_age_gap_bp_adjusted.py <results_dir> <repro_dir>"""
import sys, importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
R, D = Path(sys.argv[1]), Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("m56", Path(__file__).with_name("56_vascular_age_gap.py"))
src = Path(__file__).with_name("56_vascular_age_gap.py").read_text().split("rows, perf = [], []")[0]
ns = {"__file__": str(Path(__file__).with_name("56_vascular_age_gap.py"))}; sys.argv = ["x", str(R), str(D)]; exec(src, ns)
v = ns["C"]["VitalDB"]; F = ns["F9"] + ["hr"]
pr = ns["oof"](v[F].values.astype(float), v.age.values.astype(float), v.id.values, "ridge"); gap = pr - v.age.values
rows = []
for covs, lab in [(["sex", "bmi"], "adj. age, sex, BMI (BP subset)"), (["sex", "bmi", "sbp"], "adj. age, sex, BMI, SBP")]:
    d = v[v.sbp.notna()]; g = gap[v.sbp.notna().values]
    r = ns["assoc"](d, g, "htn", covs, logistic=True); rows.append(dict(cohort="VitalDB", adjustment=lab, **r)); print(rows[-1])
pd.DataFrame(rows).to_csv(R / "age_gap_bp_adjusted_vitaldb.csv", index=False)
