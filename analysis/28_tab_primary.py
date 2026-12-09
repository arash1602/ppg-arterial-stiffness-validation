"""Primary-analysis table (Table 3) from unified_matched.csv (screened rows).
Usage: python 28_tab_primary.py <results_dir> <paper_dir>"""
import sys
from pathlib import Path
import pandas as pd

R, P = Path(sys.argv[1]), Path(sys.argv[2])
d = pd.read_csv(R / "unified_matched.csv")
ALL = d


def m(v, signed=False):
    if round(v, 2) == 0: v, signed = 0.0, False
    s = f"{v:+.2f}" if signed else f"{v:.2f}"
    return s.replace("-", "$-$").replace("+", "$+$") if signed else s.replace("-", "$-$")


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.2f}"


def build(screened):
  d = ALL[(ALL.screened == screened) & (ALL.baseline != "none")]
  rows = []
  order = [("in silico", "age"), ("in vivo", "age"), ("in vivo", "demographics")]
  for arm, base in order:
      for added, alab in [("wrist morphology (5)", "Morphology (5)"), ("finger-toe delay", "Finger--toe delay")]:
          for learner, llab in [("ridge", "Ridge"), ("xgboost", "XGBoost")]:
              x = d[(d.arm == arm) & (d.baseline == base) & (d.added == added) & (d.learner == learner)]
              if x.empty or (arm == "in vivo" and added == "finger-toe delay" and learner == "xgboost"):
                  continue  # XGBoost cannot fit a usable baseline with 99 participants (R2 < 0); not reported
              x = x.iloc[0]
              rows.append(f"{arm.capitalize() if not rows or rows[-1] == '\\addlinespace' else ''} & {'Age' if base == 'age' else 'Demographics'} & {alab} & {llab} & "
                          f"{int(x.n):,} & {m(x.R2_base)} & {m(x.R2_full)} & {m(x.dR2_fold, True)} ({m(x.ci_lo)}, {m(x.ci_hi)}) & {pv(x.p)} \\\\")
      rows.append("\\addlinespace")
  rows = rows[:-1]
  return "\n".join(rows)


CAP = {True: ("tab:primary", r"Primary analysis: incremental \RR{} of PPG features for \cfpwv{} over the baseline, with one pipeline in both arms (same five wrist features, same learners, 10 $\times$ 10-fold cross-validation, screened features). \dRR{}: pooled out-of-fold increment (mean of the 100 fold contributions); 95\% CI and $p$ from the Nadeau--Bengio corrected resampled $t$-test. \RR{} columns: pooled out-of-fold values (mean over repeats). Demographics: age, sex, height, weight, BMI. In vivo, the finger--toe delay is analysed with ridge only: with 99 participants XGBoost could not fit a usable baseline (\RR{} below zero). Ridge regularisation was chosen by efficient leave-one-out cross-validation within each training fold."),
       False: ("tab:unscreened", r"Sensitivity analysis: as Table~\ref{tab:primary} without feature screening (three repeats of 10-fold cross-validation). Complete-case analysis ($n$ = 184, no imputation): wrist morphology over age, ridge \dRR{} $+$0.01 ($-$0.05, 0.07); over demographics $+$0.01 ($-$0.06, 0.08); XGBoost $-$0.04 ($-$0.17, 0.09) and $-$0.10 ($-$0.22, 0.02).")}
for scr, fn in [(True, "tab_primary.tex"), (False, "tab_unscreened.tex")]:
    lab, cap = CAP[scr]
    tab = (r"\begin{table}[!htbp]" "\n" r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}" "\n" r"\caption{" + cap + "}\n" r"\label{" + lab + "}\n"
           r"\begin{tabular}{@{}lllcrcccc@{}}" "\n" r"\toprule" "\n"
           r"Arm & Baseline & Added & Learner & $n$ & \RR{} base & \RR{} full & \dRR{} (95\% CI) & $p$ \\" "\n" r"\midrule" "\n"
           + build(scr) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}")
    (P / fn).write_text(tab)
    print(tab)
