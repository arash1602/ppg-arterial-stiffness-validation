"""tab_agegap.tex (main) and tab_agegap_sens.tex (appendix). Usage: python make_tab_agegap.py <results_dir> <paper_dir>"""
import sys; import pandas as pd, numpy as np
R, P = sys.argv[1], sys.argv[2]
def g(v, d=2): return ("$-$" if round(v, d) < 0 else "") + f"{abs(v):.{d}f}"
def ci(e, l, h, d=2): return f"{g(e, d)} ({g(l, d)}, {g(h, d)})"
def ci2(e, l, h, d=2): return f"{g(e, d)} & ({g(l, d)}, {g(h, d)})"
perf = pd.read_csv(f"{R}/vascular_age_model_performance.csv"); a = pd.read_csv(f"{R}/vascular_age_gap_associations.csv"); u = pd.read_csv(f"{R}/aurora_age_gap_summary.csv"); Pl = pd.read_csv(f"{R}/age_gap_pooled.csv")
prim = lambda d: d[(d.features == "morphology + HR") & (d.learner == "ridge") & (d.variant == "within-cohort CV")]
L = []
for c, lab in [("MCD-rPPG", "MCD-rPPG (finger)"), ("PPG-BP", "PPG-BP (finger)"), ("VitalDB", "VitalDB (finger)")]:
    pf = prim(perf); pf = pf[pf.cohort == c].iloc[0]; q = prim(a); q = q[q.cohort == c]
    s = q[q.outcome.str.startswith("SBP")].iloc[0]; h = q[q.outcome.str.startswith("hyper")].iloc[0]
    L.append(f"{lab} & {int(pf.n)} & {g(pf.r)} & {pf.mae:.1f} & {ci2(s.est, s.lo, s.hi, 1)} & {int(s.n)} & {ci2(h.est, h.lo, h.hi)} & {int(h.n_events)} \\\\")
for st in ["set 1", "set 2"]:
    o = u[(u.signal == "optical") & (u.set == st)]; s = o[o.outcome.str.startswith("SBP")].iloc[0]; h = o[o.outcome.str.startswith("hyper")].iloc[0]
    L.append(f"Aurora-BP {st} (wrist) & {int(s.n_model)} & {g(s.r)} & {s.mae:.1f} & {ci2(s.est, s.lo, s.hi, 1)} & {int(s.n)} & {ci2(h.est, h.lo, h.hi)} & {int(h.n_events)} \\\\")
L.append(r"\midrule"); L.append(r"\multicolumn{10}{@{}l}{\textit{Pooled, random effects (exploratory)}} \\")
for pl, lab in [("excluding MCD-rPPG (young)", "Excluding MCD-rPPG"), ("all cohorts", "All five cohorts")]:
    s = Pl[(Pl.pool == pl) & Pl.outcome.str.startswith("SBP")].iloc[0]; h = Pl[(Pl.pool == pl) & Pl.outcome.str.startswith("hyper")].iloc[0]
    L.append(f"{lab} & -- & -- & -- & {ci2(s.est, s.lo, s.hi, 1)} & -- & {ci2(h.est, h.lo, h.hi)} & -- \\\\")
HEAD = r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{4.5pt}
\caption{PPG-derived age prediction and exploratory associations of the PPG age gap with systolic blood pressure and hypertension in five real cohorts.}
\label{tab:agegap}
\begin{tabular}{@{}lrccr@{\hspace{3pt}}lrr@{\hspace{3pt}}lr@{}}
\toprule
 & & \multicolumn{2}{c}{Age prediction} & \multicolumn{3}{c}{SBP, mmHg per SD of gap} & \multicolumn{3}{c}{Hypertension, OR per SD of gap} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Cohort (PPG site) & $n$ & $r$ & MAE, y & \multicolumn{2}{c}{Estimate (95\% CI)} & $n$ & \multicolumn{2}{c}{Estimate (95\% CI)} & Cases \\
\midrule
"""
TAIL = r"""
\bottomrule
\end{tabular}
\par\smallskip
\begin{minipage}{\linewidth}\raggedright\footnotesize
Notes: Age was predicted from PPG features only (nine features plus PPG heart rate; ridge, out-of-fold predictions from 10 $\times$ 10-fold cross-validation); the gap is predicted minus chronological age. $r$ and MAE depend on each cohort's age distribution (MCD-rPPG is mostly young) and are not comparable across cohorts. Associations are adjusted for age, sex and BMI where available, not for concurrent systolic pressure, with 95\% participant-bootstrap CIs; $n$, participants with blood pressure; Cases, participants with hypertension. Hypertension definitions differ: stage 1--2 (PPG-BP), pre-operative diagnosis (VitalDB), self-report (Aurora-BP), $\geq$140/90~mmHg at the visit (MCD-rPPG). The two Aurora-BP sets come from one dataset, so pooled estimates are exploratory, not independent validation. Aurora-BP $n$: usable wrist PPG (quality control differs from the 1,191 in the pressure comparisons). Sensitivity analyses, including systolic-pressure adjustment: Supplementary Table~\ref{tab:agegap-sens}; Hefei wrist-PPG gap and measured \cfpwv{}: Figure~\ref{fig:agegap}c.
\end{minipage}
\end{table}
"""
open(f"{P}/tab_agegap.tex", "w").write(HEAD + "\n".join(L) + TAIL)
# sensitivity
L = []
for fs in ["morphology + HR", "morphology only"]:
    for ln in ["ridge", "xgboost"]:
        for var in ["within-cohort CV", "trained on other cohorts"]:
            q = a[(a.features == fs) & (a.learner == ln) & (a.variant == var) & ~a.cohort.str.startswith("Hefei")]
            cells = []
            for c in ["MCD-rPPG", "PPG-BP", "VitalDB"]:
                h = q[(q.cohort == c) & q.outcome.str.startswith("hyper")]; s = q[(q.cohort == c) & q.outcome.str.startswith("SBP")]
                cells.append(f"{ci(s.est.iloc[0], s.lo.iloc[0], s.hi.iloc[0], 1)} & {ci(h.est.iloc[0], h.lo.iloc[0], h.hi.iloc[0])}")
            L.append(f"{fs}, {'ridge' if ln == 'ridge' else 'XGBoost'}, {'external model' if var.startswith('trained') else 'within-cohort'} & " + " & ".join(cells) + r" \\")
L.append(r"\midrule"); L.append(r"\multicolumn{10}{@{}l}{\textit{Pooled, random effects (exploratory)}} \\")
for sig in ["optical", "pressure"]:
    cells = []
    for st in ["set 1", "set 2"]:
        o = u[(u.signal == sig) & (u.set == st)]; s = o[o.outcome.str.startswith("SBP")].iloc[0]; h = o[o.outcome.str.startswith("hyper")].iloc[0]
        cells.append(f"{ci(s.est, s.lo, s.hi, 1)} & {ci(h.est, h.lo, h.hi)}")
    L.append(f"Aurora-BP {'wrist PPG' if sig == 'optical' else 'radial tonometry'} (ridge) & " + " & ".join(cells) + r" & & \\")
open(f"{P}/tab_agegap_sens.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{2.5pt}
\caption{Sensitivity analyses of the PPG vascular-age gap: learner, exclusion of heart rate, and an external age model trained on the pooled other finger cohorts (features standardised within cohort). Each cell: SBP (mmHg per SD gap) and hypertension (OR per SD gap), 95\% bootstrap CIs. Aurora-BP rows: columns are set~1 and set~2.}
\label{tab:agegap-sens}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{2}{c}{MCD-rPPG} & \multicolumn{2}{c}{PPG-BP} & \multicolumn{2}{c}{VitalDB} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Specification & SBP & Hypertension & SBP & Hypertension & SBP & Hypertension \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""); print("ok")
