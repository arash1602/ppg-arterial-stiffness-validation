"""tab_cross.tex (cross-cohort calibration) and tab_refit.tex (Hefei bootstrap refit). Usage: python make_tab_cross_refit.py <results_dir> <paper_dir>"""
import sys; import pandas as pd
R, P = sys.argv[1], sys.argv[2]
def g(v, d=2): return ("$-$" if round(v, d) < 0 else "") + f"{abs(v):.{d}f}"
x = pd.read_csv(f"{R}/cross_cohort_summary.csv"); nm = {"mcd": "MCD-rPPG", "ppgbp": "PPG-BP", "vitaldb": "VitalDB"}
L = []
for (tr, te), q in x.groupby(["train", "test"], sort=False):
    for c, lab in [("scratch", "real only"), ("dr", "DR pre-trained")]:
        r = q[q.condition == c].iloc[0]
        L.append(f"{nm[tr] + ' $\\rightarrow$ ' + nm[te] if c == 'scratch' else ''} & {lab} & {g(r.r)} & {g(r.R2)} & {r.mae:.1f} & {g(r.bias, 1)} & {int(r.common_lo)}--{int(round(r.common_hi))} ({r.n_common}) & {g(r.r_common)} & {g(r.R2_common)} & {r.mae_common:.1f} & {g(r.bias_common, 1)} \\\\")
open(f"{P}/tab_cross.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{2.6pt}
\caption{Cross-cohort transfer: ranking versus calibration. A network trained on all participants of one real cohort (from scratch, or after domain-randomised (DR) pre-training; seed-averaged predictions) applied unchanged to another. Left: all test recordings; right: test recordings within the 5th--95th percentile of the training cohort's ages (range in years, number of recordings). MAE and bias (predicted minus true) in years.}
\label{tab:cross}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llccccccccc@{}}
\toprule
 & & \multicolumn{4}{c}{All test recordings} & \multicolumn{5}{c}{Common age range} \\
\cmidrule(lr){3-6}\cmidrule(l){7-11}
Train $\rightarrow$ test & Training & $r$ & \RR{} & MAE & Bias & Range ($n$) & $r$ & \RR{} & MAE & Bias \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
h = pd.read_csv(f"{R}/hefei_bootstrap_refit.csv"); L = []
for _, r in h.iterrows():
    L.append(f"{'Ridge' if r.learner == 'ridge' else 'XGBoost'} & {'age' if r.baseline == 'age' else 'age, sex, height, weight, BMI'} & {int(r.B)} & {g(r.dR2_oob_mean)} ({g(r.lo)}, {g(r.hi)}) & {r.p_gt0:.2f} \\\\")
open(f"{P}/tab_refit.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{Hefei cohort, sensitivity analysis of the primary result: participant bootstrap with refitting. In each resample the models with and without the five wrist features were fitted on the bootstrap sample and evaluated on the out-of-bag participants ($n$ = 214; screened features, median imputation within the fit).}
\label{tab:refit}
\begin{tabular}{@{}llccc@{}}
\toprule
Learner & Baseline & Resamples & $\Delta$\RR{}, out-of-bag (95\% interval) & Share $>$ 0 \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
"""); print("ok")
