"""Writes tab_factorial.tex from results/pwdb_factorial_summary.csv and pwdb_factorial_coefficients.csv.
Usage: python make_tab_factorial.py <results_dir> <paper_dir>"""
import sys; import pandas as pd
R, P = sys.argv[1], sys.argv[2]
s = pd.read_csv(f"{R}/pwdb_factorial_summary.csv").set_index("model"); L = pd.read_csv(f"{R}/pwdb_factorial_coefficients.csv"); c = L.pivot(index="factor", columns="model", values="response_model"); c["TRUE cfPWV"] = L[L.model == "access_radial"].set_index("factor").response_true
td = L.groupby("factor").apply(lambda g: (g.response_true.min(), g.response_true.max()))
def f(v): return ("$-$" if round(v, 2) < 0 else "") + f"{abs(v):.2f}"
name = {"access_radial": "XGBoost, radial~\\citep{pilevar2025access}", "access_digital": "XGBoost, digital", "sivip_1d": "CNN--BiLSTM, 1D~\\citep{pilevar2024sivip}",
        "sivip_spec": "CNN--BiLSTM, spectrogram", "embc_resnet18": "ResNet-18~\\citep{pilevar2024embc}"}
fac = ["PWV", "MBP", "DIA", "HR", "LVET", "SV"]
rows = [f"{name[m]} & {int(s.loc[m, 'n']):,} & {s.loc[m, 'R2']:.3f} & {s.loc[m, 'r_within_age_mean']:.3f} & " + " & ".join(f(c.loc[x, m]) for x in fac) + r" \\" for m in name if m in s.index]
tex = r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{What the published \cfpwv{} models learned within PWDB. PWDB varies six parameters at $-$1, 0 and $+$1 SD in a full factorial design at each age. Out-of-sample predictions (XGBoost: 5-fold out-of-fold, all 4,374 virtual subjects; deep networks: held-out test set of the saved seed-0 models, 876 subjects) were correlated with the simulated \cfpwv{} within each age, and regressed on the six coded factors with age fixed effects (response in \ms{} per SD); the last row gives the same regression for the true \cfpwv{}, the response of a perfect estimator.}
\label{tab:factorial}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lccccccccc@{}}
\toprule
Model & $n$ & \RR{} & $r$ within age & Stiffness & Mean pressure & Diameter & Heart rate & Ejection time & Stroke vol. \\
\midrule
""" + "\n".join(rows) + "\n" + r"\addlinespace True \cfpwv{} & & & & " + " & ".join(f(c.loc[x, "TRUE cfPWV"]) for x in fac) + r""" \\
\bottomrule
\end{tabular}}
\end{table}
"""
open(f"{P}/tab_factorial.tex", "w").write(tex); print("ok")
