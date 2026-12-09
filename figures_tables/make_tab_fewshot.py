"""tab_draws.tex (repeated-draw few-shot, main text) and tab_dr_abl.tex (VitalDB fixed-subset replication and DR
leave-one-out ablation, appendix). Usage: python make_tab_fewshot.py <results_dir> <paper_dir>"""
import sys; import pandas as pd
R, P = sys.argv[1], sys.argv[2]
def f(v): return ("$-$" if round(v, 2) < 0 else ("$+$" if round(v, 2) > 0 else "")) + f"{abs(v):.2f}"
def g(v): return ("$-$" if round(v, 2) < 0 else "") + f"{abs(v):.2f}"
def ci(r): return f"{f(r.dR2)} ({g(r.ci_lo)}, {g(r.ci_hi)})"
b = pd.read_csv(f"{R}/fewshot_draws_bootstrap.csv"); nm = {"mcd": "MCD-rPPG", "ppgbp": "PPG-BP", "vitaldb": "VitalDB"}
L = []
for coh in ["mcd", "ppgbp", "vitaldb"]:
    for n in [24, 48, 120]:
        q = b[(b.cohort == coh) & (b.train_participants == n)].set_index("condition")
        L.append(f"{nm[coh] if n == 24 else ''} & {n} & {g(q.loc['dr', 'R2_scratch'])} & {ci(q.loc['lowpass'])} & {ci(q.loc['dr'])} & {int(q.loc['dr', 'draws_positive'])}/5 & {ci(q.loc['ssl'])} \\\\")
    if coh != "vitaldb": L.append(r"\addlinespace")
open(f"{P}/tab_draws.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{Few-shot age estimation with five independent age-stratified training draws per cohort and size (primary few-shot analysis). \RR{} from scratch: mean over draws; $\Delta$\RR{}: pre-trained minus scratch on the same participants, mean over draws with 95\% CI from 2,000 two-level bootstrap samples (draws and participants). Draws $>$0: number of draws in which domain-randomised pre-training improved \RR{}. Self-supervised: masked-reconstruction pre-training on real beats of the other cohorts (no simulation).}
\label{tab:draws}
\begin{tabular}{@{}llccccc@{}}
\toprule
Cohort & $n$ & \RR{}, scratch & Low-pass sim. & Domain-randomised sim. & Draws $>$0 & Self-supervised \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
a = pd.read_csv(f"{R}/fewshot_paired_bootstrap_all.csv")
def ci2(r): return f"{f(r.dR2)} ({g(r.ci_lo)}, {g(r.ci_hi)})"
L = [r"\multicolumn{4}{@{}l}{\emph{VitalDB, fixed subsets (three seeds), pre-trained minus scratch}}\\"]
v = a[(a.experiment == "vitaldb") & (a.reference == "scratch")]
for n in sorted(v.train_participants.unique()):
    q = v[v.train_participants == n].set_index("condition")
    L.append(f"$n$ = {n} & {ci2(q.loc['lowpass'])} & {ci2(q.loc['harmonised'])} & {ci2(q.loc['dr'])} \\\\")
L += [r"\midrule", r"\multicolumn{4}{@{}l}{\emph{MCD-rPPG ablation: randomisation without one step, minus full randomisation}}\\", r"Step removed & $n$ = 48 & $n$ = 120 & \\"]
m = a[a.experiment == "mcd_ablation"]
full = m[(m.condition == "dr") & (m.reference == "scratch")].set_index("train_participants")
L.append(f"(full randomisation minus scratch) & {ci2(full.loc[48])} & {ci2(full.loc[120])} & \\\\")
step = {"dr_no_warp": "time-warp", "dr_no_lowpass": "tissue/sensor low-pass", "dr_no_nonlin": "optical non-linearity", "dr_no_wander": "baseline wander", "dr_no_noise": "white noise", "dr_no_quant": "quantisation"}
for k, lab in step.items():
    q = m[(m.condition == k) & (m.reference == "dr")].set_index("train_participants")
    L.append(f"{lab} & {ci2(q.loc[48])} & {ci2(q.loc[120])} & \\\\")
open(f"{P}/tab_dr_abl.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{Fixed-subset few-shot experiments: replication in VitalDB and leave-one-out ablation of the domain-randomisation steps in MCD-rPPG. $\Delta$\RR{} of seed-averaged predictions with 95\% CIs from 2,000 paired participant-cluster bootstrap samples. Negative values in the ablation mean that removing the step lowered \RR{}.}
\label{tab:dr-abl}
\begin{tabular}{@{}lccc@{}}
\toprule
 & Low-pass & Harmonised & Domain-randomised \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
"""); print("ok")
