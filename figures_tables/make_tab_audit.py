"""Writes tab_audit.tex and tab_audit_lp.tex from results/audit_all_models.csv. Usage: python make_tab_audit.py <results_dir> <paper_dir>"""
import sys; import pandas as pd
R, P = sys.argv[1], sys.argv[2]
A = pd.read_csv(f"{R}/audit_all_models.csv")
def f(v): return ("$-$" if round(v, 2) < 0 else "") + f"{abs(v):.2f}"
def c(r, k): return f"{f(r[k + '_r'])} ({f(r[k + '_lo'])}, {f(r[k + '_hi'])})"
cite = {"IEEE Access 2025": "pilevar2025access", "ICRoM 2023": "pilevar2023icrom", "SIViP 2024": "pilevar2024sivip", "EMBC 2024": "pilevar2024embc", "IET WSS 2025": "pilevar2025iet", "ICCIA 2023": "pilevar2023iccia"}
d = A[A.variant == "bp"]; lines = []; prev = None
for _, r in d.iterrows():
    paper = f"{r.paper}~\\citep{{{cite[r.paper]}}}" if r.paper != prev else ""; prev = r.paper
    pub = r.published.replace("R2", "\\RR{}").replace("(digital variant)", "--")
    rep = r.reproduced.replace(" (3 seeds)", "").replace("±", "$\\pm$").replace("R2", "\\RR{}") + ("\\textsuperscript{a}" if r.key.startswith("iccia") else "")
    tgt = "\\cfpwv{}" if r.target == "cfPWV" else "age group"
    lines.append(f"{paper} & {r.model} & {tgt} & {pub} & {rep} & {c(r, 'mcd')} & {c(r, 'ppgbp')} & {c(r, 'vitaldb')} & {c(r, 'pooled')} \\\\")
tex = r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{2.4pt}
\caption{Audit of the twelve published PWDB-trained models (fourteen rows: the IEEE Access and ICCIA models on two sites). In silico: published value and our re-implementation (5-fold cross-validation or held-out test, as published). Real PPG: correlation of the unchanged model's output with age (95\% participant-cluster bootstrap CI), 0.5--10~Hz band-pass variant, outputs averaged over 8 beats per recording; for the seven deep networks, mean $\pm$ SD of in-silico accuracy over three training seeds, and real-data outputs averaged over the three seeds; pooled: random-effects (DerSimonian--Laird) Fisher-$z$ estimate across the three cohorts. Low-pass variant: Supplementary Table~\ref{tab:audit-lp}.}
\label{tab:audit}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lllcccccc@{}}
\toprule
 & & & \multicolumn{2}{c}{In silico} & \multicolumn{4}{c}{Real PPG: $r$ with age (95\% CI)} \\
\cmidrule(lr){4-5}\cmidrule(l){6-9}
Study & Model & Target & Published & Reproduced & MCD-rPPG ($n$ = 600) & PPG-BP (218) & VitalDB (357) & Pooled \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\par\smallskip\footnotesize \textsuperscript{a}Did not reproduce; the version with the beat packed to its true length is shown (Section~\ref{sec:audit}).
\end{table}
"""
open(f"{P}/tab_audit_full.tex", "w").write(tex.replace("\\label{tab:audit}", "\\label{tab:audit-full}").replace("\\caption{Audit of the twelve", "\\caption{Full results of the audit of the twelve"))
def pt(r, k):
    v = f(r[k + "_r"]); sig = (r[k + "_lo"] > 0) or (r[k + "_hi"] < 0)
    return f"\\textbf{{{v}}}" if sig else v
lines = []; prev = None
for _, r in d.iterrows():
    paper = f"{r.paper}~\\citep{{{cite[r.paper]}}}" if r.paper != prev else ""; prev = r.paper
    pub = r.published.replace("R2", "").replace("acc", "").replace("(digital variant)", "--").strip()
    rep = r.reproduced.replace(" (3 seeds)", "").replace("±", "$\\pm$").replace("R2", "").replace("acc", "").strip() + ("\\textsuperscript{a}" if r.key.startswith("iccia") else "")
    tgt = "\\cfpwv{}" if r.target == "cfPWV" else "age group"
    lines.append(f"{paper} & {r.model} & {tgt} & {pub} & {rep} & {pt(r, 'mcd')} & {pt(r, 'ppgbp')} & {pt(r, 'vitaldb')} & {c(r, 'pooled')} \\\\")
main = r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{2.6pt}
\caption{Audit of twelve published PWDB-trained model architectures (re-implemented and re-trained; fourteen rows: the IEEE Access and ICCIA models on two sites). In silico: published \RR{} (regressors) or accuracy (classifiers) and our re-implementation. Real PPG: correlation of the unchanged model's output with age, 0.5--10~Hz band-pass input; bold: 95\% participant-cluster bootstrap CI excludes zero (CIs in Supplementary Table~\ref{tab:audit-full}); pooled: random-effects (DerSimonian--Laird) estimate across the three cohorts (95\% CI). Age is not a substitute for measured \cfpwv{}.}
\label{tab:audit}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lllcccccc@{}}
\toprule
 & & & \multicolumn{2}{c}{In silico} & \multicolumn{4}{c}{Real PPG: $r$ with age} \\
\cmidrule(lr){4-5}\cmidrule(l){6-9}
Study & Model & Target & Published & Reproduced & MCD-rPPG & PPG-BP & VitalDB & Pooled (95\% CI) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\par\smallskip\footnotesize \textsuperscript{a}Did not reproduce; shown for completeness (Section~\ref{sec:audit}). $n$: MCD-rPPG 600 participants, PPG-BP 218, VitalDB 357.
\end{table}
"""
open(f"{P}/tab_audit.tex", "w").write(main)
d = A[A.variant == "lp"]; lines = []; prev = None
for _, r in d.iterrows():
    paper = r.paper if r.paper != prev else ""; prev = r.paper
    lines.append(f"{paper} & {r.model} & {c(r, 'mcd')} & {c(r, 'ppgbp')} & {c(r, 'vitaldb')} & {c(r, 'pooled')} \\\\")
tex = r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Audit of the published models with the low-pass variant of the real input (12~Hz low-pass and per-beat detrending, closest to the clean PWDB beats). Correlation of model output with age (95\% participant-cluster bootstrap CI).}
\label{tab:audit-lp}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llcccc@{}}
\toprule
Study & Model & MCD-rPPG & PPG-BP & VitalDB & Pooled \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(f"{P}/tab_audit_lp.tex", "w").write(tex); print("ok")
