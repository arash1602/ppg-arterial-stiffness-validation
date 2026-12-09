"""tab_seeds.tex: per-seed real-data correlations of the seven deep networks. Usage: python make_tab_seeds.py <results_dir> <paper_dir>"""
import sys; import pandas as pd
R, P = sys.argv[1], sys.argv[2]
d = pd.read_csv(f"{R}/audit_seed_range.csv"); d = d[d.variant == "bp"]; a = pd.read_csv(f"{R}/audit_all_models.csv"); a = a[a.variant == "bp"].set_index("key")
def g(v): return ("$-$" if round(v, 2) < 0 else "") + f"{abs(v):.2f}"
nm = {"sivip_1d": "SIViP CNN--BiLSTM, 1D~\\citep{pilevar2024sivip}", "sivip_spec": "SIViP CNN--BiLSTM, spectrogram", "embc_resnet18": "EMBC ResNet-18~\\citep{pilevar2024embc}", "iet_mlp": "IET MLP~\\citep{pilevar2025iet}", "iet_cnn1d": "IET 1D CNN", "iet_cnn2d": "IET 2D CNN", "iet_vgg16": "IET VGG-16"}
L = []
for k, n in nm.items():
    cells = []
    for c in ["mcd", "ppgbp", "vitaldb"]:
        q = d[(d.key == k) & (d.cohort == c)].sort_values("seed"); cells.append(", ".join(g(v) for v in q.r) + f" [{g(a.loc[k, c + '_r'])}]")
    L.append(f"{n} & {a.loc[k, 'reproduced'].replace(' (3 seeds)', '').replace('±', '$\\pm$').replace('R2', '\\RR{}')} & " + " & ".join(cells) + r" \\")
open(f"{P}/tab_seeds.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Training-seed variability of the seven deep networks: in-silico accuracy (mean $\pm$ SD over seeds 0--2) and correlation of the output with age on real PPG for each seed (band-pass variant); in brackets, the correlation of the seed-averaged output used in Table~\ref{tab:audit}.}
\label{tab:seeds}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
Model & In silico & MCD-rPPG & PPG-BP & VitalDB \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""); print("ok")
