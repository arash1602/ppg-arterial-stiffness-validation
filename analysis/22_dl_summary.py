"""Summarise the GPU deep-learning runs (summary.csv [+ learning_curve.csv]) into a table, a values file and
the manuscript placeholders. Usage: python 22_dl_summary.py <dl_results_dir> <results_dir> <paper_dir>"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd

DL, R, P = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
d = pd.read_csv(DL / "summary.csv"); d = d[~d.subset.str.contains("fold0")]
d.to_csv(R / "dl_summary.csv", index=False)
EXPS = [("E0 sim->sim", "Sim $\\rightarrow$ sim"), ("E2 sim->real", "Sim $\\rightarrow$ real"),
        ("E1 real->real", "Real $\\rightarrow$ real"), ("E3 sim-pretrain->real", "Sim pre-train $\\rightarrow$ real")]
MODELS = [("cnn_bilstm_attn", "CNN--BiLSTM--att."), ("cnn1d", "1D CNN")]
V = {}
def m(v): return f"{(0.0 if round(v, 2) == 0 else v):.2f}".replace("-", "$-$")
def cell(x):
    if len(x) == 0: return "--"
    s = m(x.r.mean())
    if len(x) > 1: s += f" ({m(x.r.min())}, {m(x.r.max())})"
    return s
def cellR2(x): return "--" if len(x) == 0 else m(x.R2.mean())
def cellMAE(x): return "--" if len(x) == 0 else f"{x.MAE.mean():.1f}"
rows = []
for mn, ml in MODELS:
    for i, (e, el) in enumerate(EXPS):
        sub = "sim" if e.startswith("E0") else "all"
        x = d[(d.model == mn) & (d.experiment == e) & (d.subset == sub)]
        xo = d[(d.model == mn) & (d.experiment == e) & (d.subset == "age 25-75")]
        V[f"{mn}|{e}"] = dict(n_seeds=int(len(x)), r=float(x.r.mean()) if len(x) else None, R2=float(x.R2.mean()) if len(x) else None,
                              MAE=float(x.MAE.mean()) if len(x) else None, r_overlap=float(xo.r.mean()) if len(xo) else None,
                              r_min=float(x.r.min()) if len(x) else None, r_max=float(x.r.max()) if len(x) else None,
                              R2_min=float(x.R2.min()) if len(x) else None, R2_max=float(x.R2.max()) if len(x) else None,
                              MAE_min=float(x.MAE.min()) if len(x) else None, MAE_max=float(x.MAE.max()) if len(x) else None,
                              ro_min=float(xo.r.min()) if len(xo) else None, ro_max=float(xo.r.max()) if len(xo) else None,
                              R2o_max=float(xo.R2.max()) if len(xo) else None)
        rows.append(f"{ml if i == 0 else ''} & {el} & {len(x)} & {cell(x)} & {cellR2(x)} & {cellMAE(x)} & {cell(xo) if len(xo) else '--'} & {cellR2(xo)} \\\\")
    rows.append("\\addlinespace")
tab = r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Age estimation from single finger-PPG beats with deep models. Simulated: PWDB digital PPG, 12~Hz low-pass, 100~Hz, 30~dB noise (34,992 beats; not band-passed like the real beats, see text); real: MCD-rPPG (38,368 beats, 1,199 recordings, predictions averaged per recording). $r$: mean over seeds (range). 25--75 y: the 100 real recordings within the PWDB age range, where \RR{} is negative even for models trained on real data because those models, trained mostly on 18--22-year-olds, compress predictions for older participants. Simulated $\rightarrow$ simulated values are per noise realisation (beat).}
\label{tab:dl}
\begin{tabular}{@{}llcccccc@{}}
\toprule
Model & Train $\rightarrow$ test & Seeds & $r$ & \RR{} & MAE (y) & $r$, 25--75 y & \RR{}, 25--75 y \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}"""
(P / "tab_dl.tex").write_text(tab)
lc = DL / "learning_curve.csv"
if lc.exists():
    l = pd.read_csv(lc); l.to_csv(R / "learning_curve.csv", index=False)
    V["learning_curve"] = l.groupby(["fraction", "condition"]).agg(R2=("R2", "mean"), r=("r", "mean"), MAE=("MAE", "mean"),
                                                                   n=("train_subjects_per_fold", "mean")).reset_index().to_dict("records")
json.dump(V, open(R / "dl_values.json", "w"), indent=2)
print(tab); print(json.dumps({k: v for k, v in V.items() if k != "learning_curve"}, indent=1))
