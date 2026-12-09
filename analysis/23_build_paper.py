"""Fill manuscript templates from result files and compile the PDF.
Usage: python 23_build_paper.py <results_dir> <paper_dir> <out_pdf_name>"""
import sys, json, re, subprocess, shutil
from pathlib import Path
R, P, NAME = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
V = json.load(open(R / "dl_values.json")) if (R / "dl_values.json").exists() else {}
def f2(x, signed=False):
    if x is None: return "\\TBD{pending}"
    s = f"{x:.2f}"; s = s.replace("-", "$-$") if x < 0 else s
    return s
def f1(x): return "\\TBD{pending}" if x is None else f"{x:.1f}"
sub = {}
for key, pre in [("cnn_bilstm_attn", "bl"), ("cnn1d", "c")]:
    for e, tag in [("E0 sim->sim", "E0"), ("E2 sim->real", "E2"), ("E1 real->real", "E1"), ("E3 sim-pretrain->real", "E3")]:
        v = V.get(f"{key}|{e}", {})
        sub[f"{pre}_{tag}_r"] = f2(v.get("r")); sub[f"{pre}_{tag}_R2"] = f2(v.get("R2")); sub[f"{pre}_{tag}_MAE"] = f1(v.get("MAE"))
        sub[f"{pre}_{tag}_ro"] = f2(v.get("r_overlap"))
        ns = v.get("n_seeds", 0) or 0
        def rng(m, lo, hi, fmt=f2):
            return fmt(v.get(m)) + (f" (range {fmt(v.get(lo))} to {fmt(v.get(hi))})" if ns > 1 else "")
        sub[f"{pre}_{tag}_rr"] = rng("r", "r_min", "r_max"); sub[f"{pre}_{tag}_R2r"] = rng("R2", "R2_min", "R2_max")
        sub[f"{pre}_{tag}_MAEr"] = rng("MAE", "MAE_min", "MAE_max", f1); sub[f"{pre}_{tag}_ror"] = rng("r_overlap", "ro_min", "ro_max")
        sub[f"{pre}_{tag}_R2omax"] = f2(v.get("R2o_max")); sub[f"{pre}_{tag}_ns"] = str(ns)
for t in ["E0", "E1", "E3"]: sub[f"{t}_R2"] = sub[f"bl_{t}_R2"]
lc = V.get("learning_curve")
if lc:
    import pandas as pd
    l = pd.DataFrame(lc); a = l.pivot(index="fraction", columns="condition", values="R2")
    small = a.index.min(); n_small = int(l[l.fraction == small].n.iloc[0])
    sub["LC_RESULTS"] = (f"In the learning curve (Figure~\\ref{{fig:lc}}), pre-training changed \\RR{{}} from {f2(a.loc[small,'scratch'])} to "
                         f"{f2(a.loc[small,'sim-pretrained'])} with {n_small} training participants per fold and from {f2(a.loc[1.0,'scratch'])} to "
                         f"{f2(a.loc[1.0,'sim-pretrained'])} with all of them.")
    sub["LEARNING_CURVE"] = sub["LC_RESULTS"].replace("In the learning curve", "Across the learning curve")
else:
    sub["LC_RESULTS"] = "\\TBD{learning-curve results pending}"; sub["LEARNING_CURVE"] = "\\TBD{learning-curve results pending}"
sub.setdefault("DL_HARM_NOTE", "(their simulated training beats were low-pass filtered only; a re-run with harmonised beats is pending)")
for tpl in (P / "src").glob("*.tpl"):
    s = tpl.read_text()
    for k, v in sub.items(): s = s.replace(f"%%{k}%%", v)
    left = re.findall(r"%%[A-Za-z0-9_]+%%", s)
    if left: print("UNFILLED in", tpl.name, set(left))
    (P / (tpl.stem + ".tex")).write_text(s)
if not (P / "tab_dl.tex").exists(): (P / "tab_dl.tex").write_text("")
for cmd in [["pdflatex", "-interaction=nonstopmode", "paper.tex"], ["bibtex", "paper"], ["pdflatex", "-interaction=nonstopmode", "paper.tex"], ["pdflatex", "-interaction=nonstopmode", "paper.tex"]]:
    r = subprocess.run(cmd, cwd=P, capture_output=True, text=True)
log = (P / "paper.log").read_text(errors="ignore")
print("undefined refs:", sorted(set(re.findall(r"(?:Reference|Citation) `([^']+)' .*undefined", log))))
print("errors:", [l for l in log.splitlines() if l.startswith("!")][:10])
shutil.copy(P / "paper.pdf", P / NAME); print("built", NAME)
