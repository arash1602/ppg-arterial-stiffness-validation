"""Supplementary tables added in revision: blood-pressure subset (tab_bp), signature robustness (tab_sigrob),
experiment reconciliation (tab_recon). Usage: python make_tab_rev.py <results_dir> <paper_dir>"""
import sys; import pandas as pd, numpy as np
R, P = sys.argv[1], sys.argv[2]
def f(v, d=2): return ("$-$" if round(v, d) < 0 else "") + f"{abs(v):.{d}f}"
b = pd.read_csv(f"{R}/hefei_bp_subset.csv")
rows = "\n".join(f"{r.baseline} & {r.added} & {f(r.R2_base)} & {f(r.R2_full)} & {f(r.dR2_fold)} ({f(r.ci_lo)}, {f(r.ci_hi)}) & {r.p:.2f} \\\\" for _, r in b.iterrows())
open(f"{P}/tab_bp.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize
\caption{Hefei participants with recorded blood pressure ($n$ = 63; exploratory): increment in \RR{} for \cfpwv{} from the five wrist features (HR, CT, CTR, K, MTT) over baselines that include blood pressure, and from systolic blood pressure (SBP) over age or demographics. Ridge regression, 10 $\times$ 10-fold cross-validation, Nadeau--Bengio corrected 95\% CI, same screening as the primary analysis. MAP: mean arterial pressure.}
\label{tab:bp}
\begin{tabular}{@{}llcccc@{}}
\toprule
Baseline & Added & \RR{} baseline & \RR{} full & \dRR{} (95\% CI) & $p$ \\
\midrule
""" + rows.replace("demographics + SBP + DBP", "demographics + SBP + DBP").replace("age + SBP", "age + SBP") + r"""
\bottomrule
\end{tabular}
\end{table}
""")
s = pd.read_csv(f"{R}/signature_adjusted.csv"); am = pd.read_csv(f"{R}/signature_age_matched.csv")
names = {"ct": "Crest time", "ctr": "Crest-time ratio", "mtt": "MTT", "k": "K", "max_upslope": "Maximum upslope", "b/a": "$b/a$", "t_b": "$t(b)$", "c/a": "$c/a$", "t_c": "$t(c)$"}
coh = ["PWDB", "MCD-rPPG", "PPG-BP", "VitalDB", "NUS"]
lines = []
for spec, lab in [("25-68 y, adj. HR + sex", "25--68 y, adjusted for heart rate and sex"), ("25-68 y, adj. HR + sex + SBP", "25--68 y, adjusted for heart rate, sex and SBP")]:
    lines.append(r"\multicolumn{6}{@{}l}{\emph{" + lab + r"}} \\")
    t = s[s.spec == spec].pivot_table(index="feature", columns="cohort", values="r")
    for k, n in names.items():
        lines.append(n + " & " + " & ".join(f(t.loc[k, c]) if (c in t and pd.notna(t.loc[k, c])) else "--" for c in coh) + r" \\")
    lines.append(r"\addlinespace")
nn = s[s.spec == "25-68 y, adj. HR + sex"].groupby("cohort").n_participants.max()
lines.append(r"Participants in range & " + " & ".join(f"{int(nn[c]):,}" for c in coh) + r" \\")
lines.append(r"\addlinespace" + "\n" + r"\multicolumn{6}{@{}l}{\emph{Age-matched subsamples, 7 per band in 25--34, 35--44, 45--54, 55--68 y (mean of 200 draws; 2.5th--97.5th percentile)}} \\")
for k in ["ctr", "k", "max_upslope", "b/a", "c/a"]:
    cells = ["--", "--"]
    for c in ["PPG-BP", "VitalDB", "NUS"]:
        r = am[(am.cohort == c) & (am.feature == k)].iloc[0]; cells.append(f"{f(r.r)} ({f(r.lo)}, {f(r.hi)})")
    lines.append(names[k] + " & " + " & ".join(cells) + r" \\")
open(f"{P}/tab_sigrob.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Robustness of the feature--age patterns to age composition and covariates. Partial correlations with age within the common age range (PWDB adjusted for heart rate only; NUS unadjusted, no covariates released; SBP available in MCD-rPPG, PPG-BP and VitalDB ($n$ = 186)), and correlations in age-matched subsamples. MCD-rPPG has too few participants above 25 years for age-matched subsamples.}
\label{tab:sigrob}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lccccc@{}}
\toprule
Feature & PWDB & MCD-rPPG & PPG-BP & VitalDB & NUS \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
open(f"{P}/tab_recon.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Reconciliation of the deep-learning transfer experiments with the CNN--BiLSTM--attention network on MCD-rPPG. All use the same network, optimiser (Adam, $10^{-3}$; fine-tuning $3\times10^{-4}$), batch size (64), stopping rule (patience 15, at most 150 epochs), real beat format and five subject-disjoint folds; each row is a separate training run with its own random initialisation and validation draws.}
\label{tab:recon}
\begin{tabularx}{\linewidth}{@{}p{3.1cm}p{2.6cm}p{3.6cm}X@{}}
\toprule
Experiment (script) & Simulated source & Real training set; validation & Result (mean over 3 seeds; range) \\
\midrule
Section~\ref{sec:dl}, Supp.\ Table~\ref{tab:dl} (\texttt{train\_dl.py}) & low-pass & all training participants of each fold; 10\% of training participants & zero-shot $r$ $-$0.21 ($-$0.35, 0.02); pre-training vs scratch \dRR{} $-$0.04 ($-$0.07, $-$0.004)$^\dagger$ \\
Section~\ref{sec:sim-useful}, few-shot (\texttt{sim2real.py}) & low-pass, harmonised, DR & 24, 48, 120 or 480 (all) participants, identical subsets for all conditions; 15\% & zero-shot (low-pass) $r$ $-$0.12 ($-$0.19, $-$0.06); low-pass pre-training at 480: \dRR{} $+$0.04 ($-$0.01, 0.08)$^\dagger$ \\
Table~\ref{tab:zeroshot} (\texttt{sim2real.py --zero\_only}) & low-pass, harmonised, DR & none (zero-shot); external cohorts added & zero-shot (low-pass) $r$ $-$0.12 ($-$0.18, $-$0.03) \\
Harmonised check (\texttt{train\_dl\_harmonised.py}) & harmonised & as \texttt{train\_dl.py} & zero-shot $r$ $-$0.11 ($-$0.20, $-$0.02)$^\dagger$; \dRR{} $-$0.03 ($-$0.07, 0.01)$^\dagger$ \\
\midrule
\multicolumn{3}{@{}l}{All nine low-pass zero-shot runs} & $r$ mean $-$0.15 (range $-$0.35 to 0.02) \\
\bottomrule
\end{tabularx}
\par\smallskip\footnotesize $^\dagger$95\% CI from 2,000 participant-cluster bootstrap samples of seed-averaged predictions.
\end{table}
""")
print("ok")
# ---- heart rate vs morphology ablation and residual learning (v8)
a = pd.read_csv(f"{R}/hefei_hr_morphology_ablation.csv")
lines = []
for arm in ["in vivo", "in silico"]:
    lines.append(r"\multicolumn{6}{@{}l}{\emph{" + ("Hefei cohort ($n$ = 214; 10 $\\times$ 10-fold CV)" if arm == "in vivo" else "PWDB (3 $\\times$ 10-fold CV)") + r"}} \\")
    for _, r in a[a.arm == arm].iterrows():
        lab = r.added.replace("B + HR", "+ HR").replace("C + 4 morphology", "+ 4 morphology").replace("D + HR + 4 morphology", "+ HR + 4 morphology").replace("E + 4 morphology", "+ 4 morphology")
        bl = r.baseline.replace("A age", "age").replace("B age + HR", "age + HR")
        lines.append(f"{bl} & {lab} & {r.learner.replace('xgboost', 'XGBoost')} & {f(r.R2_base)} & {f(r.R2_full)} & {f(r.dR2_fold)} ({f(r.ci_lo)}, {f(r.ci_hi)}) \\\\")
    lines.append(r"\addlinespace")
open(f"{P}/tab_hrmorph.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Heart rate (HR) versus waveform morphology (crest time, crest-time ratio, K and MTT): increment in \RR{} for \cfpwv{} over each baseline, with identical folds for all models (per-fold SSE-based \dRR{}, Nadeau--Bengio corrected 95\% CI). Demographics: age, sex, height, weight and BMI.}
\label{tab:hrmorph}
\begin{tabular}{@{}llccccc@{}}
\toprule
Baseline & Added & Learner & \RR{} baseline & \RR{} full & \dRR{} (95\% CI) \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
rr = pd.read_csv(f"{R}/hefei_residual_learning.csv")
lines = []; seen = set()
for (smp, lr), g in rr.groupby(["sample", "residual_learner"], sort=False):
    for _, r in g.iterrows():
        if r.model == "clinical":
            if smp in seen: continue
            seen.add(smp)
        dd = f"{f(r.dR2)} ({f(r.lo)}, {f(r.hi)})" if r.model != "clinical" else ""
        lines.append(f"{smp if r.model == 'clinical' else ''} & {r.model}{' (' + ('ridge' if lr == 'ridge' else 'XGBoost') + ')' if r.model != 'clinical' else ''} & {f(r.R2)} & {f(r.MAE)} & {f(r.RMSE)} & $\\pm${f(r.LoA)} & {100 * r.within1:.0f}\\% & {dd} \\\\")
open(f"{P}/tab_resid.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{2.6pt}
\caption{Residual learning in the Hefei cohort: a clinical model (ridge; demographics, and in the blood-pressure subset also systolic and diastolic pressure) fitted in each training fold, plus a model of the training-fold residual (from inner 5-fold out-of-fold clinical estimates) on the five wrist features. Means over 10 repeats of 10-fold CV; LoA: half-width of the 95\% limits of agreement; within 1~m/s: share of participants with absolute error $\leq$ 1.0~m/s, the tolerable-error reference of the 2024 validation recommendations~\citep{spronck2024}; \dRR{}: increment over the clinical model with Nadeau--Bengio 95\% CI.}
\label{tab:resid}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}llcccccc@{}}
\toprule
Sample & Model & \RR{} & MAE (m/s) & RMSE (m/s) & LoA (m/s) & Within 1~m/s & \dRR{} (95\% CI) \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
print("v8 tables ok")
# ---- Aurora-BP sensitivity and paired analysis
sens = {t: pd.read_csv(f"{R}/aurora_sensitivity_{t}.csv") for t in ["auscultatory", "oscillometric"]}; pws = pd.read_csv(f"{R}/pwdb_sensitivity.csv")
names2 = {"ct": "Crest time", "ctr": "Crest-time ratio", "k": "K", "max_upslope": "Maximum upslope", "b/a": "$b/a$\\textsuperscript{a}", "c/a": "$c/a$\\textsuperscript{a}"}
def cell(df, sig, k):
    x = df[(df.signal == sig) & (df.feature == k)]; prim = x[(x["filter"] == "bp 0.5-10 Hz") & (x.deriv_window == "50 ms")].r.iloc[0]
    return f"{f(prim)} [{f(x.r.min())}, {f(x.r.max())}]"
lines = []
for sig, lab in [("pressure", "Radial pressure pulse"), ("optical", "PPG")]:
    lines.append(r"\multicolumn{4}{@{}l}{\emph{" + lab + r"}} \\")
    for k, n in names2.items(): lines.append(f"{n} & {cell(pws, sig, k)} & {cell(sens['auscultatory'], sig, k)} & {cell(sens['oscillometric'], sig, k)} \\\\")
    lines.append(r"\addlinespace")
open(f"{P}/tab_aurora_sens.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Sensitivity of the feature--age correlations to preprocessing: primary processing (0.5--10~Hz band-pass, 5-sample derivative smoothing at 100~Hz) and, in brackets, the range over five variants (0.5--8, 0.5--15~Hz band-pass, 12~Hz low-pass with detrending, and a 9-sample derivative window). PWDB: simulated radial pressure and radial PPG; Aurora-BP: measured radial pressure and wrist PPG.}
\label{tab:aurorasens}
\begin{tabular}{@{}lccc@{}}
\toprule
Feature & PWDB & Aurora-BP set 1 & Aurora-BP set 2 \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}
\par\smallskip\footnotesize \textsuperscript{a}For the pressure pulse, ratios of second-derivative waves computed with the SDPPG algorithm; they are mathematically analogous to, but not physiologically equivalent to, the SDPPG indices of PPG.
\end{table}
""")
pa = {t: pd.read_csv(f"{R}/aurora_paired_{t}.csv") for t in ["auscultatory", "oscillometric"]}
names3 = {"ct": "Crest time (s)", "ctr": "Crest-time ratio", "k": "K", "max_upslope": "Maximum upslope (1/s)"}
lines = []
for k, n in names3.items():
    cells = []
    for t in ["auscultatory", "oscillometric"]:
        x = pa[t][pa[t].feature == k]; md = x.mean_diff.iloc[0]; sd = x.sd_diff.iloc[0]
        def g(v, cv):
            r = x[(x.versus == v) & (x.adjusted_for == cv)].iloc[0]; return f"{f(r.partial_r)} ({f(r.lo)}, {f(r.hi)})"
        cells += [f"{md:+.3f} ({sd:.3f})".replace("-", "$-$").replace("+", "$+$"), g("age", "hr+male"), g("age", "hr+male+q_optical+ppg_pressure_xcorr"), g("sbp", "age+hr+male")]
    lines.append(n + " & " + " & ".join(cells[:4]) + r" \\" + "\n" + r"\quad set 2 & " + " & ".join(cells[4:]) + r" \\")
open(f"{P}/tab_aurora_paired.tex", "w").write(r"""\begin{table}[!htbp]
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\caption{Paired comparison of simultaneously recorded wrist PPG and radial pressure pulses in Aurora-BP (set 1, first row: 662 participants; set 2, second row: 529). Difference: optical minus pressure, mean (SD). Partial correlations of the difference with age (adjusted for heart rate and sex; and additionally for optical quality and PPG--pressure waveform correlation) and with systolic pressure (adjusted for age, heart rate and sex); 95\% participant-bootstrap CIs.}
\label{tab:aurorapaired}
\resizebox{\linewidth}{!}{%
\begin{tabular}{@{}lcccc@{}}
\toprule
Feature (set 1 / set 2) & Optical $-$ pressure & vs age & vs age (+ quality) & vs SBP \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
print("aurora tables ok")
