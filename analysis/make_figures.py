"""Publication figures from result CSVs. Usage: python make_figures.py <results_dir> <fig_dir>"""
import sys
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = Path(sys.argv[1]), Path(sys.argv[2]); F.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "savefig.bbox": "tight"})
SIM, REAL = "In silico (PWDB)", "In vivo (Hefei)"

def style(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)

# ---- Fig 2: incremental value over demographics
d = pd.read_csv(R / "matched_incremental_value.csv")
d["what"] = np.where(d.comparison.str.contains("morphology"), "+ wrist morphology\n(single site)", "+ finger–toe timing\n(two sites)")
d["src"] = np.where(d.dataset.str.contains("silico"), SIM, REAL)
fig, ax = plt.subplots(figsize=(4.2, 3.0))
groups = ["+ wrist morphology\n(single site)", "+ finger–toe timing\n(two sites)"]
x = np.arange(2); w = 0.34
for k, (src, col) in enumerate([(SIM, BLUE), (REAL, ORANGE)]):
    s = d[d.src == src].set_index("what").loc[groups]
    xs = x + (k - 0.5) * (w + 0.03)
    ax.bar(xs, s.dR2, w, color=col, label=src, zorder=2)
    ax.errorbar(xs, s.dR2, yerr=[s.dR2 - s.ci_lo, s.ci_hi - s.dR2], fmt="none", ecolor=INK2, lw=1, capsize=3, zorder=3)
    for xi, v, top in zip(xs, s.dR2, s.ci_hi):
        ax.text(xi, top + 0.008, f"{v:+.2f}", ha="center", va="bottom", fontsize=8, color=INK)
ax.axhline(0, color=AXIS, lw=1); ax.set_xticks(x, groups); ax.set_ylabel("ΔR² over demographics (95% CI)")
ax.set_ylim(-0.08, 0.36); style(ax); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
fig.savefig(F / "fig2_incremental_value.png"); plt.close(fig)

# ---- Fig 3: per-feature age-adjusted correlation, silico vs vivo
c = pd.read_csv(R / "matched_feature_correlations.csv")
names = {"ft_dt": "Finger–toe ΔT", "k": "K", "ct": "Crest time", "ctr": "Crest-time ratio", "mtt": "MTT", "hr": "Heart rate"}
order = ["ft_dt", "k", "ct", "ctr", "mtt", "hr"]
p = c.pivot(index="feature", columns="dataset", values="partial_r_age").loc[order]
fig, ax = plt.subplots(figsize=(4.6, 3.2))
y = np.arange(len(order)); h = 0.36
for k, (col_name, col, lab) in enumerate([(p.columns[0], BLUE, SIM), (p.columns[1], ORANGE, REAL)]):
    ax.barh(y + (k - 0.5) * (h + 0.03), p[col_name], h, color=col, label=lab, zorder=2)
ax.axvline(0, color=AXIS, lw=1); ax.set_yticks(y, [names[o] for o in order]); ax.invert_yaxis()
ax.set_xlabel("Partial correlation with cfPWV (adjusted for age)"); ax.set_xlim(-0.8, 0.6); style(ax, "x")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=8)
fig.savefig(F / "fig3_feature_transfer.png"); plt.close(fig)

# ---- Fig 4: sampling rate - feature agreement with 500 Hz (noise-free and 30 dB)
s = pd.read_csv(R / "sim_sampling_rate_features.csv")
lab = {"k": "K", "max_upslope": "Max upslope", "ct": "Crest time", "ctr": "Crest-time ratio", "agi": "Aging index",
       "mtt": "MTT", "d/a": "d/a", "t_b": "t(b)", "e/a": "e/a", "t_e": "t(e)", "t_c": "t(c)", "b/a": "b/a", "c/a": "c/a", "t_d": "t(d)"}
q = s[s.condition.isin(["100 Hz, 30 dB SNR", "30 Hz, 30 dB SNR"])].pivot(index="feature", columns="condition", values="r_vs_500Hz")
q = q.sort_values("100 Hz, 30 dB SNR", ascending=False)
fig, ax = plt.subplots(figsize=(4.6, 4.0))
y = np.arange(len(q)); h = 0.36
for k, (cond, col, l) in enumerate([("100 Hz, 30 dB SNR", BLUE, "100 Hz (MCD-rPPG contact PPG)"), ("30 Hz, 30 dB SNR", ORANGE, "30 Hz (video-frame-synced PPG)")]):
    ax.barh(y + (k - 0.5) * (h + 0.03), q[cond], h, color=col, label=l, zorder=2)
ax.axvline(0, color=AXIS, lw=1); ax.axvline(0.8, color=MUTED, lw=0.8, ls=(0, (3, 3)))
ax.text(0.81, len(q) - 0.4, "r = 0.8", color=MUTED, fontsize=7, ha="left", va="bottom")
ax.set_yticks(y, [lab.get(i, i) for i in q.index]); ax.invert_yaxis(); ax.set_xlim(-0.35, 1.05)
ax.set_xlabel("Agreement with 500 Hz value (Pearson r), 30 dB SNR"); style(ax, "x")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=1, fontsize=7.5)
fig.savefig(F / "fig4_sampling_rate.png"); plt.close(fig)
print("ok")

# ---- Fig 4 (new): feature-age correlation, simulated vs real MCD-rPPG finger PPG (identical extraction)
sh = pd.read_csv(R / "sim_vs_mcd_feature_shift.csv", index_col=0)
lab2 = {"ct": "Crest time", "ctr": "Crest-time ratio", "k": "K", "mtt": "MTT", "max_upslope": "Max upslope",
        "b/a": "b/a", "t_b": "t(b)", "c/a": "c/a", "t_c": "t(c)", "hr_ppg": "Heart rate"}
sh = sh.drop(index=[i for i in sh.index if i == "hr_ppg"])
sh = sh.reindex(sh.r_age_sim.sort_values().index)
fig, ax = plt.subplots(figsize=(4.6, 3.6))
y = np.arange(len(sh)); h = 0.36
ax.barh(y - (h + 0.03) / 2, sh.r_age_sim, h, color=BLUE, label="In silico (PWDB digital PPG, 100 Hz)", zorder=2)
ax.barh(y + (h + 0.03) / 2, sh.r_age_real, h, color=ORANGE, label="In vivo (MCD-rPPG finger PPG, 100 Hz)", zorder=2)
ax.axvline(0, color=AXIS, lw=1); ax.set_yticks(y, [lab2[i] for i in sh.index]); ax.invert_yaxis()
ax.set_xlabel("Correlation with age"); ax.set_xlim(-0.85, 0.65); style(ax, "x")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1, fontsize=7.5)
fig.savefig(F / "fig5_age_feature_transfer.png"); plt.close(fig)
print("fig5 ok")
