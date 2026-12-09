"""All manuscript figures, generated from the result files.
Usage: python make_figs.py <results_dir> <pwdb_dir> <out_dir> [fig names...]"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R, P, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
ONLY = set(sys.argv[4:])
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "violet": "#6250d6", "red": "#e34948",
     "green": "#008300", "magenta": "#e87ba4"}
SIM, REAL = C["blue"], C["orange"]
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#898781"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.3, "errorbar.capsize": 0, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.5, "savefig.dpi": 300,
    "pdf.fonttype": 42, "axes.unicode_minus": True, "axes.titleweight": "bold", "axes.titlelocation": "left"})

def fmt(v, d=2, sign=False):
    if round(v, d) == 0: v, sign = 0.0, False
    return (f"{v:+.{d}f}" if sign else f"{v:.{d}f}").replace("-", "−")
def tag(ax, s): ax.text(-0.02, 1.05, s, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="right")
def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200); plt.close(fig)
def want(n): return not ONLY or n in ONLY

def box(ax, x, y, w, h, title, body, col, fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=col + "14", ec=col, lw=1.0))
    ax.text(x + 0.012, y + h - 0.018, title, fontsize=fs + 0.6, fontweight="bold", color=INK, va="top")
    ax.text(x + 0.012, y + h - 0.062, body, fontsize=fs, color=INK2, va="top", linespacing=1.35)
def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, shrinkA=0, shrinkB=0))

# ------------------------------------------------------------------ Fig 1: study overview
def fig_overview():
    fig = plt.figure(figsize=(6.5, 4.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    AQ = C["aqua"]
    def card(x, y, w, h, col, title, tag_, lines):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc="white", ec=col, lw=1.1))
        ax.add_patch(FancyBboxPatch((x, y + h - 0.052), w, 0.052, boxstyle="round,pad=0,rounding_size=0.012", fc=col, ec=col, lw=1.1))
        ax.text(x + 0.012, y + h - 0.026, title, color="white", fontsize=7.6, fontweight="bold", va="center")
        ax.text(x + w - 0.012, y + h - 0.026, tag_, color="white", fontsize=7, va="center", ha="right", style="italic")
        for k, ln in enumerate(lines): ax.text(x + 0.014, y + h - 0.088 - k * 0.043, ln, fontsize=7, color=INK, va="center")
    for x, t in [(0.012, "Data"), (0.335, "Question"), (0.665, "Main finding")]:
        ax.text(x, 0.972, t, fontsize=8.6, fontweight="bold", color=INK, va="center")
    card(0.012, 0.663, 0.29, 0.282, SIM, "Pulse Wave Database", "in silico",
         ["4,374 virtual adults, 25–75 y", "PPG at 7 sites, 500 Hz", "reference: model cfPWV, age", "basis of our earlier R² ≈ 0.99 studies"])
    card(0.012, 0.358, 0.29, 0.282, REAL, "Hefei cohort", "in vivo",
         ["214 adults, 22–84 y (67 with disease)", "smartwatch wrist-PPG features", "reference: Complior cfPWV", "finger–toe delay in 99–106"])
    card(0.012, 0.053, 0.29, 0.282, AQ, "MCD-rPPG", "in vivo",
         ["600 adults, rest + post-exercise", "1,199 raw finger PPG, 100 Hz", "reference: age", "(dataset stiffness label audited)"])
    qs = [("Q1", "Value beyond demographics", "ΔR² of wrist morphology over age\nand over demographics (primary)", [SIM, REAL]),
          ("Q2", "Feature-level transfer", "same features, simulated vs real;\nharmonised processing", [SIM, REAL, AQ]),
          ("Q3", "Two-site timing", "finger–toe delay vs\nsingle-site morphology", [SIM, REAL]),
          ("Q4", "Model transfer", "our CNN–BiLSTM–attention: sim → real,\npre-training, learning curve", [SIM, AQ]),
          ("Q5", "Signal and label quality", "sampling rate; noise;\ndataset label audit", [SIM, AQ])]
    fs = [("0.26 → 0.00", "ΔR² over age, in silico → in vivo\n(ridge; upper 95% limit 0.07)"),
          ("profile r = −0.19", "feature–age associations disagree;\nmax upslope and t(b) reverse"),
          ("partial r = −0.31", "finger–toe delay in vivo (n = 99);\nincrement not consistently significant"),
          ("r ≈ 0 on real beats", "sim-trained networks; real-trained R² 0.63;\npre-training helps only with ~24 participants"),
          ("30 Hz: SDPPG lost", "100 Hz keeps 8 of 14 features (r > 0.9);\nlabel not a stiffness measure")]
    h, gap = 0.152, 0.030
    for i, ((q, t, b, cols), (big, small)) in enumerate(zip(qs, fs)):
        y = 0.793 - i * (h + gap)
        ax.add_patch(FancyBboxPatch((0.335, y), 0.295, h, boxstyle="round,pad=0,rounding_size=0.012", fc="#f4f3f0", ec=INK2, lw=0.9))
        ax.text(0.349, y + h - 0.032, q, fontsize=7.6, fontweight="bold", color=INK2, va="center")
        ax.text(0.383, y + h - 0.032, t, fontsize=7.4, fontweight="bold", color=INK, va="center")
        ax.text(0.349, y + 0.062, b, fontsize=7, color=INK2, va="center", linespacing=1.3)
        for k, c in enumerate(cols): ax.add_patch(FancyBboxPatch((0.612 - k * 0.02, y + 0.016), 0.012, 0.022, boxstyle="round,pad=0,rounding_size=0.006", fc=c, ec="none"))
        ax.add_patch(FancyBboxPatch((0.665, y), 0.323, h, boxstyle="round,pad=0,rounding_size=0.012", fc="#eef5ee", ec=C["green"], lw=1.0))
        ax.text(0.679, y + h - 0.036, big, fontsize=8.6, fontweight="bold", color=C["green"], va="center")
        ax.text(0.679, y + 0.052, small, fontsize=7, color=INK, va="center", linespacing=1.3)
        arrow(ax, 0.632, y + h / 2, 0.663, y + h / 2)
    for k, (c, n) in enumerate([(SIM, "PWDB"), (REAL, "Hefei"), (AQ, "MCD-rPPG")]):
        ax.add_patch(FancyBboxPatch((0.335 + k * 0.1, 0.004), 0.012, 0.022, boxstyle="round,pad=0,rounding_size=0.006", fc=c, ec="none")); ax.text(0.352 + k * 0.1, 0.015, n, fontsize=7, color=INK2, va="center")
    ax.text(0.335 + 3 * 0.1, 0.015, "= datasets used for each question", fontsize=7, color=INK2, va="center")
    ax.set_aspect("auto"); save(fig, "fig1_overview")

# ------------------------------------------------------------------ Fig 2: participant flow (CONSORT style)
def fig_flow():
    s = json.load(open(R / "hefei_summary.json"))["flow"]
    fig = plt.figure(figsize=(6.5, 3.55)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0.11, 0.92)
    def main(x, y, col, title, note=""):
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((x, y), 0.19, 0.14, fc="white", ec="#3d3d3a", lw=0.8)); ax.add_patch(Rectangle((x, y), 0.006, 0.14, fc=col, ec="none"))
        ax.text(x + 0.095, y + (0.105 if note else 0.07), title, ha="center", va="center", fontsize=8, fontweight="bold", color=INK, linespacing=1.2)
        if note: ax.text(x + 0.095, y + 0.05, note, ha="center", va="center", fontsize=8, color=INK2, linespacing=1.2)
    def excl(x, y, text):
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((x, y), 0.13, 0.115, fc="#f7f7f5", ec=MUTED, lw=0.7))
        ax.text(x + 0.065, y + 0.0575, text, ha="center", va="center", fontsize=8, color=INK2, linespacing=1.25)
    cols = [(SIM, "Pulse Wave Database", [("4,374 virtual subjects", "ages 25–75 y,\n729 per age"),
                                          ("4,374 analysed", "wrist + finger PPG;\n34,992 beats (DL)"),
                                          ("4,187 with ΔT", "digital–tibial\nonset delay")],
             [None, "screened and\nimputed:\nCT 38, MTT 20", "excluded 187:\n174 no onset,\n13 out of range"]),
            (REAL, "Hefei cohort", [(f"{s['rows_in_file']} in file", ""),
                                    (f"{s['with_cfpwv']} analysed", "primary analysis;\nimputed in folds"),
                                    ("99 with ΔT", "finger–toe\nPWV: 40")],
             ["excluded 6:\nno cfPWV", "screened: K 4;\ncomplete\ncases: 184", "excluded 115:\n108 missing,\n7 out of range"]),
(MUTED, "MCD-rPPG", [("600 participants", "1,200 recordings\n(rest, exercise)"),
                                     ("1,199 recordings", "features, deep\nmodels (38,368 beats)"),
                                     ("100 recordings", "aged 25–75 y;\n50 participants")],
             [None, "excluded 1:\n< 30 good\nbeats", None])]
    for j, (col, title, steps, ex) in enumerate(cols):
        x = 0.006 + j * 0.332
        ax.text(x + 0.095, 0.885, title, ha="center", fontsize=9, fontweight="bold", color=INK)
        for i, (t, n) in enumerate(steps):
            y = 0.72 - i * 0.30
            main(x, y, col, t, n)
            if i: arrow(ax, x + 0.095, y + 0.30, x + 0.095, y + 0.14)
            e = ex[i]
            if e:
                if i:
                    ey = y + 0.16
                    ax.plot([x + 0.095, x + 0.197], [ey + 0.0575, ey + 0.0575], color=MUTED, lw=0.8)
                    excl(x + 0.197, ey, e)
                else:
                    excl(x + 0.197, y + 0.0125, e)
    save(fig, "fig2_flow")

# ------------------------------------------------------------------ Fig 3: example waveforms
def norm_beat(b, n=100):
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    r = np.interp(np.linspace(0, len(b) - 1, n), np.arange(len(b)), b); return (r - r.min()) / (np.ptp(r) + 1e-12)
def sdppg(b):
    d2 = np.gradient(np.gradient(b)); return d2 / np.abs(d2).max()
def harmonised(b0, rng, snr_db=30.0, n=12):
    from scipy.signal import butter, filtfilt, resample_poly
    B_, A_ = butter(2, [0.5 / 50, 10 / 50], btype="band")
    b0 = np.asarray(b0, float); b0 = b0[np.isfinite(b0)]
    x = resample_poly(np.tile(b0, n), 1, 5); sig = x - x.mean()
    x = filtfilt(B_, A_, x + rng.normal(0, np.sqrt(np.mean(sig ** 2) / 10 ** (snr_db / 10)), len(x)))
    L = len(x) // n; on = int(np.argmin(x[5 * L: 6 * L])); return x[5 * L + on: 6 * L + on]
def fig_waveforms():
    rng = np.random.default_rng(3)
    dig = pd.read_csv(P / "csv" / "PWs_Digital_PPG.csv"); dig.columns = [c.strip() for c in dig.columns]; dig = dig.set_index("Subject Number")
    hp = pd.read_csv(P / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
    mf = pd.read_csv(R / "mcd_features.csv"); mf = mf[mf.ct.notna()]
    beats = np.load(R / "mcd_avg_beats.npz")
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 4.4), sharex=True, sharey="row")
    pal = [C["aqua"], C["violet"], C["red"]]
    for i, (lo, hi, lab) in enumerate([(25, 25, "25 y"), (45, 45, "45 y"), (65, 75, "65–75 y")]):
        ids = hp.index[(hp["age [years]"] >= lo) & (hp["age [years]"] <= hi)]
        B = np.array([norm_beat(harmonised(dig.loc[s].values, rng)) for s in ids])
        for ax, M in [(axs[0, 0], B), (axs[1, 0], np.array([sdppg(b) for b in B]))]:
            m, sd = M.mean(0), M.std(0); t = np.linspace(0, 1, M.shape[1])
            ax.plot(t, m, color=pal[i], label=f"{lab} (n={len(ids)})"); ax.fill_between(t, m - sd, m + sd, color=pal[i], alpha=0.12, lw=0)
    for i, (lo, hi, lab) in enumerate([(18, 22, "18–22 y"), (23, 39, "23–39 y"), (40, 99, "≥ 40 y")]):
        keys = [f"{r.subject}_{r.step}" for r in mf.itertuples() if lo <= r.age <= hi and r.step == "before"]
        B = np.array([norm_beat(beats[k]) for k in keys])
        for ax, M in [(axs[0, 1], B), (axs[1, 1], np.array([sdppg(b) for b in B]))]:
            m, sd = M.mean(0), M.std(0); t = np.linspace(0, 1, M.shape[1])
            ax.plot(t, m, color=pal[i], label=f"{lab} (n={len(keys)})"); ax.fill_between(t, m - sd, m + sd, color=pal[i], alpha=0.12, lw=0)
    axs[0, 0].set_title("In silico: PWDB digital PPG (harmonised)"); axs[0, 1].set_title("In vivo: MCD-rPPG finger PPG (rest)")
    axs[0, 0].set_ylabel("PPG (normalised)"); axs[1, 0].set_ylabel("2nd derivative (normalised)")
    for ax in axs[1]: ax.set_xlabel("Fraction of cardiac cycle")
    for ax in axs[0]: ax.legend(loc="upper right")
    for ax, t in zip(axs.flat, "abcd"): tag(ax, t)
    fig.tight_layout(); save(fig, "fig5_waveforms")


# ------------------------------------------------------------------ Fig 4: Hefei cohort
def fig_hefei():
    oof = np.load(R / "hefei_oof.npy", allow_pickle=True).item()
    h = pd.read_csv(R / "hefei_li_features.csv"); y = h.y.values
    p1 = pd.read_csv(R / "hefei_P1_li_protocol.csv").set_index("features")
    ts = np.load(R / "hefei_twosite_oof.npy", allow_pickle=True).item()
    fig, axs = plt.subplots(1, 4, figsize=(6.5, 2.55), gridspec_kw=dict(width_ratios=[1.05, 1, 1, 1]), sharey=False)
    ax = axs[0]; names = ["demographics", "PPG only", "demographics + PPG (Li et al.)"]; lab = ["Demo.", "PPG", "Both"]
    cols = [INK2, C["violet"], REAL]
    for i, nme in enumerate(names):
        m, lo, hi = p1.loc[nme, "r_mean"], p1.loc[nme, "r_lo"], p1.loc[nme, "r_hi"]
        ax.bar(i, m, 0.62, color=cols[i]); ax.errorbar(i, m, [[m - lo], [hi - m]], color=INK, lw=0.8, capsize=2)
        ax.text(i, hi + 0.03, f"{m:.2f}", ha="center", fontsize=7)
    ax.axhline(0.927, color=C["red"], ls=(0, (3, 2)), lw=0.9); ax.text(2.45, 0.965, "published 0.93", ha="right", fontsize=7, color=C["red"])
    ax.set_xticks(range(3), lab); ax.set_ylim(0, 1.1); ax.set_ylabel("r, predicted vs measured"); ax.set_title("Li et al. split"); ax.grid(axis="x", visible=False)
    for ax, key, title in [(axs[1], "ridge|demographics", "Demographics"), (axs[2], "ridge|demographics + PPG", "+ wrist PPG")]:
        p = oof[key]; ax.scatter(y, p, s=7, color=REAL if "PPG" in key else INK2, alpha=0.6, lw=0)
        ax.plot([5, 17], [5, 17], color=MUTED, lw=0.8); ax.set_xlim(5, 17.5); ax.set_ylim(5, 17.5)
        r = np.corrcoef(y, p)[0, 1]; mae = np.abs(y - p).mean()
        ax.text(5.4, 16.6, f"r = {r:.2f}\nMAE = {mae:.2f} m/s", fontsize=7, va="top"); ax.set_title(title); ax.set_xlabel("Measured (m/s)")
    axs[1].set_ylabel("Predicted (m/s)")
    ax = axs[3]
    for key, col, nm in [("demo", INK2, "demographics"), ("demo_ft", C["green"], "+ toe ΔT")]:
        e = ts[key] - ts["y"]; ax.scatter(ts["y"], ts[key], s=8, color=col, alpha=0.65, lw=0, label=f"{nm} (MAE {np.abs(e).mean():.2f})")
    ax.plot([5, 17], [5, 17], color=MUTED, lw=0.8); ax.set_xlim(5, 17.5); ax.set_ylim(5, 17.5); ax.set_title(f"Two-site (n = {len(ts['y'])})")
    ax.set_xlabel("Measured (m/s)"); ax.legend(loc="upper left", fontsize=7, handletextpad=0.1, borderaxespad=0.1, markerscale=1.5, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    for ax, t in zip(axs, "abcd"): tag(ax, t)
    fig.tight_layout(w_pad=0.8); save(fig, "fig4_hefei")

def fig_ba():
    oof = np.load(R / "hefei_oof.npy", allow_pickle=True).item(); y = pd.read_csv(R / "hefei_li_features.csv").y.values
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.4), sharey=True)
    for ax, key, title, col in [(axs[0], "xgboost|demographics", "Demographics only (XGBoost)", INK2), (axs[1], "xgboost|demographics + PPG", "Demographics + wrist PPG (XGBoost)", REAL)]:
        p = oof[key]; m = (p + y) / 2; e = p - y; b, s = e.mean(), 1.96 * e.std(ddof=1)
        ax.scatter(m, e, s=7, color=col, alpha=0.6, lw=0)
        for v, ls in [(b, "-"), (b - s, (0, (3, 2))), (b + s, (0, (3, 2)))]: ax.axhline(v, color=INK2, lw=0.9, ls=ls)
        ax.set_xlim(6.5, 13.8)
        ax.text(13.7, b + s + 0.15, f"+1.96 SD: {fmt(b + s)}", fontsize=7, ha="right", va="bottom")
        ax.text(13.7, b - s - 0.15, f"−1.96 SD: {fmt(b - s)}", fontsize=7, ha="right", va="top")
        ax.set_title(title); ax.set_xlabel("Mean of measured and predicted cfPWV (m/s)")
    axs[0].set_ylabel("Predicted − measured (m/s)")
    for ax, t in zip(axs, "ab"): tag(ax, t)
    fig.tight_layout(); save(fig, "figS1_bland_altman")

# ------------------------------------------------------------------ Fig 5: transfer of stiffness information (PWDB vs Hefei)
def fig_transfer():
    u = pd.read_csv(R / "unified_matched.csv"); u = u[u.screened == True]
    c = pd.read_csv(R / "partials_screened.csv"); nz = pd.read_csv(R / "noise_primary.csv")
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1.1, 0.95]))
    ax = axs[0]; groups = [("wrist morphology (5)", "ridge", "Morph.\n(ridge)"), ("wrist morphology (5)", "xgboost", "Morph.\n(XGB)"), ("finger-toe delay", "ridge", "Finger–toe\n(ridge)")]
    x = np.arange(len(groups)) * 1.25; w = 0.42
    for k, (arm, col, lab) in enumerate([("in silico", SIM, "In silico"), ("in vivo", REAL, "In vivo")]):
        xs = x + (k - 0.5) * (w + 0.04)
        for i, (add, lr, _) in enumerate(groups):
            v = u[(u.arm == arm) & (u.learner == lr) & (u.baseline == "age") & (u.added == add)].iloc[0]
            ax.bar(xs[i], v.dR2_fold, w, color=col, label=lab if i == 0 else None)
            ax.errorbar(xs[i], v.dR2_fold, [[v.dR2_fold - v.ci_lo], [v.ci_hi - v.dR2_fold]], color=INK, lw=0.8, capsize=2)
            ax.text(xs[i], v.ci_hi + 0.06, fmt(v.dR2_fold, sign=True), ha="center", fontsize=7)
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(x, [g[2] for g in groups]); ax.set_ylim(-0.2, 0.62)
    ax.set_ylabel("ΔR² over age (95% CI)"); ax.set_title("Incremental value"); ax.legend(loc="upper right", ncol=1, fontsize=7, handlelength=1.1, borderaxespad=0.2); ax.grid(axis="x", visible=False)
    ax = axs[1]; names = {"ft_dt": "Finger–toe ΔT", "k": "K", "ct": "Crest time", "ctr": "Crest-time ratio", "mtt": "MTT", "hr": "Heart rate"}
    order = ["ft_dt", "k", "ct", "ctr", "mtt", "hr"]; pv = c.pivot(index="feature", columns="arm", values="partial_r").loc[order]
    y = np.arange(len(order)); h = 0.36
    ax.barh(y - h / 2 - 0.02, pv["in silico"], h, color=SIM); ax.barh(y + h / 2 + 0.02, pv["in vivo"], h, color=REAL)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(y, [names[o] for o in order]); ax.invert_yaxis(); ax.set_xlim(-0.9, 0.75)
    ax.set_xlabel("Partial r with cfPWV (age-adjusted)"); ax.set_title("Feature-level transfer")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SIM, label="In silico"), Patch(color=REAL, label="In vivo")], loc="lower left", fontsize=7, borderaxespad=0.2); ax.grid(axis="y", visible=False)
    ax = axs[2]
    m = nz[(nz.kind == "morphology noise") & (nz.learner == "xgboost")]; j = nz[(nz.kind == "timing jitter") & (nz.learner == "xgboost")]
    ax.plot([-1, 30, 60], m.dR2.values, "-o", color=SIM, ms=3.5, label="morphology, in silico")
    ax.plot([1, 30, 60], j.dR2.values, "-s", color=C["green"], ms=3.5, label="finger–toe ΔT, in silico")
    rv = u[(u.arm == "in vivo") & (u.learner == "xgboost") & (u.baseline == "age") & (u.added == "wrist morphology (5)")].dR2_fold.iloc[0]
    ax.axhline(rv, color=REAL, ls=(0, (3, 2)), lw=1.3); ax.text(-2, rv + 0.035, f"morphology, in vivo (ΔR² {fmt(rv, sign=True)})", color=REAL, fontsize=7, ha="left", va="bottom")
    ax.set_xticks([0, 30, 60], ["none", "30%\n5 ms", "60%\n10 ms"]); ax.set_xlabel("Noise (SD) / jitter per site"); ax.set_ylim(-0.08, 0.5); ax.set_ylabel("ΔR² over age (XGBoost)"); ax.set_title("Added noise in silico")
    ax.legend(loc="upper right", fontsize=7, borderaxespad=0.2)
    for ax, t in zip(axs, "abc"): tag(ax, t)
    fig.tight_layout(w_pad=0.6); save(fig, "fig3_transfer")

# ------------------------------------------------------------------ Fig 6: sampling rate
def fig_sampling():
    s = pd.read_csv(R / "sim_sampling_rate_features.csv")
    lab = {"k": "K", "max_upslope": "Max upslope", "ct": "Crest time", "ctr": "Crest-time ratio", "agi": "Ageing index", "mtt": "MTT",
           "d/a": "d/a", "t_b": "t(b)", "e/a": "e/a", "t_e": "t(e)", "t_c": "t(c)", "b/a": "b/a", "c/a": "c/a", "t_d": "t(d)"}
    q = s[s.condition.isin(["100 Hz, 30 dB SNR", "30 Hz, 30 dB SNR"])].pivot(index="feature", columns="condition", values="r_vs_500Hz").sort_values("100 Hz, 30 dB SNR", ascending=False)
    fig, ax = plt.subplots(figsize=(3.5, 3.2)); y = np.arange(len(q)); h = 0.38
    ax.barh(y - h / 2 - 0.02, q["100 Hz, 30 dB SNR"], h, color=SIM, label="100 Hz (contact PPG, MCD-rPPG)")
    ax.barh(y + h / 2 + 0.02, q["30 Hz, 30 dB SNR"], h, color=REAL, label="30 Hz (video-synchronised PPG)")
    ax.axvline(0, color=INK2, lw=0.8); ax.axvline(0.9, color=MUTED, lw=0.8, ls=(0, (3, 2)))
    for yi, v in zip(y, q["30 Hz, 30 dB SNR"]):
        if abs(v) < 0.05: ax.text(0.02, yi + h / 2 + 0.02, "≈ 0", fontsize=7, color=REAL, va="center")
    ax.set_yticks(y, [lab[i] for i in q.index]); ax.invert_yaxis(); ax.set_xlim(-0.15, 1.02); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Agreement with 500 Hz value (r), 30 dB SNR"); ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), fontsize=7)
    fig.tight_layout(); save(fig, "fig8_sampling")

# ------------------------------------------------------------------ Fig 7: MCD-rPPG feature and model transfer
def fig_mcd():
    sh = pd.read_csv(R / "harmonised_feature_age.csv", index_col=0).rename(columns={"r_age_sim_harmonised": "r_age_sim"})
    lab = {"ct": "Crest time", "ctr": "Crest-time ratio", "k": "K", "mtt": "MTT", "max_upslope": "Max upslope", "b/a": "b/a", "t_b": "t(b)", "c/a": "c/a", "t_c": "t(c)"}
    sh = sh.reindex(sh.r_age_sim.sort_values().index)
    dl = R / "dl_summary.csv"; have_dl = dl.exists()
    fig, axs = plt.subplots(1, 2 if have_dl else 1, figsize=(7.1 if have_dl else 3.6, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25]) if have_dl else None)
    axs = np.atleast_1d(axs); ax = axs[0]; y = np.arange(len(sh)); h = 0.38
    ax.barh(y - h / 2 - 0.02, sh.r_age_sim, h, color=SIM, label="In silico (PWDB, harmonised)"); ax.barh(y + h / 2 + 0.02, sh.r_age_real, h, color=REAL, label="In vivo (MCD-rPPG)")
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(y, [lab[i] for i in sh.index]); ax.invert_yaxis(); ax.set_xlim(-0.85, 0.65)
    ax.set_xlabel("Correlation with age"); ax.set_title("Feature–age association"); ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=7, borderaxespad=0); ax.grid(axis="y", visible=False)
    tag(ax, "a")
    if have_dl:
        d = pd.read_csv(dl); d = d[d.subset.isin(["all", "sim"])]
        ax = axs[1]; exps = ["E0 sim->sim", "E2 sim->real", "E1 real->real", "E3 sim-pretrain->real"]
        names = ["Sim → sim", "Sim → real", "Real → real", "Sim pre-train\n→ real"]; models = [("cnn_bilstm_attn", "CNN–BiLSTM–attention", C["violet"]), ("cnn1d", "1D CNN", C["aqua"])]
        x = np.arange(len(exps)); w = 0.36
        for k, (mn, ml, col) in enumerate(models):
            g = d[d.model == mn].groupby("experiment").r.agg(["mean", "min", "max", "count"]).reindex(exps)
            xs = x + (k - 0.5) * (w + 0.04)
            ax.bar(xs, g["mean"], w, color=col, label=ml)
            ax.errorbar(xs, g["mean"], [g["mean"] - g["min"], g["max"] - g["mean"]], fmt="none", color=INK, lw=0.8, capsize=2)
            for xi, v, hi in zip(xs, g["mean"], g["max"]):
                if np.isfinite(v): ax.text(xi, max(hi, 0) + 0.06, fmt(v), ha="center", fontsize=7, rotation=90 if v < 0.1 else 0, va="bottom")
        ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(x, names); ax.set_ylim(-0.5, 1.3); ax.set_yticks(np.arange(-0.4, 1.01, 0.2)); ax.set_ylabel("r, predicted vs true age")
        ax.set_title("Deep models (age, per recording)"); ax.legend(loc="upper center", ncol=2, fontsize=7, borderaxespad=0.2); ax.grid(axis="x", visible=False); tag(ax, "b")
    fig.tight_layout(w_pad=1.0); save(fig, "fig6_mcd")

# ------------------------------------------------------------------ Fig S2: label audit
def fig_label():
    f = pd.read_csv(R / "mcd_features.csv"); f = f[f.ct.notna()]
    w = f.pivot_table(index="subject", columns="step", values=["rigidity", "hr_ppg"]).dropna()
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.3))
    ax = axs[0]; ax.scatter(f.hr_ppg, f.rigidity, s=2.5, color=C["aqua"], alpha=0.3, lw=0); ax.set_xlabel("Heart rate (beats/min)"); ax.set_ylabel("Dataset ‘arterial stiffness’")
    ax.set_title(f"vs heart rate (r = {fmt(f.hr_ppg.corr(f.rigidity))})")
    ax = axs[1]; ax.scatter(f.age, f.rigidity, s=2.5, color=C["aqua"], alpha=0.3, lw=0); ax.set_xlabel("Age (years)"); ax.set_title(f"vs age (r = {fmt(f.age.corr(f.rigidity))})")
    ax = axs[2]; a, b = w[("rigidity", "before")], w[("rigidity", "after")]
    ax.scatter(a, b, s=2.5, color=C["aqua"], alpha=0.35, lw=0); lim = [0, float(np.ceil(max(a.max(), b.max()) + 1))]; ax.plot(lim, lim, color=MUTED, lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Rest"); ax.set_ylabel("Post-exercise"); ax.set_title(f"rest vs exercise (r = {fmt(np.corrcoef(a, b)[0, 1])})")
    for ax, t in zip(axs, "abc"): tag(ax, t)
    fig.tight_layout(); save(fig, "figS3_label_audit")

def fig_dist():
    sim = pd.read_csv(R / "sim_li_features.csv"); hef = pd.read_csv(R / "hefei_li_features.csv")
    feats = [("hr", "Heart rate (beats/min)"), ("ct", "Crest time (s)"), ("ctr", "Crest-time ratio"), ("k", "K"), ("mtt", "MTT (s)"), ("ft_dt", "Finger–toe ΔT (s)")]
    fig, axs = plt.subplots(2, 3, figsize=(6.5, 3.9))
    for ax, (c, lab), t in zip(axs.flat, feats, "abcdef"):
        a, b = sim[c].dropna(), hef[c].dropna()
        lo, hi = min(a.quantile(0.005), b.quantile(0.005)), max(a.quantile(0.995), b.quantile(0.995)); bins = np.linspace(lo, hi, 40)
        ax.hist(a, bins, density=True, color=SIM, alpha=0.55, label=f"in silico (n={len(a)})")
        ax.hist(b, bins, density=True, color=REAL, alpha=0.55, label=f"in vivo (n={len(b)})")
        ax.set_xlabel(lab); ax.set_ylabel("Density" if t in "ad" else ""); ax.set_yticks([]); ax.grid(visible=False); tag(ax, t)
        ax.margins(y=0.05); ax.set_title(f"n = {len(a):,} / {len(b):,}", loc="right", fontsize=7.6, fontweight="normal", color=INK2)
    h_, l_ = axs.flat[0].get_legend_handles_labels(); fig.legend(h_, ["in silico (PWDB)", "in vivo (Hefei)"], loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(); save(fig, "figS2_distributions")

def fig_lc():
    l = pd.read_csv(R / "learning_curve.csv")
    g = l.groupby(["train_subjects_per_fold", "condition"]).R2.agg(["mean", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for cond, col, mk, lab, dx in [("scratch", REAL, "o", "real data only", -0.03), ("sim-pretrained", SIM, "s", "simulation pre-trained", 0.03)]:
        x = g[g.condition == cond]; xs = x.train_subjects_per_fold.values * (1 + dx)
        ax.errorbar(xs, x["mean"], [x["mean"] - x["min"], x["max"] - x["mean"]], fmt=mk + "-", color=col, ms=4, capsize=2, lw=1.3, label=lab)
    ax.set_xscale("log"); ax.set_xticks([24, 48, 120, 240, 480], ["24", "48", "120", "240", "480"]); ax.minorticks_off()
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xlabel("Real training participants per fold"); ax.set_ylabel("R², age (held-out folds)")
    ax.legend(loc="lower right", fontsize=7); fig.tight_layout(); save(fig, "fig7_learning_curve")

for name, f in [("lc", fig_lc), ("dist", fig_dist), ("transfer", fig_transfer), ("sampling", fig_sampling), ("mcd", fig_mcd), ("label", fig_label), ("overview", fig_overview), ("flow", fig_flow), ("waveforms", fig_waveforms), ("hefei", fig_hefei), ("ba", fig_ba)]:
    if want(name): f(); print("ok", name)
