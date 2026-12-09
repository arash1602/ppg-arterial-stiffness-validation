"""New/updated manuscript figures for v6 (multi-cohort). Re-uses the style of make_figs.py.
Usage: python make_figs_v6.py <results_dir> <gpu_sim2real_dir> <out_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
src = (Path(__file__).parent / "make_figs.py").read_text().split("# ------------------------------------------------------------------ Fig 1")[0]
R, G, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); PWD = Path(sys.argv[4]) if len(sys.argv) > 4 else None; VDB = Path(sys.argv[5]) if len(sys.argv) > 5 else None
sys.argv = ["x", str(R), str(PWD or R), str(OUT)]; exec(src)
COH = {"PWDB": SIM, "MCD-rPPG": C["aqua"], "PPG-BP": C["violet"], "VitalDB": C["yellow"], "NUS": C["magenta"]}

def fig_signature():
    f4 = pd.read_csv(R / "feature_age_four_cohorts.csv", index_col=0); nus = pd.read_csv(R / "nus_feature_age.csv", index_col=0)
    feats = [("ct", "Crest time"), ("ctr", "CT ratio"), ("mtt", "MTT"), ("k", "K"), ("max_upslope", "Max. upslope"),
             ("b/a", "b/a"), ("c/a", "c/a"), ("t_b", "t(b)"), ("t_c", "t(c)")]
    fig, ax = plt.subplots(figsize=(7.0, 3.3)); off = {"PWDB": -0.32, "MCD-rPPG": -0.16, "PPG-BP": 0.0, "VitalDB": 0.16, "NUS": 0.32}
    ax.axvspan(3.5, 4.5, color="#fbefe9", zorder=0, lw=0)
    ax.text(4, 0.80, "Opposite age association\nin simulation", ha="center", va="top", fontsize=7.8, color="#a2421b", linespacing=1.15)
    for x_ in (2.5, 4.5): ax.axvline(x_, color="#cfcdc8", lw=0.7, zorder=0)
    for i, (f, lab) in enumerate(feats):
        for c, col in COH.items():
            if c == "PWDB": v, lo, hi = f4.loc[f, "PWDB"], None, None
            elif c == "NUS":
                if f not in nus.index or f in ("t_b", "t_c"): continue
                v, lo, hi = nus.loc[f, "NUS"], nus.loc[f, "NUS_lo"], nus.loc[f, "NUS_hi"]
            else: v, lo, hi = f4.loc[f, c], f4.loc[f, f"{c} lo"], f4.loc[f, f"{c} hi"]
            x = i + off[c]
            if lo is not None: ax.plot([x, x], [lo, hi], color=col, lw=0.85)
            ax.plot(x, v, "D" if c == "PWDB" else "o", color=col, ms=5.2 if c == "PWDB" else 4.6, mfc="white" if c == "NUS" else col, mec=col if c == "NUS" else "white", mew=1.0 if c == "NUS" else 0.4, zorder=3)
    ax.set_ylim(-0.8, 0.85); ax.axhline(0, color=INK2, lw=0.9)
    ax.set_xticks(range(len(feats)), [l for _, l in feats], fontsize=8.6); ax.set_xlim(-0.6, len(feats) - 0.4)
    ax.set_ylabel("Correlation with age, r"); ax.grid(axis="x", visible=False)
    for a_, b_, g in [(0, 2, "Pulse timing"), (3, 4, "Pulse shape"), (5, 8, "Second derivative")]:
        ax.text((a_ + b_) / 2, -0.13, g, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.4, color=INK2)
    from matplotlib.lines import Line2D
    labs = {"PWDB": "PWDB (simulated)", "MCD-rPPG": "MCD-rPPG", "PPG-BP": "PPG-BP", "VitalDB": "VitalDB", "NUS": "NUS (per cycle)"}
    ax.legend([Line2D([], [], marker="D" if c == "PWDB" else "o", color=col, ls="", ms=4.2, mfc="white" if c == "NUS" else col, mew=1.0) for c, col in COH.items()],
              [labs[c] for c in COH], ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, handletextpad=0.15, columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout(); save(fig, "fig9_signature")

def fig_audit():
    a = pd.read_csv(R / "audit_all_models.csv"); a = a[a.variant == "bp"].reset_index(drop=True)
    lab = {"access_radial": "IEEE Access XGBoost (radial)", "access_digital": "IEEE Access XGBoost (digital)", "icrom_svm": "ICRoM SVM", "icrom_dt": "ICRoM decision tree",
           "icrom_knn": "ICRoM KNN", "sivip_1d": "SIViP CNN–BiLSTM (1D)", "sivip_spec": "SIViP CNN–BiLSTM (spectr.)", "embc_resnet18": "EMBC ResNet-18",
           "iet_mlp": "IET MLP", "iet_cnn1d": "IET 1D CNN", "iet_cnn2d": "IET 2D CNN", "iet_vgg16": "IET VGG-16", "iccia_lstm_radial": "ICCIA LSTM (radial)†", "iccia_lstm_digital": "ICCIA LSTM (digital)†"}
    a["grp"] = np.where(a.target == "cfPWV", 0, 1); a = a.sort_values(["grp", "pooled_r"], ascending=[True, False]).reset_index(drop=True)
    cons = ((a.mcd_lo > 0) & (a.ppgbp_lo > 0) & (a.vitaldb_lo > 0)).values
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 5.75), gridspec_kw=dict(width_ratios=[3.4, 0.85]), sharey=True)
    y = np.arange(len(a))[::-1].astype(float) * 1.45; y[a.grp.values == 1] -= 1.9
    lstm = a.key.str.startswith("iccia").values; ok_ = ~lstm
    from matplotlib.lines import Line2D
    for c, k, dy in [("MCD-rPPG", "mcd", 0.32), ("PPG-BP", "ppgbp", 0.13), ("VitalDB", "vitaldb", -0.06)]:
        for m_, col in [(ok_, COH[c]), (lstm, "#c4c3be")]:
            d_ = a[m_]; ax.errorbar(d_[f"{k}_r"], y[m_] + dy, xerr=[d_[f"{k}_r"] - d_[f"{k}_lo"], d_[f"{k}_hi"] - d_[f"{k}_r"]], fmt="o", ms=3.0, color=col, elinewidth=0.75, capsize=0, zorder=3)
    for m_, col in [(ok_, INK), (lstm, "#8f8e89")]:
        d_ = a[m_]; ax.errorbar(d_.pooled_r, y[m_] - 0.29, xerr=[d_.pooled_r - d_.pooled_lo, d_.pooled_hi - d_.pooled_r], fmt="D", ms=4.3, color=col, mfc=col, elinewidth=1.1, capsize=0, zorder=4)
    ydiv = (y[a.grp.values == 0].min() + y[a.grp.values == 1].max()) / 2
    for A_ in (ax, ax2): A_.axhline(ydiv, color="#c9c8c3", lw=0.6)
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_yticks(y, [lab[k] + ("  *" if c_ else "") for k, c_ in zip(a.key, cons)], fontsize=9)
    for tl, l_ in zip(ax.get_yticklabels(), lstm):
        if l_: tl.set_color("#8f8e89")
    ax.set_xlabel("Correlation of model output with age\nin real finger PPG (Pearson r, 95% CI)")
    for g, t in [(0, "cfPWV regressors"), (1, "Vascular-age classifiers")]:
        ax.text(-0.6, y[a.grp == g].max() + 0.62, t, fontsize=8.3, color=INK2, style="italic", ha="left", va="bottom")
    ax.set_xlim(-0.62, 0.7); ax.set_ylim(y.min() - 0.8, y.max() + 1.3)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#ecebe7", lw=0.5); ax.text(-0.02, 1.012, "a", transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="right")
    sc = np.array([float(s.split()[1]) for s in a.reproduced]); pub = np.array([float(s.split()[1]) if s.split()[0] in ("R2", "acc") else np.nan for s in a.published])
    for yi, s_, p_, l_ in zip(y, sc, pub, lstm):
        if not np.isnan(p_): ax2.plot([s_, p_], [yi, yi], color="#c9c8c3", lw=1.0, zorder=1)
        ax2.plot(s_, yi, "o", ms=4.6, color="#bdbcb7" if l_ else "#6f6e6a", mec="white", mew=0.4, zorder=3)
    ax2.plot(pub, y, "|", color=INK, ms=8, mew=1.5, zorder=4)
    for g, t in [(0, "R²"), (1, "Accuracy")]:
        ax2.text(0.02, y[a.grp == g].max() + 0.62, t, fontsize=8.3, color=INK2, style="italic", ha="left", va="bottom")
    ax2.set_xlim(0, 1.05); ax2.set_xticks([0, 0.5, 1.0]); ax2.set_xlabel("In-silico\nperformance"); ax2.grid(axis="y", visible=False); ax2.grid(axis="x", color="#ecebe7", lw=0.5); ax2.text(-0.08, 1.012, "b", transform=ax2.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="right")
    H = [Line2D([], [], marker="o", color=COH[c], ls="", ms=4) for c in ("MCD-rPPG", "PPG-BP", "VitalDB")] + [Line2D([], [], marker="D", color=INK, ls="", ms=4.5),
         Line2D([], [], marker="o", color="#6f6e6a", ls="", ms=4.6), Line2D([], [], marker="|", color=INK, ls="", ms=8, mew=1.5)]
    fig.legend(H, ["MCD-rPPG", "PPG-BP", "VitalDB", "Pooled (random effects)", "Re-implemented (b)", "Published (b)"], loc="upper center", ncol=3, fontsize=8.2, columnspacing=1.2, handletextpad=0.3, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(w_pad=0.4, rect=(0, 0, 1, 0.94)); save(fig, "fig10_audit")

def fig_fewshot():
    d = pd.read_csv(G / "few_shot.csv"); d = d[d.subset == "all"]; b = pd.read_csv(R / "fewshot_paired_bootstrap.csv")
    S_ = {"scratch": (REAL, "o", "real data only"), "lowpass": (MUTED, "v", "pre-trained: low-pass sim."), "harmonised": (SIM, "s", "pre-trained: harmonised sim."), "dr": (C["green"], "D", "pre-trained: domain-randomised sim.")}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.7))
    dx = {"scratch": -0.06, "lowpass": -0.02, "harmonised": 0.02, "dr": 0.06}
    for c, (col, mk, lb) in S_.items():
        g = d[d.condition == c].groupby("train_participants").R2.agg(["mean", "min", "max"]); x = g.index.values * (1 + dx[c])
        ax.errorbar(x, g["mean"], [g["mean"] - g["min"], g["max"] - g["mean"]], fmt=mk + "-", color=col, ms=3.8, capsize=2, lw=1.2, label=lb)
    for a_ in (ax, ax2): a_.set_xscale("log"); a_.set_xticks([24, 48, 120, 480], ["24", "48", "120", "480"]); a_.minorticks_off(); a_.axhline(0, color=INK2, lw=0.8); a_.set_xlabel("Real training participants per fold")
    ax.set_ylabel("R², age (held-out folds)"); ax.set_ylim(top=0.85); tag(ax, "a")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=7.6, handletextpad=0.3, columnspacing=2.0)
    for c in ["lowpass", "harmonised", "dr"]:
        col, mk, lb = S_[c]; g = b[b.cond == c].sort_values("n"); x = g.n.values * (1 + dx[c] * 1.5)
        ax2.errorbar(x, g.dR2, [g.dR2 - g.lo, g.hi - g.dR2], fmt=mk, color=col, ms=4, capsize=2, lw=1.1)
    ax2.set_ylabel("ΔR² vs real data only (95% CI)"); tag(ax2, "b")
    fig.tight_layout(); save(fig, "fig7_learning_curve")

def fig_fewshot_draws():
    b = pd.read_csv(R / "fewshot_draws_bootstrap.csv"); x_ = pd.read_csv(R / "cross_cohort_summary.csv")
    zs = pd.read_csv(G / "zero_shot_ablation.csv") if (G / "zero_shot_ablation.csv").exists() else None
    S_ = {"lowpass": (MUTED, "v", "Low-pass simulated"), "dr": (C["green"], "D", "Domain-randomised simulated"), "ssl": (C["violet"], "s", "Self-supervised, other real cohorts")}
    fig = plt.figure(figsize=(6.6, 5.2)); gs_ = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.62, wspace=0.32)
    names = {"mcd": "MCD-rPPG", "ppgbp": "PPG-BP", "vitaldb": "VitalDB"}; dx = {"lowpass": -0.09, "dr": 0.0, "ssl": 0.09}
    axs = [fig.add_subplot(gs_[0, k]) for k in range(3)]
    for ax, coh, t in zip(axs, ["mcd", "ppgbp", "vitaldb"], "abc"):
        for c, (col, mk, lb) in S_.items():
            g = b[(b.cohort == coh) & (b.condition == c)].sort_values("train_participants"); xs = np.log(g.train_participants.values) + dx[c]
            ax.errorbar(xs, g.dR2, [g.dR2 - g.ci_lo, g.ci_hi - g.dR2], fmt=mk, color=col, ms=4.2, capsize=1.5, lw=1.1, label=lb)
        ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(np.log([24, 48, 120]), ["24", "48", "120"]); ax.set_ylim(-0.5, 0.6)
        ax.set_title(names[coh], fontweight="normal"); ax.grid(color="#ecebe7", lw=0.5); ax.grid(axis="x", visible=False); tag(ax, t)
        if coh == "mcd": ax.set_ylabel("ΔR² vs real data only\n(mean of 5 draws, 95% CI)")
        if coh == "mcd":
            lo = b[(b.cohort == "mcd") & (b.train_participants == 24)]; cut = lo[lo.ci_lo < -0.5]
            for _, r_ in lo.iterrows():
                if r_.ci_lo < -0.5:
                    xx = np.log(24) + dx[r_.condition]; ax.annotate("", xy=(xx, -0.5), xytext=(xx, -0.40), arrowprops=dict(arrowstyle="-|>", color=S_[r_.condition][0], lw=1, mutation_scale=7))

    axs[0].legend(loc="lower center", bbox_to_anchor=(1.75, 1.15), ncol=3, title="Pre-training:", title_fontsize=8.2, alignment="left", fontsize=8.2, handletextpad=0.3, columnspacing=1.2)
    fig.text(0.5, 0.515, "Real training participants", ha="center", va="top", fontsize=9.5)
    ax = fig.add_subplot(gs_[1, :]); pairs = [("mcd", "ppgbp"), ("mcd", "vitaldb"), ("ppgbp", "mcd"), ("ppgbp", "vitaldb"), ("vitaldb", "mcd"), ("vitaldb", "ppgbp")]
    lab = {"mcd": "MCD", "ppgbp": "PPG-BP", "vitaldb": "VitalDB"}; cc = {"scratch": (REAL, "o", "Real data only"), "lowpass": (MUTED, "v", "Low-pass pre-training"), "dr": (C["green"], "D", "Domain-randomised pre-training")}
    for i, (a_, b_) in enumerate(pairs):
        for k, (c, (col, mk, lb)) in enumerate(cc.items()):
            r_ = x_[(x_.train == a_) & (x_.test == b_) & (x_.condition == c)].iloc[0]
            ax.errorbar(i + (k - 1) * 0.2, r_.r, [[r_.r - r_.lo], [r_.hi - r_.r]], fmt=mk, color=col, ms=4.2, capsize=1.5, lw=1.1, label=lb if i == 0 else None)
    if zs is not None:
        zz = zs[zs.condition.isin(["lowpass", "harmonised", "dr"])] if "condition" in zs else None
    ax.axhspan(-0.2, 0.11, color="#f7f6f3", zorder=0, lw=0); ax.text(5.45, -0.17, "Simulation-only range", ha="right", fontsize=7.8, color=INK2, style="italic")
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(range(len(pairs)), [f"{lab[a_]} →\n{lab[b_]}" for a_, b_ in pairs]); ax.set_xlim(-0.5, 5.5); ax.set_ylim(-0.25, 0.95)
    ax.set_ylabel("Pearson r with\nchronological age"); ax.set_title("Cross-cohort generalisation", fontweight="normal"); ax.grid(color="#ecebe7", lw=0.5); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3, fontsize=8.2, handletextpad=0.3, columnspacing=1.6, borderaxespad=0.2); tag(ax, "d")
    save(fig, "fig12_fewshot_draws")

def fig_age_gap():
    T = pd.read_csv(R / "age_gap_by_cohort.csv"); P = pd.read_csv(R / "age_gap_pooled.csv"); a = pd.read_csv(R / "vascular_age_gap_associations.csv")
    AUR = "#8c5a3c"; col = {"MCD-rPPG": C["aqua"], "PPG-BP": C["violet"], "VitalDB": C["yellow"], "Aurora-BP set 1": AUR, "Aurora-BP set 2": AUR}
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 3.5), gridspec_kw=dict(width_ratios=[1.3, 1.0, 1.15]))
    for ax, out, lg, xl, t in [(axs[0], "hypertension (OR per SD gap)", True, "Odds ratio per SD of gap\n(log scale)", "a"), (axs[1], "SBP (mmHg per SD gap)", False, "Change in systolic BP\n(mmHg per SD of gap)", "b")]:
        t_ = T[T.outcome == out].reset_index(drop=True); y = np.arange(len(t_))[::-1] + 2
        for yi, (_, r) in zip(y, t_.iterrows()):
            ax.errorbar(r.est, yi, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt="s" if "set 2" in r.cohort else "o", color=col[r.cohort], mfc="white" if "set 2" in r.cohort else col[r.cohort], ms=3.8, capsize=0, lw=1.1)
        for k, (pl, yy) in enumerate([("excluding MCD-rPPG (young)", 0.6), ("all cohorts", -0.4)]):
            p_ = P[(P.outcome == out) & (P.pool == pl)].iloc[0]
            ax.errorbar(p_.est, yy, xerr=[[p_.est - p_.lo], [p_.hi - p_.est]], fmt="D", color=INK, mfc=INK if k == 0 else "white", ms=5, capsize=0, lw=1.5)
        labs = list(t_.cohort) ; ax.set_yticks(list(y) + [0.6, -0.4], [l.replace("Aurora-BP ", "Aurora ") + (" (wrist)" if "Aurora" in l else "") for l in labs] + ["Pooled, excl. MCD-rPPG", "Pooled, all cohorts"])
        ax.axhline(1.35, color="#b8b6b0", lw=0.6); ax.axhspan(-1.0, 1.35, color="#f5f4f1", zorder=0, lw=0)
        for tl in ax.get_yticklabels()[-2:]: tl.set_color(INK2); tl.set_style("italic")
        ax.axvline(1 if lg else 0, color=INK2, lw=0.8)
        if lg: ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"]); ax.minorticks_off()
        ax.set_xlabel(xl); ax.set_title("Hypertension" if lg else "Systolic BP", fontweight="normal"); ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#ecebe7", lw=0.5); tag(ax, t)
    axs[1].set_yticklabels([])
    ax = axs[2]; h = a[a.cohort.str.startswith("Hefei")]; h = h[h.features.str.contains("HR") & ~h.features.str.contains("no")].copy(); h["_l"] = (h.learner != "ridge").astype(int); h["_a"] = h.outcome.str.contains("sex").astype(int); h = h.sort_values(["_l", "_a"]).reset_index(drop=True)
    labs = []; y = np.array([4.4, 3.4, 1.0, 0.0])[:len(h)]
    for yi, (_, r) in zip(y, h.iterrows()):
        adj = "age, sex, BMI" if "sex" in r.outcome else "age"
        ax.errorbar(r.est, yi, xerr=[[r.est - r.lo], [r.hi - r.est]], fmt="o", color=REAL, mfc=REAL if r.learner == "ridge" else "white", ms=4.2, capsize=0, lw=1.1)
        labs.append(adj)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(y, labs, fontsize=8.3); ax.yaxis.tick_right(); ax.set_ylim(-0.7, 5.6)
    for yy, nm in [(5.15, "Ridge"), (1.75, "XGBoost")]: ax.text(0.03, yy, nm, transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK, va="center")
    ax.axhline(2.7, color="#dddcd7", lw=0.5)
    ax.set_xlabel("Change in cfPWV\n(m/s per SD of gap)"); ax.set_title("Association with measured cfPWV", fontweight="normal"); ax.grid(axis="y", visible=False); ax.grid(axis="x", color="#ecebe7", lw=0.5); tag(ax, "c")
    fig.tight_layout(w_pad=0.6); save(fig, "fig13_age_gap")

def fig_clinical():
    u = pd.read_csv(R / "unified_matched.csv"); u = u[u.screened == True]
    oof = np.load(R / "hefei_oof.npy", allow_pickle=True).item(); y = pd.read_csv(R / "hefei_li_features.csv").y.values
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.85), gridspec_kw=dict(width_ratios=[0.85, 1.0, 1.1]))
    # (a) incremental R2 beyond age: dot-and-whisker
    ax = axs[0]; groups = [("ridge", "Ridge"), ("xgboost", "XGBoost")]; x = np.arange(2) * 1.0
    for k, (arm, col, mk, lab) in enumerate([("in silico", SIM, "D", "PWDB (simulated)"), ("in vivo", REAL, "o", "Hefei (measured)")]):
        xs = x + (k - 0.5) * 0.36
        for i, (lr, _) in enumerate(groups):
            v = u[(u.arm == arm) & (u.learner == lr) & (u.baseline == "age") & (u.added == "wrist morphology (5)")].iloc[0]
            ax.errorbar(xs[i], v.dR2_fold, [[v.dR2_fold - v.ci_lo], [v.ci_hi - v.dR2_fold]], fmt=mk, color=col, ms=4.8, lw=0.9, capsize=2, zorder=3, label=lab if i == 0 else None)
            ax.text(xs[i], v.ci_hi + 0.03 if k == 0 else v.ci_lo - 0.03, fmt(v.dR2_fold, sign=True), ha="center", va="bottom" if k == 0 else "top", fontsize=7.6, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(x, [g[1] for g in groups]); ax.set_xlim(-0.55, 1.55); ax.set_ylim(-0.27, 0.78); ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax.set_ylabel("ΔR² for cfPWV beyond age"); ax.set_title("Incremental R² beyond age", fontsize=9.5); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=7.6, handletextpad=0.3, borderaxespad=0.2)
    # (b) measured vs predicted (ridge)
    ax = axs[1]
    r2 = {b: u[(u.arm == "in vivo") & (u.learner == "ridge") & (u.baseline == "demographics") & (u.added == "wrist morphology (5)")].iloc[0] for b in [0]}[0]
    for key, lab, kw in [("ridge|demographics", f"Demographics only (R² {r2.R2_base:.2f})", dict(s=10, facecolors="none", edgecolors="#7a7975", lw=0.6, alpha=0.8, zorder=2)),
                         ("ridge|demographics + PPG", f"+ wrist PPG (R² {r2.R2_full:.2f})", dict(s=7, color=REAL, lw=0, alpha=0.45, zorder=3))]:
        ax.scatter(y, oof[key], label=lab, **kw)
    ax.plot([5, 17], [5, 17], color=MUTED, lw=0.8, zorder=1); ax.set_xlim(5, 17); ax.set_ylim(5, 17)
    ax.set_xticks([5, 9, 13, 17]); ax.set_yticks([5, 9, 13, 17]); ax.set_xlabel("Measured cfPWV (m/s)"); ax.set_ylabel("Predicted cfPWV (m/s)")
    ax.set_title("Measured vs predicted cfPWV", fontsize=9.5); ax.legend(loc="upper left", fontsize=7.4, markerscale=1.4, handletextpad=0.1, borderaxespad=0.2)
    # (c) Bland-Altman (ridge, demographics + PPG)
    ax = axs[2]; p = oof["ridge|demographics + PPG"]; m = (p + y) / 2; e = p - y; b, s = e.mean(), 1.96 * e.std(ddof=1)
    ax.scatter(m, e, s=7, color=REAL, alpha=0.45, lw=0, zorder=3)
    ax.axhline(b, color=INK, lw=0.9); ax.axhline(b + s, color=INK2, lw=0.8, ls=(0, (4, 2))); ax.axhline(b - s, color=INK2, lw=0.8, ls=(0, (4, 2)))
    for v, lab in [(b + s, "Upper LoA"), (b, "Bias"), (b - s, "Lower LoA")]:
        ax.text(1.02, v, f"{lab}\n{fmt(v, 2, True) if lab != 'Bias' else fmt(v, 2)}", transform=ax.get_yaxis_transform(), fontsize=7.4, ha="left", va="center", color=INK2, linespacing=1.1)
    ax.set_xlim(6.5, 13.5); ax.set_ylim(-5.3, 3.2); ax.set_xlabel("Mean of measured and\npredicted cfPWV (m/s)"); ax.set_ylabel("Predicted − measured (m/s)")
    ax.set_title("Bland–Altman agreement", fontsize=9.5)
    for a_, t_ in zip(axs, "abc"): tag(a_, t_)
    fig.tight_layout(w_pad=0.9); save(fig, "fig14_clinical")

def fig_overview():
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(6.5, 3.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    EDGE, FILL = "#3d3d3a", "#f7f7f5"
    def rect(x, y, w, h, accent=None, fc="white"):
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=EDGE, lw=0.8))
        if accent: ax.add_patch(Rectangle((x, y), 0.007, h, fc=accent, ec="none"))
    def txt(x, y, s, **k):
        k.setdefault("fontsize", 8.3); k.setdefault("color", INK); k.setdefault("va", "top"); ax.text(x, y, s, linespacing=1.3, **k)
    for x, t in [(0.012, "Data"), (0.352, "Question"), (0.672, "Evidence obtained")]: txt(x, 0.975, t, fontsize=9.6, fontweight="bold")
    # data column
    rect(0.012, 0.755, 0.300, 0.165, SIM); txt(0.030, 0.905, "Simulation", fontweight="bold"); txt(0.030, 0.855, "PWDB: 4,374 virtual adults\nsimulated PPG and cfPWV")
    rect(0.012, 0.555, 0.300, 0.165, REAL); txt(0.030, 0.705, "Clinical reference", fontweight="bold"); txt(0.030, 0.655, "Hefei: 214 adults\nwrist PPG, measured cfPWV")
    rect(0.012, 0.030, 0.300, 0.490, MUTED); txt(0.030, 0.505, "Real PPG cohorts", fontweight="bold")
    rows = [("MCD-rPPG", "600, finger; age"), ("PPG-BP", "218, finger; age, BP"), ("VitalDB", "357, finger; age, BP"), ("NUS", "170, finger; age"), ("Aurora-BP", "1,191, wrist PPG +\ntonometry; age, BP")]
    for k, (a, b) in enumerate(rows):
        yy = 0.452 - k * 0.080; txt(0.030, yy, a, fontweight="normal"); txt(0.135, yy, b, color=INK2)
    # questions and evidence
    Q = [("Q1  Clinical validity", "Does wrist PPG add to age\nand demographics for\nmeasured cfPWV?", "Data: PWDB, Hefei",
          "ΔR² over age: 0.26 in silico,\n0.00 (−0.07 to 0.07) in vivo;\nno gain beyond age or BP"),
         ("Q2  Physiology", "What does real PPG carry\nabout ageing, and where\ndoes PWDB differ?", "Data: all seven datasets",
          "Shared ageing pattern in four\ncohorts, reversed in PWDB;\nPPG age gap tracks BP; no\ncfPWV association shown\nin Hefei (exploratory)"),
         ("Q3  Generalisation", "Do 12 published PWDB-\ntrained models transfer\nto real PPG?", "Data: PWDB, 3 finger cohorts",
          "4 of 12 models age-consistent\non real PPG; simulated\npre-training: no consistent\nimprovement across cohorts")]
    h = 0.270; gap = (0.920 - 0.030 - 3 * h) / 2
    for i, (title, q, data, ev) in enumerate(Q):
        y = 0.920 - h - i * (h + gap)
        rect(0.352, y, 0.288, h, fc=FILL); txt(0.366, y + h - 0.020, title, fontweight="bold"); txt(0.366, y + h - 0.075, q); txt(0.366, y + 0.050, data, fontsize=7.8, color=INK2, style="italic")
        rect(0.672, y, 0.316, h); txt(0.686, y + h - 0.030, ev)
        arrow(ax, 0.642, y + h / 2, 0.670, y + h / 2)
    ax.plot([0.322, 0.322], [0.155, 0.837], color=EDGE, lw=0.8)
    for i in range(3): yq = 0.920 - h / 2 - i * (h + gap); arrow(ax, 0.322, yq, 0.350, yq)
    for yy in (0.837, 0.637, 0.275): ax.plot([0.312, 0.322], [yy, yy], color=EDGE, lw=0.8)
    save(fig, "fig1_overview")

def fig_aurora():
    AUR = "#8c5a3c"
    pw = pd.read_csv(R / "pwdb_radial_feature_age.csv"); f4 = pd.read_csv(R / "feature_age_four_cohorts.csv", index_col=0)
    A1 = pd.read_csv(R / "aurora_feature_age_summary_auscultatory.csv"); A2 = pd.read_csv(R / "aurora_feature_age_summary_oscillometric.csv")
    feats = [("ct", "Crest time"), ("ctr", "CT ratio"), ("mtt", "MTT"), ("k", "K"), ("max_upslope", "Max. upslope"), ("b/a", "b/a"), ("c/a", "c/a"), ("t_b", "t(b)"), ("t_c", "t(c)")]
    fin = f4[["MCD-rPPG", "PPG-BP", "VitalDB"]].mean(1)
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 6.2), sharex=True, sharey=True)
    for ax, sig, pwname, title, t in [(axs[0], "pressure", "PWDB radial pressure", "Radial pressure: simulated versus measured", "a"),
                                     (axs[1], "optical", "PWDB radial PPG", "PPG: simulated radial versus measured wrist", "b")]:
        for i, (f, lab) in enumerate(feats):
            ax.plot(i - 0.24, pw[(pw.signal == pwname) & (pw.feature == f)].r.iloc[0], "D", color=SIM, ms=5.4, mec="white", mew=0.5, zorder=3)
            for A_, dx, mfc, col, mk_ in [(A1, -0.06, None, AUR, "o"), (A2, 0.08, "white", AUR, "s")]:
                r = A_[(A_.signal == sig) & (A_.feature == f)].iloc[0]; ax.plot([i + dx, i + dx], [r.lo, r.hi], color=col, lw=0.9)
                ax.plot(i + dx, r.r, mk_, color=col, ms=5.0, mfc=mfc or col, mec=col if mfc else "white", mew=1.0 if mfc else 0.5, zorder=3)
            ax.plot(i + 0.24, fin.loc[f], "x", color=C["aqua"], ms=5.5, mew=1.5, zorder=3)
        ax.axhline(0, color=INK2, lw=0.8); ax.axvspan(3.5, 4.5, color="#f1f0ec", zorder=0, lw=0); ax.grid(axis="x", visible=False); ax.grid(axis="y", color="#ecebe7", lw=0.5); ax.set_title(title, fontsize=9.5, fontweight="normal"); ax.set_ylim(-0.8, 0.8); tag(ax, t)

    from matplotlib.lines import Line2D
    axs[0].legend([Line2D([], [], marker="D", color=SIM, ls=""), Line2D([], [], marker="o", color=AUR, ls=""), Line2D([], [], marker="s", color=AUR, mfc="white", ls=""), Line2D([], [], marker="x", color=C["aqua"], ls="", mew=1.3)],
                  ["PWDB (simulated)", "Aurora-BP set 1", "Aurora-BP set 2", "Real finger-PPG reference"], ncol=4, handletextpad=0.3, columnspacing=1.2, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.10))
    axs[1].set_xticks(range(len(feats)), [l for _, l in feats], fontsize=9); axs[1].set_xlim(-0.6, len(feats) - 0.4)
    for a_ in axs: a_.tick_params(axis="y", labelsize=8.6); a_.yaxis.label.set_size(9.2)
    fig.supylabel("Correlation with age, r", fontsize=9.2, x=0.01); fig.tight_layout(); save(fig, "fig11_aurora")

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

AGEPAL = ["#9ecae1", "#4a90c8", "#0b3d7a"]
def fig_transfer2():
    from matplotlib.patches import Patch
    u = pd.read_csv(R / "unified_matched.csv"); u = u[u.screened == True]
    c = pd.read_csv(R / "partials_screened.csv"); nz = pd.read_csv(R / "noise_primary.csv")
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.75), gridspec_kw=dict(width_ratios=[1.15, 1.25, 1.1]))
    ax = axs[0]; groups = [("wrist morphology (5)", "ridge", "Wrist\n(ridge)"), ("wrist morphology (5)", "xgboost", "Wrist\n(XGB)"), ("finger-toe delay", "ridge", "Finger–\ntoe ΔT\n(ridge)")]
    x = np.arange(len(groups)) * 1.2; w = 0.4
    for k, (arm, col) in enumerate([("in silico", SIM), ("in vivo", REAL)]):
        xs = x + (k - 0.5) * (w + 0.05)
        for i, (add, lr, _) in enumerate(groups):
            v = u[(u.arm == arm) & (u.learner == lr) & (u.baseline == "age") & (u.added == add)].iloc[0]
            ax.bar(xs[i], v.dR2_fold, w, color=col, zorder=2)
            ax.errorbar(xs[i], v.dR2_fold, [[v.dR2_fold - v.ci_lo], [v.ci_hi - v.dR2_fold]], color=INK, lw=0.8, capsize=2, zorder=3)
            if k == 0: ax.text(xs[i], v.ci_hi + 0.02, fmt(v.dR2_fold, sign=True), ha="center", va="bottom", fontsize=7.6, color=col, fontweight="bold")
            else: ax.text(xs[i], min(v.ci_lo, 0) - 0.02, fmt(v.dR2_fold, sign=True), ha="center", va="top", fontsize=7.6, color="#b4471d", fontweight="bold")
    ax.axhline(0, color=INK2, lw=0.8); ax.set_xticks(x, [g[2] for g in groups], fontsize=7.6); ax.set_ylim(-0.26, 0.5)
    ax.set_ylabel("ΔR² for cfPWV over age (95% CI)"); ax.set_title("Incremental value"); ax.grid(axis="x", visible=False)
    ax = axs[1]; names = {"ft_dt": "Finger–toe delay", "k": "K", "ct": "Crest time", "ctr": "Crest-time ratio", "mtt": "MTT", "hr": "Heart rate"}
    order = ["ft_dt", "k", "ct", "ctr", "mtt", "hr"]; pv = c.pivot(index="feature", columns="arm", values="partial_r").loc[order]
    y = np.arange(len(order)); h = 0.36
    ax.barh(y - h / 2 - 0.02, pv["in silico"], h, color=SIM, zorder=2); ax.barh(y + h / 2 + 0.02, pv["in vivo"], h, color=REAL, zorder=2)
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(y, [names[o] for o in order]); ax.invert_yaxis(); ax.set_xlim(-1.0, 0.8); ax.set_xticks([-1, -0.5, 0, 0.5])
    ax.set_xlabel("Partial r with cfPWV, adjusted for age"); ax.set_title("Single features"); ax.grid(axis="y", visible=False)
    ax = axs[2]
    m = nz[(nz.kind == "morphology noise") & (nz.learner == "xgboost")]; j = nz[(nz.kind == "timing jitter") & (nz.learner == "xgboost")]
    ax.plot([0, 30, 60], m.dR2.values, "-o", color=SIM, ms=3.8, label="wrist features")
    ax.plot([0, 30, 60], j.dR2.values, "--s", color=SIM, ms=3.8, mfc="white", label="finger–toe delay")
    rv = u[(u.arm == "in vivo") & (u.learner == "xgboost") & (u.baseline == "age") & (u.added == "wrist morphology (5)")].dR2_fold.iloc[0]
    ax.axhline(rv, color=REAL, lw=1.4); ax.text(62, rv + 0.025, f"in vivo: {fmt(rv, sign=True)}", color="#b4471d", fontsize=7.6, ha="right", va="bottom")
    ax.set_xticks([0, 30, 60], ["none", "30%\n(5 ms)", "60%\n(10 ms)"]); ax.set_xlim(-8, 68); ax.set_xlabel("Added error (% SD; jitter)"); ax.set_ylim(-0.1, 0.8)
    ax.set_ylabel("ΔR² over age (XGBoost)"); ax.set_title("Measurement error in silico"); ax.legend(loc="upper right", fontsize=7.6, borderaxespad=0.1, handlelength=1.3, handletextpad=0.4)
    for ax, t in zip(axs, "abc"): tag(ax, t)
    fig.legend(handles=[Patch(color=SIM, label="In silico (PWDB)"), Patch(color=REAL, label="In vivo (Hefei, measured cfPWV)")], loc="upper center", ncol=2, fontsize=7.6, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(w_pad=0.8); save(fig, "fig3_transfer")

def fig_waveforms2():
    from scipy.signal import butter, filtfilt, resample_poly
    rng = np.random.default_rng(3)
    dig = pd.read_csv(PWD / "csv" / "PWs_Digital_PPG.csv"); dig.columns = [c.strip() for c in dig.columns]; dig = dig.set_index("Subject Number")
    hp = pd.read_csv(PWD / "pwdb_haemod_params.csv"); hp.columns = [c.strip() for c in hp.columns]; hp = hp.set_index("Subject Number")
    Z = np.load(VDB / "vitaldb_500.npz"); va = Z["rec_age"]; ens = Z["bp_ens"].astype(float)
    def trim(b): nz = np.where(b != 0)[0]; return b[: nz[-1] + 1] if len(nz) else b
    bands = [(18, 44, "< 45 y"), (45, 55, "45–55 y"), (65, 75, "65–75 y")]
    fig, axs = plt.subplots(2, 2, figsize=(6.5, 5.0), sharex=True, sharey="row", gridspec_kw=dict(height_ratios=[1.25, 1]))
    stats = {}
    for col, src in enumerate(["PWDB", "VitalDB"]):
        for i, (lo, hi, lab) in enumerate(bands):
            if src == "PWDB":
                ids = hp.index[(hp["age [years]"] >= max(lo, 25)) & (hp["age [years]"] <= hi)]
                B = np.array([norm_beat(harmonised(dig.loc[s].values, rng)) for s in ids]); n = len(ids)
            else:
                k = np.where((va >= lo) & (va <= hi))[0]; B = np.array([norm_beat(trim(ens[j])) for j in k]); n = len(k)
            t = np.linspace(0, 1, B.shape[1])
            for row, M in [(0, B), (1, np.array([sdppg(b) for b in B]))]:
                ax = axs[row, col]; mu, sd = M.mean(0), M.std(0)
                ax.fill_between(t, mu - sd, mu + sd, color=AGEPAL[i], alpha=0.07, lw=0); ax.plot(t, mu, color=AGEPAL[i], lw=1.4, ls=[(0, (1.5, 1.2)), (0, (5, 2)), "-"][i], label=f"{lab} (n = {n:,})")
            mu = B.mean(0); ipk = int(np.argmax(mu)); slope = np.max(np.gradient(mu[: ipk + 1]) * (len(mu) - 1))
            stats[(src, i)] = (t[ipk], slope)
            axs[0, col].plot([t[ipk]], [mu[ipk]], "v", color=AGEPAL[i], ms=5, mec="white", mew=0.6, zorder=4)
    for col, src in enumerate(["PWDB", "VitalDB"]):
        y0 = stats[(src, 0)]; y2 = stats[(src, 2)]
        txt = (f"youngest → oldest group\npeak: {y0[0]:.2f} → {y2[0]:.2f} of cycle\nmax. upslope: {y0[1]:.1f} → {y2[1]:.1f} per cycle")
        axs[0, col].text(0.97, 0.70, txt, transform=axs[0, col].transAxes, ha="right", va="top", fontsize=7.6, color=INK,
                         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, lw=0.8))
    axs[0, 0].set_title("Simulated: PWDB finger PPG"); axs[0, 1].set_title("Measured: VitalDB finger PPG")
    axs[0, 0].set_ylabel("PPG (normalised)"); axs[1, 0].set_ylabel("Second derivative (normalised)")
    for ax in axs[1]: ax.set_xlabel("Fraction of cardiac cycle")
    for ax in axs[0]: ax.legend(loc="upper right", fontsize=7.6, borderaxespad=0.2)
    for ax in axs.flat: ax.set_xlim(0, 1)
    axs[0, 0].set_ylim(-0.05, 1.72); axs[0, 0].set_yticks([0, 0.5, 1.0])
    for ax, t in zip(axs.flat, "abcd"): tag(ax, t)
    fig.tight_layout(); save(fig, "fig5_waveforms")

import os
_only = set(os.environ.get("FIGS", "").split()) - {""}
for f in [fig_signature, fig_audit, fig_fewshot, fig_fewshot_draws, fig_age_gap, fig_clinical, fig_overview, fig_aurora, fig_transfer2, fig_waveforms2]:
    if not _only or f.__name__ in _only: f(); print("ok", f.__name__)
