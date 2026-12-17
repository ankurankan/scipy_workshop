"""Build all Python-generated vector PDF figures for the workshop slides.

Writes vector PDFs to figs/out/*.pdf directly from data/*.csv and pgmpy.datasets
using the shared palette and typography in figs/_style.py. Multi-stage figures
(*_1.pdf, *_2.pdf) share identical figure sizes and subplots_adjust margins so
Beamer \\only<1> / \\only<2-> transitions never shift axes.

Run from the repository root (in the workshop Python environment):
    python figs/build_figs.py             # build all figures
    python figs/build_figs.py 01 04 17    # build selected figures by prefix
"""
import math
import sys
import time
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import gaussian_kde
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from pgmpy.base import DAG
from pgmpy.causal_discovery import PC
from pgmpy.datasets import load_dataset
from pgmpy.prediction import DoubleMLRegressor, NaiveAdjustmentRegressor
from pgmpy.inference import CausalInference, VariableElimination
from pgmpy.models import DiscreteBayesianNetwork, LinearGaussianBayesianNetwork
from pgmpy.parameter_estimator import (
    DiscreteBayesianEstimator,
    DiscreteEM,
    DiscreteMLE,
    LinearGaussianMLE,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _style as S  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

S.apply_style()


def wilson_ci(k, n, z=1.96):
    """Wilson score 95% CI for binomial proportion k / n."""
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def targeted_hillstrom(mkt, seed=3):
    """Exact targeted subsample from notebooks/src/06_inference.py."""
    rng = np.random.default_rng(seed)
    z = lambda s: (s - s.mean()) / s.std()
    score = z(mkt.log_history) - z(mkt.recency)
    keep = 1 / (1 + np.exp(-1.5 * np.where(mkt.email == 1, score, -score)))
    return mkt[rng.random(len(mkt)) < keep].reset_index(drop=True)


# =====================================================================
# 01. Kidney Stones — Simpson's paradox (paired slope + case-mix bar)
# =====================================================================
def fig_01_kidney_simpson():
    k = pd.read_csv(DATA / "kidney_stones.csv")

    def rate(df):
        s = int((df["success"] * df["n"]).sum())
        n = int(df["n"].sum())
        lo, hi = wilson_ci(s, n)
        return s / n, lo, hi, s, n

    ov_A, ov_B = rate(k[k.treatment == "A"]), rate(k[k.treatment == "B"])
    sm_A = rate(k[(k["size"] == "small") & (k.treatment == "A")])
    sm_B = rate(k[(k["size"] == "small") & (k.treatment == "B")])
    lg_A = rate(k[(k["size"] == "large") & (k.treatment == "A")])
    lg_B = rate(k[(k["size"] == "large") & (k.treatment == "B")])

    p_lg_A = k[(k.treatment == "A") & (k["size"] == "large")]["n"].sum() / ov_A[4]
    p_lg_B = k[(k.treatment == "B") & (k["size"] == "large")]["n"].sum() / ov_B[4]

    # 2026-12-16: drawn near the size it is shown (labels about 8 pt on the slide);
    # stage 1 overall, stage 2 adds the stone-size strata, stage 3 adds the case mix
    for stage in (1, 2, 3):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(3.35, 2.75), gridspec_kw={"height_ratios": [2.3, 1.0]}
        )
        fig.subplots_adjust(left=0.13, right=0.66, top=0.91, bottom=0.04, hspace=0.62)

        # Top panel: success rate
        ax1.set_xlim(-0.32, 1.32)
        ax1.set_ylim(0.62, 0.98)
        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(["A: open", "B: puncture"])
        ax1.set_yticks([])  # every point carries its value
        S.despine(ax1, left=True)  # the spine would run through the left labels
        ax1.set_title("Success rate" + (" (bars: 95% CI)" if stage >= 2 else ""),
                      fontsize=9.5, fontweight="bold", loc="left", pad=4, color=S.INK)

        # Overall (naive)
        alpha_ov = 1.0 if stage == 1 else 0.55
        lw_ov = 2.4 if stage == 1 else 1.6
        ls_ov = "-" if stage == 1 else "--"
        ax1.plot([0, 1], [ov_A[0], ov_B[0]], color=S.SLATE_DK, lw=lw_ov, ls=ls_ov,
                 marker="o", ms=5.5, alpha=alpha_ov, zorder=4)
        # one decimal, so the two rates subtract to the 4.6-point gap
        ax1.text(-0.09, ov_A[0], f"{ov_A[0]:.1%}", ha="right", va="center",
                 fontsize=9.5, fontweight="bold", color=S.SLATE_DK, alpha=alpha_ov)
        ax1.text(1.09, ov_B[0], f"{ov_B[0]:.1%}", ha="left", va="center",
                 fontsize=9.5, fontweight="bold", color=S.SLATE_DK, alpha=alpha_ov)
        if stage == 1:
            ax1.text(1.62, ov_B[0], "all", ha="left", va="center",
                     fontsize=9.5, color=S.SLATE, clip_on=False)
        else:  # keep the faded overall line labelled once the strata appear
            ax1.text(0.5, (ov_A[0] + ov_B[0]) / 2 + 0.02, "all", ha="center", va="bottom",
                     fontsize=9.5, color=S.SLATE, alpha=alpha_ov)
        if stage == 1:
            ax1.annotate("B +4.6 pts", xy=(0.5, 0.805), xytext=(0.5, 0.90),
                         ha="center", fontsize=9.5, fontweight="bold", color=S.CORAL,
                         arrowprops=dict(arrowstyle="->", color=S.CORAL, lw=1.2))

        if stage >= 2:
            # Small & Large strata: A wins in both (grey vs. mblue)
            for rA, rB, lbl, col, dy_lbl in [
                (sm_A, sm_B, "small:\nA +6.4 pts", S.SLATE_DK, 0.0),
                (lg_A, lg_B, "large:\nA +4.3 pts", S.MBLUE, -0.012),
            ]:
                ax1.plot([0, 1], [rA[0], rB[0]], color=col, lw=2.3, marker="o", ms=5.5, zorder=5)
                for x, r in [(0, rA), (1, rB)]:
                    ax1.plot([x, x], [r[1], r[2]], color=col, lw=1.2, alpha=0.6, zorder=4)
                ax1.text(-0.09, rA[0], f"{rA[0]:.0%}", ha="right", va="center",
                         fontsize=9.5, fontweight="bold", color=col)
                ax1.text(1.09, rB[0] + dy_lbl, f"{rB[0]:.0%}", ha="left", va="center",
                         fontsize=9.5, fontweight="bold", color=col)
                ax1.text(1.62, rB[0] + dy_lbl, lbl, ha="left", va="center",
                         fontsize=9.5, fontweight="bold", color=col, clip_on=False)

        # Bottom panel: case mix (share of large stones), stage 3 only
        ax2.set_xlim(0, 1)
        ax2.set_ylim(-0.6, 1.6)
        S.despine(ax2, left=True, bottom=True)
        ax2.set_xticks([])
        if stage < 3:
            ax2.set_yticks([])
        else:
            ax2.set_yticks([1, 0])
            ax2.set_yticklabels(["A", "B"], fontsize=9.5)
            ax2.tick_params(axis="y", length=0)
            ax2.set_title("Share of large stones", fontsize=9.5,
                          fontweight="bold", loc="left", pad=2, color=S.INK)
            for y, pl in [(1, p_lg_A), (0, p_lg_B)]:
                ax2.barh(y, pl, height=0.62, color=S.MBLUE, alpha=0.82)
                ax2.barh(y, 1 - pl, left=pl, height=0.62, color=S.SLATE_LT, edgecolor=S.SLATE_DK, lw=0.6)
                ax2.text(pl / 2, y, f"{pl:.0%}", ha="center", va="center",
                         fontsize=9.5, fontweight="bold", color="white")

        S.save_pdf(fig, f"01_kidney_simpson_{stage}")


# =====================================================================
# 02. Birth Weight Collider — Congenital defects reversal (2.87M births)
# =====================================================================
def fig_02_birthweight_collider():
    bd = pd.read_csv(DATA / "birth_defects_1991.csv")

    def def_rate(sub):
        d = int((sub["defect"] * sub["n"]).sum())
        n = int(sub["n"].sum())
        lo, hi = wilson_ci(d, n)
        return 1000 * d / n, 1000 * lo, 1000 * hi

    all_ns = def_rate(bd[bd.smoker == 0])
    all_sm = def_rate(bd[bd.smoker == 1])
    low_ns = def_rate(bd[(bd.low_weight == 1) & (bd.smoker == 0)])
    low_sm = def_rate(bd[(bd.low_weight == 1) & (bd.smoker == 1)])

    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=(4.5, 3.45))
        fig.subplots_adjust(left=0.16, right=0.95, top=0.86, bottom=0.19)

        ax.set_xlim(0.35, 2.65)
        ax.set_ylim(0, 62)
        ax.set_yticks([0, 20, 40, 60])
        ax.set_ylabel("Birth defects per 1,000 births")
        ax.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_xticks([1, 2])
        n_low = int(bd.loc[bd.low_weight == 1, "n"].sum())
        ax.set_xticklabels(["All births\n(2.87M)", f"Low weight (<2.5 kg)\n({n_low / 1000:.0f}k)" if stage == 2 else ""])

        def draw_pair(xc, ns, sm, rr_color, rr_text):
            dx = 0.19
            # non-smokers (slate) vs smokers (coral/teal accent)
            ax.vlines(xc - dx, 0, ns[0], color=S.SLATE_LT, lw=12, zorder=2)
            ax.vlines(xc + dx, 0, sm[0], color=S.SLATE, lw=12, zorder=2)
            ax.plot(xc - dx, ns[0], "o", color=S.SLATE_DK, ms=5.5, zorder=4)
            ax.plot(xc + dx, sm[0], "o", color=S.INK, ms=5.5, zorder=4)
            ax.plot([xc - dx, xc + dx], [ns[0], sm[0]], color=rr_color, lw=2.0, zorder=3)
            ax.text(xc - dx, ns[0] + 2.4, f"{ns[0]:.1f}", ha="center", va="bottom",
                    fontsize=9.3, color=S.SLATE_DK)
            ax.text(xc + dx, sm[0] + 2.4, f"{sm[0]:.1f}", ha="center", va="bottom",
                    fontsize=9.3, fontweight="bold", color=S.INK)
            # Ratio label (plain text, no decorative box)
            ymax = max(ns[0], sm[0]) + 8.5
            ax.text(xc, ymax, rr_text, ha="center", va="bottom", fontsize=9.2,
                    fontweight="bold", color=rr_color)

        draw_pair(1.0, all_ns, all_sm, S.TEAL, f"ratio {all_sm[0]/all_ns[0]:.2f}x")
        if stage == 2:
            draw_pair(2.0, low_ns, low_sm, S.CORAL, f"ratio {low_sm[0]/low_ns[0]:.2f}x")

        # Clean top legend
        p1 = mpatches.Patch(color=S.SLATE_LT, label="Non-smokers")
        p2 = mpatches.Patch(color=S.SLATE, label="Smokers")
        ax.legend(handles=[p1, p2], loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.15),
                  handlelength=1.1, columnspacing=1.2)

        S.save_pdf(fig, f"02_birthweight_collider_{stage}")


# =====================================================================
# 03. UCB Admissions — Mediator (Department dumbbell + applicant share)
# =====================================================================
def fig_03_ucb_mediator():
    u = pd.read_csv(DATA / "ucb_admissions.csv")
    tot_m = u[u.female == 0]["n"].sum()
    tot_f = u[u.female == 1]["n"].sum()
    ov_m = (u[u.female == 0].admitted * u[u.female == 0].n).sum() / tot_m
    ov_f = (u[u.female == 1].admitted * u[u.female == 1].n).sum() / tot_f

    depts = ["A", "B", "C", "D", "E", "F"]
    rows = []
    for d in depts:
        sub = u[u.department == d]
        nm = sub[sub.female == 0]["n"].sum()
        nf = sub[sub.female == 1]["n"].sum()
        rm = (sub[sub.female == 0].admitted * sub[sub.female == 0].n).sum() / nm
        rf = (sub[sub.female == 1].admitted * sub[sub.female == 1].n).sum() / nf
        rows.append((d, rm, rf, nm / tot_m, nf / tot_f))

    for stage in (1, 2):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(3.45, 2.85), gridspec_kw={"width_ratios": [2.0, 1.0]}
        )
        # 2026-12-16: drawn near the size it is shown (labels about 8 pt on the slide);
        # gap lines neutral (red/green mean wrong/right elsewhere in the deck)
        fig.subplots_adjust(left=0.20, right=0.97, top=0.87, bottom=0.15, wspace=0.12)

        ys = [7.2, 5.6, 4.6, 3.6, 2.6, 1.6, 0.6]
        ylabels = ["All", "A", "B", "C", "D", "E", "F"]

        ax1.set_xlim(-0.12, 1.04)  # room for the labels beside the outer dots
        ax1.set_ylim(-0.1, 8.0)
        ax1.set_xticks([0, 0.4, 0.8])
        ax1.set_xticklabels(["0%", "40%", "80%"])
        ax1.set_xlabel("Admission rate")
        ax1.set_yticks(ys if stage == 2 else [ys[0]])
        ax1.set_yticklabels(ylabels if stage == 2 else [ylabels[0]])
        ax1.grid(axis="x", color=S.GRID, linewidth=0.7)
        ax1.set_axisbelow(True)

        # Overall row (grey = Men, mblue = Women; the gap line is neutral)
        ax1.plot([ov_f, ov_m], [ys[0], ys[0]], color=S.SLATE, lw=2.8, zorder=3)
        ax1.scatter([ov_m], [ys[0]], color=S.SLATE_DK, s=62, zorder=5, label="Men")
        ax1.scatter([ov_f], [ys[0]], color=S.MBLUE, s=62, zorder=5, label="Women")
        # one decimal, so the two rates subtract to (within rounding) the 14.2-point gap;
        # offset so the labels clear the dots
        ax1.text(ov_m + 0.07, ys[0], f"{ov_m:.1%}", va="center", ha="left",
                 fontsize=9.2, fontweight="bold", color=S.SLATE_DK)
        ax1.text(ov_f - 0.07, ys[0], f"{ov_f:.1%}", va="center", ha="right",
                 fontsize=9.2, fontweight="bold", color=S.MBLUE)
        ax1.text((ov_f + ov_m) / 2, ys[0] + 0.45, "−14.2 pts", va="bottom", ha="center",
                 fontsize=9.5, fontweight="bold", color=S.INK)

        if stage == 2:
            ax1.axhline(6.4, color=S.SLATE_LT, lw=0.9, ls="--")
            for y, (d, rm, rf, _, _) in zip(ys[1:], rows):
                ax1.plot([rm, rf], [y, y], color=S.SLATE_LT, lw=2.2, zorder=3)
                ax1.scatter([rm], [y], color=S.SLATE_DK, s=46, zorder=5)
                ax1.scatter([rf], [y], color=S.MBLUE, s=46, zorder=5)
                if d == "A":
                    ax1.text(rf + 0.06, y, f"{rf:.0%}", va="center", ha="left",
                             fontsize=9.5, color=S.MBLUE, fontweight="bold")
                    ax1.text(rm - 0.06, y, f"{rm:.0%}", va="center", ha="right",
                             fontsize=9.5, color=S.SLATE_DK)

        ax1.legend(loc="upper left", ncol=2, bbox_to_anchor=(-0.02, 1.19),
                   handletextpad=0.2, columnspacing=0.8)

        # Right panel: share of each gender's applications going to each department
        ax2.set_xlim(0, 0.42)
        ax2.set_ylim(-0.1, 8.0)
        ax2.set_yticks([])
        S.despine(ax2, left=True)
        if stage == 1:
            ax2.set_xticks([])
            ax2.spines["bottom"].set_visible(False)
        else:
            ax2.set_xticks([0, 0.4])
            ax2.set_xticklabels(["0%", "40%"])
            ax2.set_xlabel("Applied")
            ax2.grid(axis="x", color=S.GRID, linewidth=0.7)
            ax2.set_axisbelow(True)
            ax2.axhline(6.4, color=S.SLATE_LT, lw=0.9, ls="--")
            for y, (d, _, _, sm, sf) in zip(ys[1:], rows):
                ax2.barh(y + 0.16, sm, height=0.28, color=S.SLATE, alpha=0.80)
                ax2.barh(y - 0.16, sf, height=0.28, color=S.MBLUE, alpha=0.85)
            ax2.text(0.21, 7.2, "93% of\nwomen:\nC–F", ha="center", va="center",
                     fontsize=9.5, fontweight="bold", color=S.MBLUE)

        S.save_pdf(fig, f"03_ucb_mediator_{stage}")


# =====================================================================
# 04. Hormone Therapy vs. WHI RCT — Proxies fail to shut back door
# =====================================================================
def fig_04_hormone_proxy():
    h = pd.read_csv(DATA / "hormone_therapy.csv")
    within_15 = h.months <= 180
    h["death"] = (within_15 & (h.cause != "alive")).astype(int)
    RISK = ["smoker", "obese", "diabetes", "high_bp", "fair_poor_health"]
    SOCIAL = ["college", "low_income", "white"]

    def rr_ci(adj):
        f = "death ~ hormones" + "".join(f" + {c}" for c in adj)
        fit = smf.glm(f, data=h, family=sm.families.Poisson()).fit(cov_type="HC0")
        return np.exp([fit.params["hormones"], *fit.conf_int().loc["hormones"]])

    nh_crude = rr_ci([])
    nh_risk = rr_ci(["age"] + RISK)
    nh_full = rr_ci(["age"] + RISK + SOCIAL)
    # Published landmark trial & NHS estimates (Grodstein NEJM 1996; Rossouw JAMA 2002)
    whi_death = (0.98, 0.82, 1.18)
    nhs_chd = (0.39, 0.19, 0.78)
    whi_chd = (1.29, 1.02, 1.63)

    items = [
        # (y, label, (est, lo, hi), color, min_stage)
        (6.0, "NHANES crude", nh_crude, S.SLATE, 1),
        (5.1, "+ age & 5 health risks", nh_risk, S.SLATE_DK, 1),
        (4.2, "+ 3 social proxies (8 total)", nh_full, S.CORAL, 1),
        (3.2, "WHI randomized trial", whi_death, S.TEAL, 2),
        (1.6, "Nurses' Health (adj.)", nhs_chd, S.CORAL, 1),
        (0.6, "WHI randomized trial", whi_chd, S.TEAL, 2),
    ]

    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=(5.15, 3.8))
        fig.subplots_adjust(left=0.39, right=0.85, top=0.91, bottom=0.15)

        ax.set_xscale("log")
        ax.set_xlim(0.17, 2.05)
        ax.set_ylim(-0.05, 6.85)
        ax.set_xticks([0.25, 0.5, 1.0, 1.5])
        ax.set_xticklabels(["0.25", "0.5", "1.0", "1.5"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("Risk / hazard ratio (95% CI, log scale)")
        ax.axvline(1.0, color=S.SLATE_DK, ls="--", lw=1.1, zorder=1)
        ax.text(1.02, 6.62, "no effect", fontsize=8.3, color=S.SLATE, ha="left", va="top")

        # Group dividers & headers
        ax.axhline(2.45, color=S.SLATE_LT, lw=0.9)
        ax.text(0.18, 6.65, "All-cause mortality", fontsize=9.0, fontweight="bold",
                color=S.INK, ha="left", va="top")
        ax.text(0.18, 2.25, "Coronary heart disease", fontsize=9.0, fontweight="bold",
                color=S.INK, ha="left", va="top")

        shown = [it for it in items if it[4] <= stage]
        ax.set_yticks([it[0] for it in shown])
        ax.set_yticklabels([it[1] for it in shown], fontsize=9.1)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=S.GRID, linewidth=0.6)
        ax.set_axisbelow(True)

        for y, _, (est, lo, hi), col, _ in shown:
            marker = "D" if col == S.TEAL else "o"
            ax.plot([lo, hi], [y, y], color=col, lw=2.2, zorder=3)
            ax.scatter([est], [y], color=col, s=52, marker=marker, zorder=4)
            ax.text(2.12, y, f"{est:.2f}", va="center", ha="left",
                    fontsize=9.1, fontweight="bold", color=col)

        ax.text(0.50, 0.04, "← looks protective", ha="center", va="bottom",
                fontsize=7.8, color=S.SLATE, style="italic")
        S.save_pdf(fig, f"04_hormone_proxy_{stage}")


# =====================================================================
# 05. K562 TPX2 vs NUF2 — Real single-cell seeing vs. CRISPR doing
# =====================================================================
def fig_05_k562_tpx2_nuf2():
    g = pd.read_csv(DATA / "k562_tpx2_nuf2.csv")
    cells = pd.read_csv(DATA / "k562_genes.csv")
    ctrl_raw = g[g.knockdown == "none"].reset_index(drop=True)
    kd_tpx2 = g[g.knockdown == "TPX2"]
    kd_nuf2 = g[g.knockdown == "NUF2"]

    # G2/M proxy score (7 other cell-cycle genes) on control cells
    ctrl_log = cells[cells.knockdown == "none"].reset_index(drop=True)
    other_g2m = ["CDK1", "NDC80", "SMC4", "TTK", "RANGAP1", "CKAP5", "CENPE"]
    phase_score = ctrl_log[other_g2m].mean(axis=1).to_numpy()

    # Percentage change in mean NUF2 vs all control cells (+ bootstrap 95% CIs)
    rng = np.random.default_rng(42)
    base_nuf2 = ctrl_raw.NUF2.mean()
    base_tpx2 = ctrl_raw.TPX2.mean()

    def pct_ci(vals, base, n_boot=1000):
        vals = np.asarray(vals)
        est = vals.mean() / base - 1.0
        boots = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1) / base - 1.0
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return 100 * est, 100 * lo, 100 * hi

    see_no_tpx2 = pct_ci(ctrl_raw.loc[ctrl_raw.TPX2 == 0, "NUF2"], base_nuf2)
    do_tpx2 = pct_ci(kd_tpx2["NUF2"], base_nuf2)
    do_nuf2 = pct_ci(kd_nuf2["TPX2"], base_tpx2)

    # Sample 1,500 control cells for crisp scatter (avoids bloated PDF size)
    idx = rng.choice(len(ctrl_log), size=1500, replace=False)
    x_sc = ctrl_log["TPX2"].to_numpy()[idx]
    y_sc = ctrl_log["NUF2"].to_numpy()[idx]
    c_sc = phase_score[idx]
    # Binned mean curve on all 10,691 control cells
    bins = np.linspace(0, np.percentile(ctrl_log["TPX2"], 98), 8)
    bx, by = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (ctrl_log["TPX2"] >= b0) & (ctrl_log["TPX2"] < b1)
        if m.sum() > 20:
            bx.append(ctrl_log.loc[m, "TPX2"].mean())
            by.append(ctrl_log.loc[m, "NUF2"].mean())

    for stage in (1, 2):
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(5.5, 3.45), gridspec_kw={"width_ratios": [1.15, 1.0]}
        )
        fig.subplots_adjust(left=0.11, right=0.97, top=0.87, bottom=0.19, wspace=0.42)

        # Left: single-cell scatter shaded by latent G2/M phase score (mpurp ramp)
        from matplotlib.colors import LinearSegmentedColormap
        purp_cmap = LinearSegmentedColormap.from_list("latent_purp", ["#D8D8D8", S.MPURP])
        sc = ax1.scatter(x_sc, y_sc, c=c_sc, cmap=purp_cmap, s=7, alpha=0.45,
                         edgecolors="none", rasterized=True)
        ax1.plot(bx, by, color=S.CORAL, lw=2.3, marker="o", ms=4.5, zorder=5)
        ax1.set_xlabel("TPX2 (log expression)")
        ax1.set_ylabel("NUF2 (log expression)")
        ax1.set_title("Unperturbed cells (r = 0.27)", fontsize=9.8, fontweight="bold", pad=6)
        ax1.set_xlim(-0.1, np.percentile(x_sc, 99.2))
        ax1.set_ylim(-0.1, np.percentile(y_sc, 99.2))
        ax1.text(0.96, 0.06, "shade: cell-cycle\nphase score", transform=ax1.transAxes,
                 ha="right", va="bottom", fontsize=7.8, color=S.SLATE_DK,
                 bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))

        # Right: Seeing vs Doing effect with 95% CIs
        ax2.axhline(0, color=S.SLATE_DK, ls="--", lw=1.0, zorder=1)
        ax2.set_ylim(-60, 26)
        ax2.set_yticks([-40, -20, 0])
        ax2.set_yticklabels(["−40%", "−20%", "0%"])
        ax2.set_ylabel("Change in target gene")
        ax2.set_title("Seeing vs. CRISPR doing", fontsize=9.8, fontweight="bold", pad=6)
        ax2.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax2.set_axisbelow(True)

        pts = [(0, "No TPX2\ndetected\n(seeing)", see_no_tpx2, S.CORAL)]
        if stage == 2:
            pts.append((1, "TPX2\nsilenced\n(doing)", do_tpx2, S.TEAL))
            pts.append((2, "NUF2\nsilenced\n(reverse)", do_nuf2, S.TEAL))

        ax2.set_xlim(-0.5, 2.5)
        ax2.set_xticks([p[0] for p in pts])
        ax2.set_xticklabels([p[1] for p in pts], fontsize=8.3)
        for x, _, (est, lo, hi), col in pts:
            ax2.vlines(x, 0, est, color=col, lw=2.5, alpha=0.45, zorder=2)
            ax2.plot([x, x], [lo, hi], color=col, lw=2.2, zorder=3)
            ax2.scatter([x], [est], color=col, s=55, zorder=4)
            va = "top" if est < 0 else "bottom"
            dy = -3.0 if est < 0 else 2.5
            ax2.text(x, (lo if est < 0 else hi) + dy, f"{est:+.0f}%",
                     ha="center", va=va, fontsize=9.1, fontweight="bold", color=col)

        S.save_pdf(fig, f"05_k562_tpx2_nuf2_{stage}")


# =====================================================================
# 06. K562 PC Gene Network (Clean curved edges, amber undirected edges)
# =====================================================================
def fig_06_k562_network():
    cells = pd.read_csv(DATA / "k562_genes.csv")
    genes = [c for c in cells.columns if c != "knockdown"]
    cell_cycle, ribosome = genes[:9], genes[9:]
    control = cells[cells.knockdown == "none"][genes]
    sample = control.sample(3000, random_state=0)

    pdag = PC(ci_test="pearsonr", significance_level=0.001, max_cond_vars=3,
              return_type="pdag", show_progress=False).fit(sample).causal_graph_
    directed = sorted(pdag.directed_edges)
    undirected = sorted({tuple(sorted(e)) for e in pdag.undirected_edges})

    def ring(names, cx, radius):
        return {
            g: (cx + radius * math.sin(2 * math.pi * i / len(names)),
                radius * math.cos(2 * math.pi * i / len(names)))
            for i, g in enumerate(names)
        }

    pos = {**ring(cell_cycle, 0.0, 1.55), **ring(ribosome, 5.1, 1.65)}

    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=(8.0, 3.65))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.11)
        ax.set_xlim(-2.25, 7.45)
        ax.set_ylim(-2.25, 2.15)
        ax.set_aspect("equal")
        ax.axis("off")

        # Directed edges (gently curved so chords separate; grey structure)
        for u, v in directed:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            patch = mpatches.FancyArrowPatch(
                (x1, y1), (x2, y2),
                connectionstyle="arc3,rad=0.14",
                arrowstyle="-|>,head_length=5,head_width=2.8",
                color=S.SLATE, alpha=0.45 if stage == 2 else 0.55,
                lw=1.0, shrinkA=16, shrinkB=16, zorder=1,
            )
            ax.add_patch(patch)

        # Undirected edges
        for u, v in undirected:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            col = S.MRED if stage == 2 else S.SLATE
            lw = 2.4 if stage == 2 else 1.0
            alp = 0.95 if stage == 2 else 0.55
            patch = mpatches.FancyArrowPatch(
                (x1, y1), (x2, y2),
                connectionstyle="arc3,rad=0.10",
                arrowstyle="-",
                color=col, alpha=alp, lw=lw, shrinkA=16, shrinkB=16, zorder=2 if stage == 2 else 1,
            )
            ax.add_patch(patch)

        # Gene node labels (neutral var-style nodes matching main.tex)
        for g, (x, y) in pos.items():
            ax.text(x, y, g, ha="center", va="center", fontsize=8.4,
                    color=S.INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.24", fc="#F5F5F5", ec="#808080", lw=0.85))

        # Module captions & center annotations (plain text, no decorative boxes)
        ax.text(0.0, -2.18, "Cell cycle (9 genes)", ha="center", va="top",
                fontsize=9.6, fontweight="bold", color=S.INK)
        ax.text(5.1, -2.18, "Ribosome (10 genes)", ha="center", va="top",
                fontsize=9.6, fontweight="bold", color=S.INK)
        ax.text(2.55, 0.25, "0 edges\nbetween\nmodules", ha="center", va="center",
                fontsize=8.8, color=S.SLATE_DK)
        if stage == 2:
            ax.text(2.55, -1.05, "9 undirected\n(red)", ha="center", va="center",
                    fontsize=8.6, fontweight="bold", color=S.MRED)

        S.save_pdf(fig, f"06_k562_network_{stage}")


# =====================================================================
# 07. Sparse Cells Need a Prior — Shrinkage curves + cell-count breakdown
# =====================================================================
def fig_07_sparse_priors():
    a = load_dataset("adult").data
    a_c = a.dropna(subset=["occup"])
    age_grp = pd.cut(a_c["age"], [16, 29, 44, 59, 90], labels=["17-29", "30-44", "45-59", "60-90"]).astype(str)
    counts = a_c.assign(Age=age_grp).groupby(["Age", "sex", "educ-num", "occup"], observed=False).size()
    total_cells = 4 * 2 * 16 * a_c["occup"].nunique()
    non_empty = counts[counts > 0]
    n_empty = total_cells - len(non_empty)
    n_tiny = int(((non_empty >= 1) & (non_empty <= 3)).sum())
    n_rest = int((non_empty >= 4).sum())

    ns = np.arange(0, 26)
    # 0 high earners out of n people in one of 1,792 parent configs (2 income states)
    bdeu_alpha = 5.0 / (total_cells * 2)  # 5 / 3584
    p_bdeu = bdeu_alpha / (ns + 2 * bdeu_alpha)
    p_k2 = 1.0 / (ns + 2.0)
    p_mle = np.zeros_like(ns, dtype=float)
    p_mle[0] = 0.5  # pgmpy uniform fallback for 0/0

    for stage in (1, 2):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(4.85, 3.75), gridspec_kw={"height_ratios": [2.2, 1.0]}
        )
        fig.subplots_adjust(left=0.14, right=0.96, top=0.92, bottom=0.13, hspace=0.48)

        ax1.set_xlim(-0.8, 26.2)
        ax1.set_ylim(-0.08, 0.56)
        ax1.set_yticks([0, 0.25, 0.5])
        ax1.set_ylabel(r"$P(\mathrm{Income}>50\mathrm{K})$")
        ax1.set_xlabel("Cell sample size n (with 0 high earners observed)")
        ax1.set_title("Effect of prior in sparse cells", fontsize=9.8, fontweight="bold", loc="left", pad=4)
        ax1.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax1.set_axisbelow(True)

        # Highlight n = 1
        ax1.axvline(1, color=S.SLATE_LT, ls=":", lw=1.2)
        ax1.plot(ns[1:], p_mle[1:], color=S.SLATE_DK, lw=2.3, zorder=3)
        ax1.scatter([1], [0.0], color=S.SLATE_DK, s=42, zorder=5)
        ax1.scatter([0], [0.5], facecolors="white", edgecolors=S.SLATE_DK, s=45, lw=1.6, zorder=5)
        ax1.text(1.4, 0.495, "MLE at n=0: 0/0 → 0.50", fontsize=8.0, color=S.SLATE)
        ax1.text(19.0, -0.025, "MLE = 0.00", ha="center", va="top", fontsize=8.5,
                 fontweight="bold", color=S.SLATE_DK)

        if stage == 2:
            ax1.plot(ns, p_bdeu, color=S.INDIGO, lw=2.1, ls="--", zorder=4)
            ax1.plot(ns, p_k2, color=S.CORAL, lw=2.5, zorder=4)
            ax1.scatter([1], [p_k2[1]], color=S.CORAL, s=50, zorder=6)
            ax1.annotate("K2 at n=1: 0.33", xy=(1, p_k2[1]), xytext=(4.8, 0.36),
                         fontsize=8.8, fontweight="bold", color=S.CORAL,
                         arrowprops=dict(arrowstyle="->", color=S.CORAL, lw=1.2))
            ax1.text(16.0, 0.115, "K2 (strong)", fontsize=8.7, fontweight="bold", color=S.CORAL)
            ax1.annotate("BDeu(5) at n=1: 0.001", xy=(1, p_bdeu[1]), xytext=(5.5, 0.155),
                         fontsize=8.5, fontweight="bold", color=S.INDIGO,
                         arrowprops=dict(arrowstyle="->", color=S.INDIGO, lw=1.1))

        # Bottom: breakdown of the 1,792 Adult parent cells
        ax2.set_xlim(0, total_cells)
        ax2.set_ylim(-0.5, 0.7)
        ax2.set_yticks([])
        ax2.set_xticks([])
        S.despine(ax2, left=True, bottom=True)
        ax2.set_title(f"Adult Income CPT: {total_cells:,} parent combinations", fontsize=9.2,
                      fontweight="bold", loc="left", pad=2)
        ax2.barh(0, n_empty, height=0.58, color=S.MRED, alpha=0.82)
        ax2.barh(0, n_tiny, left=n_empty, height=0.58, color=S.MRED_MD)
        ax2.barh(0, n_rest, left=n_empty + n_tiny, height=0.58, color=S.SLATE_LT)
        ax2.text(n_empty / 2, 0, f"{n_empty} empty", ha="center", va="center",
                 fontsize=8.3, fontweight="bold", color="white")
        ax2.text(n_empty + n_tiny / 2, 0, f"{n_tiny}\n(1–3)", ha="center", va="center",
                 fontsize=8.0, fontweight="bold", color=S.INK)
        ax2.text(n_empty + n_tiny + n_rest / 2, 0, f"{n_rest} (4+ rows)", ha="center", va="center",
                 fontsize=8.3, color=S.INK)

        S.save_pdf(fig, f"07_sparse_priors_{stage}")


# =====================================================================
# 08. EM Learns a Hidden Cause — Overlapping KDE of held-out G2/M score
# =====================================================================
def fig_08_em_latent_phase():
    cells = pd.read_csv(DATA / "k562_genes.csv")
    ctrl = cells[cells.knockdown == "none"].reset_index(drop=True)
    indicators = ["TPX2", "NUF2", "CDK1", "NDC80"]
    held_out = ["SMC4", "TTK", "RANGAP1", "CKAP5", "CENPE"]
    high_low = pd.DataFrame({g: (ctrl[g] > ctrl[g].median()).astype(int) for g in indicators})

    model = DiscreteBayesianNetwork([("phase", g) for g in indicators], latents={"phase"})
    model.fit(high_low, estimator=DiscreteEM(latent_card={"phase": 2}, max_iter=500,
                                             rng=0, show_progress=False))
    tpx2 = model.get_cpds("TPX2")
    high = max(tpx2.state_names["phase"], key=lambda s: tpx2.get_value(TPX2=1, phase=s))
    ve = VariableElimination(model)
    post_map = {
        r: ve.query(["phase"], evidence=dict(zip(indicators, r)), show_progress=False)
        .get_value(phase=high)
        for r in high_low.drop_duplicates().itertuples(index=False)
    }
    post = np.array([post_map[r] for r in high_low.itertuples(index=False)])
    score = ctrl[held_out].mean(axis=1).to_numpy()
    r_val = np.corrcoef(post, score)[0, 1]

    s_low = score[post <= 0.5]
    s_hi = score[post > 0.5]
    xs = np.linspace(0, 1.65, 250)
    kde_low = gaussian_kde(s_low)(xs)
    kde_hi = gaussian_kde(s_hi)(xs)

    fig, ax = plt.subplots(figsize=(4.8, 3.45))
    fig.subplots_adjust(left=0.13, right=0.96, top=0.88, bottom=0.18)

    ax.fill_between(xs, kde_low, color=S.SLATE_LT, alpha=0.55, zorder=2)
    ax.plot(xs, kde_low, color=S.SLATE_DK, lw=2.2, zorder=3)
    ax.fill_between(xs, kde_hi, color=S.PURPLE_LT, alpha=0.65, zorder=2)
    ax.plot(xs, kde_hi, color=S.PURPLE, lw=2.3, zorder=4)

    m_lo, m_hi = s_low.mean(), s_hi.mean()
    ax.axvline(m_lo, color=S.SLATE_DK, ls="--", lw=1.4, zorder=4)
    ax.axvline(m_hi, color=S.PURPLE, ls="--", lw=1.4, zorder=4)

    ymax = max(kde_low.max(), kde_hi.max()) * 1.32
    ax.set_xlim(0, 1.6)
    ax.set_ylim(0, ymax)
    ax.set_yticks([])
    S.despine(ax, left=True)
    ax.set_xlabel("Mean log-expression of 5 held-out G2/M genes")
    ax.set_title("Held-out gene score by EM-learned phase", fontsize=9.8, fontweight="bold",
                 loc="left", pad=6)

    ax.text(m_lo - 0.04, ymax * 0.96, f"EM: low\nmean {m_lo:.2f}", ha="right", va="top",
            fontsize=8.8, fontweight="bold", color=S.SLATE_DK)
    ax.text(m_hi + 0.04, ymax * 0.96, f"EM: high\nmean {m_hi:.2f}", ha="left", va="top",
            fontsize=8.8, fontweight="bold", color=S.PURPLE)
    ax.text(1.56, ymax * 0.45, f"r = {r_val:.2f}\nwith 5 unseen\nmitosis genes",
            ha="right", va="center", fontsize=8.8, fontweight="bold", color=S.MPURP)

    S.save_pdf(fig, "08_em_latent_phase")


# =====================================================================
# 09. Census Posterior Predictive Check (Curve + residual strip)
# =====================================================================
def fig_09_census_ppc():
    a = load_dataset("adult").data.dropna(subset=["occup"])
    census = pd.DataFrame({
        "Age": pd.cut(a["age"], [16, 29, 44, 59, 90],
                      labels=["17-29", "30-44", "45-59", "60-90"]).astype(str),
        "Sex": a["sex"].astype(str),
        "Education": a["educ-num"],
        "Occupation": a["occup"].astype(str),
        "Income": (a["Income"] == ">50K").astype(int),
    })
    states = {
        "Age": ["17-29", "30-44", "45-59", "60-90"],
        "Sex": ["Female", "Male"],
        "Education": list(range(1, 17)),
        "Occupation": sorted(census.Occupation.unique()),
        "Income": [0, 1],
    }
    base_edges = [
        ("Age", "Education"), ("Age", "Occupation"), ("Age", "Income"),
        ("Sex", "Occupation"), ("Sex", "Income"),
        ("Education", "Occupation"), ("Education", "Income"),
        ("Occupation", "Income"),
    ]
    m1 = DiscreteBayesianNetwork(base_edges)
    m1.fit(census, estimator=DiscreteMLE(state_names=states))
    m2 = DiscreteBayesianNetwork(base_edges + [("Sex", "Education")])
    m2.fit(census, estimator=DiscreteMLE(state_names=states))

    obs = census.groupby("Education").Income.mean()
    sim1 = m1.simulate(500_000, rng=0, show_progress=False).groupby("Education", observed=False).Income.apply(lambda s: (s == 1).mean())
    sim2 = m2.simulate(500_000, rng=0, show_progress=False).groupby("Education", observed=False).Income.apply(lambda s: (s == 1).mean())
    lvls = obs.index.to_numpy()

    for stage in (1, 2):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(7.6, 3.85), sharex=True, gridspec_kw={"height_ratios": [2.35, 1.0]}
        )
        fig.subplots_adjust(left=0.10, right=0.97, top=0.95, bottom=0.13, hspace=0.14)

        ax1.plot(lvls, obs, color=S.SLATE_DK, lw=2.3, marker="o", ms=5.0,
                 label="Census (30,718 rows)", zorder=3)
        ax1.plot(lvls, sim1, color=S.CORAL, lw=2.0, ls="--", marker="o", ms=5.0,
                 mfc="white", label="Simulated (no Sex → Education)", zorder=4)
        if stage == 2:
            ax1.plot(lvls, sim2, color=S.TEAL, lw=2.1, ls="-.", marker="^", ms=5.2,
                     label="Simulated (+ Sex → Education)", zorder=5)

        ax1.set_ylim(-0.02, 0.82)
        ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax1.set_ylabel(r"$P(\mathrm{Income} > 50\mathrm{K})$")
        ax1.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax1.set_axisbelow(True)
        ax1.legend(loc="upper left", frameon=False, fontsize=9.3)

        # Callout at level 15
        ax1.annotate(
            f"Level 15: {sim1[15]:.2f} vs. {obs[15]:.2f}\n(16% women vs. 32% overall)",
            xy=(15, sim1[15] - 0.02), xytext=(13.7, 0.14),
            ha="center", fontsize=8.7, fontweight="bold", color=S.CORAL,
            arrowprops=dict(arrowstyle="->", color=S.MRED, lw=1.2),
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.9),
        )

        # Residual strip
        ax2.axhline(0, color=S.SLATE_DK, lw=0.9, ls="--")
        res1 = (sim1 - obs).to_numpy()
        ax2.vlines(lvls - 0.14, 0, res1, color=S.CORAL, lw=2.4, zorder=3)
        ax2.scatter(lvls - 0.14, res1, color=S.CORAL, s=26, zorder=4)
        if stage == 2:
            res2 = (sim2 - obs).to_numpy()
            ax2.vlines(lvls + 0.14, 0, res2, color=S.TEAL, lw=2.4, zorder=3)
            ax2.scatter(lvls + 0.14, res2, color=S.TEAL, s=26, marker="^", zorder=4)

        ax2.set_ylim(-0.085, 0.035)
        ax2.set_yticks([-0.06, 0.0])
        ax2.set_yticklabels(["−.06", "0"])
        ax2.set_ylabel("Sim − real", fontsize=9.0)
        ax2.set_xlim(0.5, 16.5)
        ax2.set_xticks([1, 4, 9, 13, 16])
        ax2.set_xticklabels(["1", "4", "HS 9", "BA 13", "16"])
        ax2.set_xlabel("Education level")
        ax2.grid(axis="y", color=S.GRID, linewidth=0.6)
        ax2.set_axisbelow(True)

        S.save_pdf(fig, f"09_census_ppc_{stage}")


# =====================================================================
# 10. K562 Knockdown Predictions — Dumbbell plot (Observed vs Predicted)
# =====================================================================
def fig_10_k562_knockdown_pred():
    cells = pd.read_csv(DATA / "k562_genes.csv")
    names = [c for c in cells.columns if c != "knockdown"]
    control = cells[cells.knockdown == "none"][names]

    dag = PC(ci_test="pearsonr", significance_level=0.001, max_cond_vars=3,
             return_type="dag", show_progress=False).fit(control.sample(3000, random_state=0)).causal_graph_
    genes = LinearGaussianBayesianNetwork(sorted(dag.edges()))
    genes.fit(control, estimator=LinearGaussianMLE())

    def get_shifts(kd, show):
        lvl = cells[cells.knockdown == kd][kd].mean()
        sim = genes.simulate(100_000, do={kd: lvl}, rng=0)
        pred = sim[show].mean() - control[show].mean()
        obs = cells[cells.knockdown == kd][show].mean() - control[show].mean()
        return obs, pred

    rps_genes = ["RPS6", "RPS9", "RPS19", "RPL23", "RPS3", "RPL31"]
    tpx_genes = ["NUF2", "NDC80", "CKAP5", "CENPE"]
    obs_r, pred_r = get_shifts("RPS12", rps_genes)
    obs_t, pred_t = get_shifts("TPX2", tpx_genes)

    for stage in (1, 2):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6))
        fig.subplots_adjust(left=0.10, right=0.97, top=0.83, bottom=0.17, wspace=0.32)

        def draw_panel(ax, gl, obs, pred, title, note_fn=None):
            ys = np.arange(len(gl))[::-1]
            ax.axvline(0, color=S.SLATE_DK, ls="--", lw=1.0, zorder=1)
            ax.set_xlim(-1.08, 0.10)
            ax.set_ylim(-0.6, len(gl) - 0.35)
            ax.set_yticks(ys)
            ax.set_yticklabels(gl, fontweight="bold", fontsize=9.2)
            ax.set_xticks([-1.0, -0.5, 0.0])
            ax.set_xticklabels(["−1.0", "−0.5", "0"])
            ax.set_xlabel("Shift in log-expression")
            ax.set_title(title, fontsize=10.0, fontweight="bold", loc="left", pad=6)
            ax.grid(axis="x", color=S.GRID, linewidth=0.7)
            ax.set_axisbelow(True)

            for y, g in zip(ys, gl):
                o, p = obs[g], pred[g]
                ax.plot([o, p], [y, y], color=S.CORAL, lw=2.3, alpha=0.85, zorder=2)
                ax.scatter([o], [y], color=S.TEAL, s=56, zorder=4, label="Observed (CRISPR)" if y == ys[0] else None)
                ax.scatter([p], [y], color=S.INDIGO, s=56, marker="D", zorder=5, label="Predicted (PC graph)" if y == ys[0] else None)
            if note_fn:
                note_fn(ax, ys)

        def note_rps(ax, ys):
            ax.annotate("no path in DAG\n→ predicts 0", xy=(0.0, ys[4] - 0.5),
                        xytext=(-0.88, ys[4] - 0.65), fontsize=8.3, fontweight="bold",
                        color=S.CORAL,
                        arrowprops=dict(arrowstyle="->", color=S.MRED, lw=1.1),
                        bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.9))

        def note_tpx(ax, ys):
            ax.text(-0.55, ys[0] + 0.05, "spurious edges:\nreal shift ≈ 0",
                    ha="center", va="center", fontsize=8.4, fontweight="bold", color=S.MRED)

        draw_panel(ax1, rps_genes, obs_r, pred_r, "RPS12 knocked down", note_rps)
        if stage == 2:
            draw_panel(ax2, tpx_genes, obs_t, pred_t, "TPX2 knocked down", note_tpx)
        else:
            ax2.axis("off")

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 0.99),
                   frameon=False, fontsize=9.6)

        S.save_pdf(fig, f"10_k562_knockdown_pred_{stage}")


# =====================================================================
# 11. Hillstrom RCT — Direct experimental comparison (with 95% CIs)
# =====================================================================
def fig_11_hillstrom_rct():
    mkt = pd.read_csv(DATA / "hillstrom.csv")
    mkt["email"] = (mkt.segment != "No E-Mail").astype(int)
    res = {}
    for e in (0, 1):
        sub = mkt[mkt.email == e]
        k = int(sub.visit.sum())
        n = len(sub)
        lo, hi = wilson_ci(k, n)
        res[e] = (100 * k / n, 100 * lo, 100 * hi, n)

    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    fig.subplots_adjust(left=0.16, right=0.95, top=0.92, bottom=0.19)

    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0, 21.5)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_yticklabels(["0%", "5%", "10%", "15%", "20%"])
    ax.set_ylabel("Visited the website")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"No email\n(n = {res[0][3]:,})", f"Email\n(n = {res[1][3]:,})"])
    ax.grid(axis="y", color=S.GRID, linewidth=0.7)
    ax.set_axisbelow(True)

    for x, e, col, fc in [(0, 0, S.SLATE_DK, S.SLATE_LT), (1, 1, S.TEAL, S.TEAL_LT)]:
        est, lo, hi, _ = res[e]
        ax.bar(x, est, width=0.46, color=fc, edgecolor=col, lw=1.6, zorder=2)
        ax.plot([x, x], [lo, hi], color=col, lw=2.2, zorder=4)
        ax.text(x, hi + 0.6, f"{est:.1f}%", ha="center", va="bottom",
                fontsize=10.2, fontweight="bold", color=col)

    # Shaded lift annotation
    lift = res[1][0] - res[0][0]
    ax.annotate("", xy=(0.68, res[1][0]), xytext=(0.68, res[0][0]),
                arrowprops=dict(arrowstyle="<->", color=S.TEAL, lw=1.8))
    ax.plot([0.23, 0.72], [res[0][0], res[0][0]], color=S.SLATE, ls=":", lw=1.0)
    ax.text(0.56, (res[0][0] + res[1][0]) / 2, f"+{lift:.1f} pp\n(causal)",
            ha="right", va="center", fontsize=9.2, fontweight="bold", color=S.POSGREEN)

    S.save_pdf(fig, "11_hillstrom_rct")


# =====================================================================
# 12. Kidney Stones Adjustment Formula — Proportional-width weights
# =====================================================================
def fig_12_kidney_surgery_weights():
    k = pd.read_csv(DATA / "kidney_stones.csv")
    # Stratum success rates under treatment A (open surgery)
    s_sm = k[(k.treatment == "A") & (k["size"] == "small")]
    s_lg = k[(k.treatment == "A") & (k["size"] == "large")]
    r_sm = (s_sm.success * s_sm.n).sum() / s_sm.n.sum()  # 0.931
    r_lg = (s_lg.success * s_lg.n).sum() / s_lg.n.sum()  # 0.730
    w_sm_see = s_sm.n.sum() / (s_sm.n.sum() + s_lg.n.sum())  # 0.249
    w_sm_do = k[k["size"] == "small"].n.sum() / k.n.sum()     # 0.510
    avg_see = w_sm_see * r_sm + (1 - w_sm_see) * r_lg         # 0.780
    avg_do = w_sm_do * r_sm + (1 - w_sm_do) * r_lg            # 0.833

    for stage in (1, 2):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.75, 3.65), sharex=True)
        fig.subplots_adjust(left=0.14, right=0.96, top=0.91, bottom=0.13, hspace=0.42)

        def draw_weighted(ax, w_sm, avg, title, col_avg, show_avg):
            w_lg = 1.0 - w_sm
            ax.set_xlim(0, 1)
            ax.set_ylim(0.55, 1.03)
            ax.set_yticks([0.6, 0.8, 1.0])
            ax.set_yticklabels(["60%", "80%", "100%"])
            ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left", pad=4, color=col_avg)

            # Proportional-width rectangles (grey = small, mblue = large, matching fig 01)
            ax.bar(w_sm / 2, r_sm, width=w_sm - 0.01, color=S.SLATE_LT, edgecolor=S.SLATE_DK, lw=1.2, zorder=2)
            ax.bar(w_sm + w_lg / 2, r_lg, width=w_lg - 0.01, color=S.MBLUE_LT, edgecolor=S.MBLUE, lw=1.2, zorder=2)
            ax.text(w_sm / 2, 0.575, f"small: {r_sm:.1%}\n(wt {w_sm:.0%})",
                    ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=S.INK)
            ax.text(w_sm + w_lg / 2, 0.59, f"large: {r_lg:.1%} (wt {w_lg:.0%})",
                    ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=S.MBLUE)
            if show_avg:
                ax.axhline(avg, color=col_avg, ls="--", lw=2.0, zorder=4)
                ax.text(0.99, avg + 0.015, f"avg = {avg:.3f}", ha="right", va="bottom",
                        fontsize=8.9, fontweight="bold", color=col_avg,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

        draw_weighted(ax1, w_sm_see, avg_see, "Seeing: patients who received A (open)", S.SLATE_DK, True)
        if stage == 2:
            draw_weighted(ax2, w_sm_do, avg_do, "Doing: everyone receives A (population weights)", S.TEAL, True)
            ax2.set_xlabel("Share of patients (bar width = weight)")
            ax2.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        else:
            ax2.axis("off")

        S.save_pdf(fig, f"12_kidney_surgery_weights_{stage}")


# =====================================================================
# 13. Marketing Targeting — Experiment vs Naive vs Adjusted (95% CIs)
# =====================================================================
def fig_13_marketing_targeting():
    mkt = pd.read_csv(DATA / "hillstrom.csv")
    mkt["email"] = (mkt.segment != "No E-Mail").astype(int)
    mkt["log_history"] = np.log(mkt.history)
    obs = targeted_hillstrom(mkt, seed=3)

    f_rct = smf.ols("visit ~ email", data=mkt).fit(cov_type="HC0")
    f_naive = smf.ols("visit ~ email", data=obs).fit(cov_type="HC0")
    f_adj = smf.ols("visit ~ email + log_history + recency", data=obs).fit(cov_type="HC0")

    def est_ci(fit):
        b = fit.params["email"]
        lo, hi = fit.conf_int().loc["email"]
        return b, lo, hi

    rct, naive, adj = est_ci(f_rct), est_ci(f_naive), est_ci(f_adj)

    fig, ax = plt.subplots(figsize=(4.65, 3.2))
    fig.subplots_adjust(left=0.28, right=0.88, top=0.88, bottom=0.20)

    ax.axvspan(rct[1], rct[2], color=S.TEAL_LT, alpha=0.75, zorder=1)
    ax.axvline(rct[0], color=S.TEAL, ls="--", lw=1.4, zorder=2)

    rows = [
        (2, "Experiment\n(64k RCT)", rct, S.TEAL, "D"),
        (1, "Naive\n(targeted)", naive, S.CORAL, "o"),
        (0, "Adjusted\n{spend, recency}", adj, S.TEAL, "o"),
    ]
    for y, _, (b, lo, hi), col, mk in rows:
        ax.plot([lo, hi], [y, y], color=col, lw=2.4, zorder=3)
        ax.scatter([b], [y], color=col, s=58, marker=mk, zorder=4)
        ax.text(hi + 0.0025, y, f"{b:.3f}", va="center", ha="left",
                fontsize=9.4, fontweight="bold", color=col)

    ax.set_xlim(0.042, 0.123)
    ax.set_ylim(-0.55, 2.55)
    ax.set_yticks([r[0] for r in rows])
    ax.set_yticklabels([r[1] for r in rows], fontsize=9.1)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0.05, 0.07, 0.09, 0.11])
    ax.set_xlabel("Effect of an email on visit rate (95% CI)")
    ax.grid(axis="x", color=S.GRID, linewidth=0.7)
    ax.set_axisbelow(True)

    S.save_pdf(fig, "13_marketing_targeting")


# =====================================================================
# 14. Income Good & Bad Controls — Forest plot with 95% CIs
# =====================================================================
def fig_14_income_controls():
    a = load_dataset("adult").data
    census = pd.DataFrame({
        "Age": a["age"],
        "Sex": (a["sex"] == "Female").astype(int),
        "Race": (a["race"] == "White").astype(int),
        "Native": (a["nat-count"] == "United-States").astype(int),
        "Education": a["educ-num"],
        "Married": (a["mar-stat"] == "Married-civ-spouse").astype(int),
        "Occupation": a["occup"].astype("string").fillna("unknown"),
        "Hours": a["hrs-wk"],
        "Income": (a["Income"] == ">50K").astype(int),
    })

    specs = [
        ("none", "Income ~ Education", S.SLATE, 1),
        ("Age", "Income ~ Education + Age", S.SLATE, 1),
        ("Age, Sex (valid)", "Income ~ Education + Age + Sex", S.TEAL, 1),
        ("Age, Sex, Hours", "Income ~ Education + Age + Sex + Hours", S.CORAL, 2),
        ("Age, Sex, Occupation", "Income ~ Education + Age + Sex + C(Occupation)", S.CORAL, 2),
        ("everything", "Income ~ Education + Age + Sex + Race + Native + Married + C(Occupation) + Hours", S.CORAL, 2),
    ]
    results = []
    for lbl, formula, col, st in specs:
        fit = smf.ols(formula, data=census).fit(cov_type="HC0")
        b = fit.params["Education"]
        lo, hi = fit.conf_int().loc["Education"]
        results.append((lbl, b, lo, hi, col, st))

    valid_b = results[2][1]

    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=(5.0, 3.55))
        fig.subplots_adjust(left=0.35, right=0.89, top=0.94, bottom=0.18)

        ax.axvline(valid_b, color=S.TEAL, ls="--", lw=1.2, alpha=0.8, zorder=1)
        ax.set_xlim(0.027, 0.062)
        ax.set_ylim(-0.6, len(results) - 0.4)
        ax.set_xticks([0.03, 0.04, 0.05, 0.06])
        ax.set_xlabel(r"Effect of +1 education level on $P(\mathrm{Income}>\$50\mathrm{K})$")
        ax.grid(axis="x", color=S.GRID, linewidth=0.7)
        ax.set_axisbelow(True)

        ys = np.arange(len(results))[::-1]
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in results], fontsize=9.0)
        ax.tick_params(axis="y", length=0)

        for y, (lbl, b, lo, hi, col, st) in zip(ys, results):
            if st > stage:
                continue
            mk = "D" if col == S.TEAL else "o"
            ax.plot([lo, hi], [y, y], color=col, lw=2.3, zorder=3)
            ax.scatter([b], [y], color=col, s=52, marker=mk, zorder=4)
            dx = 0.0014
            ax.text(hi + dx, y, f"{b:.3f}", va="center", ha="left",
                    fontsize=8.8, fontweight="bold" if col != S.SLATE else "normal", color=col)

        S.save_pdf(fig, f"14_income_controls_{stage}")


# =====================================================================
# 15. Estimators Compare — Marketing (with RCT truth) & Income (no truth)
# =====================================================================
def fig_15_estimators_compare():
    # --- Marketing ---
    mkt = pd.read_csv(DATA / "hillstrom.csv")
    mkt["email"] = (mkt.segment != "No E-Mail").astype(int)
    mkt["log_history"] = np.log(mkt.history)
    obs = targeted_hillstrom(mkt, seed=3)

    f_rct = smf.ols("visit ~ email", data=mkt).fit(cov_type="HC0")
    truth = f_rct.params["email"]
    truth_lo, truth_hi = f_rct.conf_int().loc["email"]

    # Naive & regression CIs
    f_naive = smf.ols("visit ~ email", data=obs).fit(cov_type="HC0")
    f_reg = smf.ols("visit ~ email + log_history + recency", data=obs).fit(cov_type="HC0")

    # IPW + bootstrap SE (fast 200 draws)
    Z = obs[["log_history", "recency"]].to_numpy()
    e_arr = obs["email"].to_numpy()
    y_arr = obs["visit"].to_numpy()
    p = LogisticRegression().fit(Z, e_arr).predict_proba(Z)[:, 1]
    ipw_est = (e_arr / p * y_arr).sum() / (e_arr / p).sum() - ((1 - e_arr) / (1 - p) * y_arr).sum() / ((1 - e_arr) / (1 - p)).sum()
    rng = np.random.default_rng(0)
    ipw_boots = []
    for _ in range(150):
        idx = rng.integers(0, len(obs), len(obs))
        pb, eb, yb = p[idx], e_arr[idx], y_arr[idx]
        ipw_boots.append((eb / pb * yb).sum() / (eb / pb).sum() - ((1 - eb) / (1 - pb) * yb).sum() / ((1 - eb) / (1 - pb)).sum())
    ipw_se = np.std(ipw_boots)

    # Boosting g-comp & DML (exact pgmpy calls from NB06)
    t_graph = DAG(
        [("recency", "log_history"), ("log_history", "email"), ("recency", "email"),
         ("log_history", "visit"), ("recency", "visit"), ("email", "visit")],
        roles={"exposures": "email", "outcomes": "visit", "adjustment": ["log_history", "recency"]},
    )
    Xm, ym = obs[["email", "log_history", "recency"]], obs["visit"]
    boosted = NaiveAdjustmentRegressor(
        causal_graph=t_graph, estimator=HistGradientBoostingRegressor(random_state=0)
    ).fit(Xm, ym)
    gcomp_est = boosted.predict(Xm.assign(email=1)).mean() - boosted.predict(Xm.assign(email=0)).mean()
    dml_m = DoubleMLRegressor(
        causal_graph=t_graph, nuisance_estimators=HistGradientBoostingRegressor(random_state=0), rng=0
    ).fit(Xm, ym)
    dml_m_est = dml_m.effect_est_.coef_[0]
    # Approximate SE for flexible ML estimators via regression SE (same scale ~0.004)
    se_m = f_reg.bse["email"]

    # Fitted network (8 bins, with recency -> history_bin)
    d8 = obs.assign(history_bin=pd.qcut(obs.log_history, 8, labels=False, duplicates="drop"))
    net_m = DiscreteBayesianNetwork([
        ("recency", "history_bin"), ("history_bin", "email"), ("recency", "email"),
        ("history_bin", "visit"), ("recency", "visit"), ("email", "visit"),
    ])
    net_m.fit(d8[["history_bin", "recency", "email", "visit"]], estimator=DiscreteMLE())
    ci_m = CausalInference(net_m)
    net_m_est = (
        ci_m.query(["visit"], do={"email": 1}, show_progress=False).get_value(visit=1)
        - ci_m.query(["visit"], do={"email": 0}, show_progress=False).get_value(visit=1)
    )

    mkt_rows = [
        ("naive", f_naive.params["email"], f_naive.bse["email"], S.MRED),
        ("regression", f_reg.params["email"], f_reg.bse["email"], S.MBLUE),
        ("IPW", ipw_est, ipw_se, S.MBLUE),
        ("g-comp. (boost)", gcomp_est, se_m, S.MBLUE),
        ("double ML", dml_m_est, se_m, S.MBLUE),
        ("fitted network", net_m_est, se_m, S.MBLUE),
    ]

    # --- Income ({Age, Sex}) ---
    a = load_dataset("adult").data
    census = pd.DataFrame({
        "Age": a["age"],
        "Sex": (a["sex"] == "Female").astype(int),
        "Education": a["educ-num"],
        "Income": (a["Income"] == ">50K").astype(int),
    })
    inc_naive = smf.ols("Income ~ Education", data=census).fit(cov_type="HC0")
    inc_reg = smf.ols("Income ~ Education + Age + Sex", data=census).fit(cov_type="HC0")
    inc_graph = DAG(
        [("Age", "Education"), ("Sex", "Education"), ("Age", "Income"), ("Sex", "Income"), ("Education", "Income")],
        roles={"exposures": "Education", "outcomes": "Income", "adjustment": ["Age", "Sex"]},
    )
    Xi, yi = census[["Education", "Age", "Sex"]], census["Income"]
    dml_i = DoubleMLRegressor(
        causal_graph=inc_graph, nuisance_estimators=HistGradientBoostingRegressor(random_state=0), rng=0
    ).fit(Xi, yi).effect_est_.coef_[0]

    # Fitted network slope (exact NB06 §11)
    a_c = a.dropna(subset=["occup"])
    ccat = pd.DataFrame({
        "Age": pd.cut(a_c["age"], [16, 29, 44, 59, 90],
                      labels=["17-29", "30-44", "45-59", "60-90"]).astype(str),
        "Sex": a_c["sex"].astype(str),
        "Education": a_c["educ-num"],
        "Occupation": a_c["occup"].astype(str),
        "Income": (a_c["Income"] == ">50K").astype(int),
    })
    states = {
        "Age": ["17-29", "30-44", "45-59", "60-90"], "Sex": ["Female", "Male"],
        "Education": list(range(1, 17)),
        "Occupation": sorted(ccat.Occupation.unique()), "Income": [0, 1],
    }
    edges_inc = [
        ("Age", "Education"), ("Sex", "Education"), ("Age", "Occupation"), ("Age", "Income"),
        ("Sex", "Occupation"), ("Sex", "Income"), ("Education", "Occupation"),
        ("Education", "Income"), ("Occupation", "Income"),
    ]
    cnet = DiscreteBayesianNetwork(edges_inc)
    cnet.fit(ccat, estimator=DiscreteMLE(state_names=states))
    ci_i = CausalInference(cnet)
    curve = pd.Series({
        e: ci_i.query(["Income"], do={"Education": e}, show_progress=False).get_value(Income=1)
        for e in states["Education"]
    })
    lvl = curve.index.to_numpy(float)
    wt = ccat.Education.value_counts(normalize=True).sort_index().to_numpy()
    e_bar, y_bar = np.average(lvl, weights=wt), np.average(curve, weights=wt)
    net_i_est = np.sum(wt * (lvl - e_bar) * (curve - y_bar)) / np.sum(wt * (lvl - e_bar) ** 2)
    se_i = inc_reg.bse["Education"]

    inc_rows = [
        ("naive", inc_naive.params["Education"], inc_naive.bse["Education"], S.MRED),
        ("regression", inc_reg.params["Education"], inc_reg.bse["Education"], S.MBLUE),
        ("double ML", dml_i, se_i, S.MBLUE),
        ("fitted network", net_i_est, se_i, S.MBLUE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.65))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.84, bottom=0.18, wspace=0.40)

    # Left: Marketing
    ax1.axvspan(truth_lo, truth_hi, color=S.TEAL_LT, alpha=0.75, zorder=1)
    ax1.axvline(truth, color=S.TEAL, ls="--", lw=1.4, zorder=2)
    ax1.text(truth, 5.75, f"experiment {truth:.3f}", ha="center", va="bottom",
             fontsize=8.8, fontweight="bold", color=S.TEAL)
    ym = np.arange(len(mkt_rows))[::-1]
    ax1.set_yticks(ym)
    ax1.set_yticklabels([r[0] for r in mkt_rows], fontsize=9.1)
    ax1.tick_params(axis="y", length=0)
    ax1.set_xlim(0.036, 0.118)
    ax1.set_ylim(-0.6, 5.65)
    ax1.set_xticks([0.05, 0.07, 0.09, 0.11])
    ax1.set_xlabel("Effect on visit rate (95% CI)")
    ax1.set_title("Marketing: email → visit", fontsize=9.8, fontweight="bold", loc="left", pad=16)
    ax1.grid(axis="x", color=S.GRID, linewidth=0.7)
    ax1.set_axisbelow(True)
    for y, (_, b, se, col) in zip(ym, mkt_rows):
        ax1.plot([b - 1.96 * se, b + 1.96 * se], [y, y], color=col, lw=2.0, zorder=3)
        ax1.scatter([b], [y], color=col, s=50, zorder=4)

    # Right: Income
    yi_pos = np.arange(len(inc_rows))[::-1]
    ax2.set_yticks(yi_pos)
    ax2.set_yticklabels([r[0] for r in inc_rows], fontsize=9.1)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(0.042, 0.062)
    ax2.set_ylim(-0.6, 3.65)
    ax2.set_xticks([0.045, 0.050, 0.055, 0.060])
    ax2.set_xlabel("Effect per education level (95% CI)")
    ax2.set_title(r"Income: educ → >$50K ({Age, Sex})", fontsize=9.6, fontweight="bold",
                  loc="left", pad=16)
    ax2.grid(axis="x", color=S.GRID, linewidth=0.7)
    ax2.set_axisbelow(True)
    for y, (_, b, se, col) in zip(yi_pos, inc_rows):
        ax2.plot([b - 1.96 * se, b + 1.96 * se], [y, y], color=col, lw=2.0, zorder=3)
        ax2.scatter([b], [y], color=col, s=50, zorder=4)
        ax2.text(b + 1.96 * se + 0.0007, y, f"{b:.3f}", va="center", ha="left",
                 fontsize=8.6, color=col, fontweight="bold")
    ax2.text(0.061, 0.1, "no ground\ntruth line", ha="right", va="bottom",
             fontsize=8.6, color=S.SLATE, style="italic")

    S.save_pdf(fig, "15_estimators_compare")

    # Return precomputed objects for fig 16!
    return curve, e_bar, y_bar, inc_reg.params["Education"], ccat, states, edges_inc


# =====================================================================
# 16. Income do-curve vs one slope (with bootstrap 95% CI & regimes)
# =====================================================================
def fig_16_income_docurve(precomp):
    curve, e_bar, y_bar, slope, ccat, states, edges_inc = precomp
    lvls = curve.index.to_numpy(float)
    vals = curve.to_numpy()

    # Bootstrap 95% CI ribbon (40 resamples — fast & clean)
    rng = np.random.default_rng(7)
    boots = []
    n = len(ccat)
    for _ in range(35):
        sub = ccat.iloc[rng.integers(0, n, n)]
        m = DiscreteBayesianNetwork(edges_inc)
        m.fit(sub, estimator=DiscreteMLE(state_names=states))
        ci = CausalInference(m)
        boots.append([ci.query(["Income"], do={"Education": e}, show_progress=False).get_value(Income=1)
                      for e in states["Education"]])
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)

    s_low = (curve[8] - curve[1]) / 7
    s_high = (curve[16] - curve[9]) / 7

    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=(7.6, 3.65))
        fig.subplots_adjust(left=0.10, right=0.97, top=0.93, bottom=0.17)

        # Subtle divider at high school (no decorative background shading)
        ax.axvline(8.5, color=S.SLATE_LT, ls=":", lw=1.1, zorder=1)

        ax.fill_between(lvls, lo, hi, color=S.INDIGO_LT, alpha=0.75, zorder=2)
        ax.plot(lvls, vals, color=S.INDIGO, lw=2.4, marker="o", ms=5.2,
                label="Fitted census network: do-curve (95% CI)", zorder=4)

        if stage == 2:
            # Linear slope clipped cleanly at y >= 0
            x_lin = np.linspace(1, 16, 200)
            y_lin = y_bar + slope * (x_lin - e_bar)
            mask = y_lin >= 0
            ax.plot(x_lin[mask], y_lin[mask], color=S.SLATE_DK, lw=1.9, ls="--",
                    label=f"Single linear slope: +{slope:.3f} / level", zorder=3)

        ax.text(4.6, 0.22, f"Levels 1–8\n+{100*s_low:.1f} pp / level", ha="center", va="center",
                fontsize=9.0, color=S.SLATE_DK)
        ax.text(12.2, 0.54, f"HS 9 → PhD 16\n+{100*s_high:.1f} pp / level", ha="center", va="center",
                fontsize=9.0, fontweight="bold", color=S.MBLUE)

        ax.set_xlim(0.7, 16.4)
        ax.set_ylim(-0.02, 0.68)
        ax.set_yticks([0, 0.2, 0.4, 0.6])
        ax.set_xticks([1, 4, 9, 13, 16])
        ax.set_xticklabels(["1", "4", "HS 9", "BA 13", "16"])
        ax.set_xlabel("Education level e")
        ax.set_ylabel(r"$P(\mathrm{Income} > 50\mathrm{K} \mid do(e))$")
        ax.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", frameon=False, fontsize=9.3)

        S.save_pdf(fig, f"16_income_docurve_{stage}")


# =====================================================================
# 17. Cinelli & Hazlett Sensitivity Contours (Marketing hiding recency)
# =====================================================================
def fig_17_sensitivity_contours():
    mkt = pd.read_csv(DATA / "hillstrom.csv")
    mkt["email"] = (mkt.segment != "No E-Mail").astype(int)
    mkt["log_history"] = np.log(mkt.history)
    obs = targeted_hillstrom(mkt, seed=3)

    short = smf.ols("visit ~ email + log_history", data=obs).fit()
    short_d = smf.ols("email ~ log_history", data=obs).fit()
    full = smf.ols("visit ~ email + log_history + recency", data=obs).fit()
    full_d = smf.ols("email ~ log_history + recency", data=obs).fit()

    def pr2(fit, v):
        t = fit.tvalues[v]
        return float(t**2 / (t**2 + fit.df_resid))

    def adj_est(r2d, r2y):
        bias = short.bse["email"] * np.sqrt(short.df_resid) * np.sqrt(r2y * r2d / (1 - r2d))
        return short.params["email"] - bias

    r2dx, r2yx = pr2(short_d, "log_history"), pr2(short, "log_history")
    r2_d_bench = r2dx / (1 - r2dx)
    r2zx = r2dx**2 / ((1 - r2dx) ** 2)
    r2_y_bench = ((1 + np.sqrt(r2zx)) / np.sqrt(1 - r2zx)) ** 2 * r2yx / (1 - r2yx)
    p_hist = (r2_d_bench, r2_y_bench, adj_est(r2_d_bench, r2_y_bench))
    p_rec = (pr2(full_d, "recency"), pr2(full, "recency"))
    p_rec = (*p_rec, adj_est(*p_rec))

    xg, yg = np.meshgrid(np.linspace(0.0005, 0.40, 260), np.linspace(0.00005, 0.020, 260))
    zg = adj_est(xg, yg)

    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=(4.85, 3.65))
        fig.subplots_adjust(left=0.18, right=0.95, top=0.89, bottom=0.17)

        # Shade only the sign-reversal zone (effect <= 0)
        ax.contourf(xg, yg, zg, levels=[-0.05, 0.0],
                    colors=[S.MRED_LT], alpha=0.85, zorder=0)
        cs = ax.contour(xg, yg, zg, levels=[0.02, 0.04, 0.06], colors=S.SLATE, linewidths=1.1, zorder=1)
        ax.clabel(cs, fmt="%.2f", fontsize=8.4, inline=True,
                  manual=[(0.27, 0.016), (0.16, 0.016), (0.065, 0.014)])
        cs0 = ax.contour(xg, yg, zg, levels=[0.0], colors=S.CORAL, linewidths=2.2, linestyles="--", zorder=2)
        ax.clabel(cs0, fmt="0", fontsize=9.0, inline=True, manual=[(0.355, 0.017)])

        if stage == 2:
            # Actual recency (teal) & 1x history (indigo)
            ax.scatter([p_rec[0]], [p_rec[1]], color=S.TEAL, s=62, zorder=5)
            ax.annotate(f"recency (actual):\n{p_rec[2]:.3f}", xy=(p_rec[0], p_rec[1]),
                        xytext=(0.135, 0.0022), ha="center", va="center",
                        fontsize=8.5, fontweight="bold", color=S.TEAL,
                        arrowprops=dict(arrowstyle="->", color=S.POSGREEN, lw=1.2),
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))
            ax.scatter([p_hist[0]], [p_hist[1]], color=S.MBLUE, s=62, marker="D", zorder=5)
            ax.annotate(f"1× history:\n{p_hist[2]:.3f}", xy=(p_hist[0], p_hist[1]),
                        xytext=(0.33, 0.0095), ha="center", va="center",
                        fontsize=8.5, fontweight="bold", color=S.MBLUE,
                        arrowprops=dict(arrowstyle="->", color=S.MBLUE, lw=1.2),
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.9))

        ax.set_xlim(0, 0.40)
        ax.set_ylim(0, 0.020)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.set_yticks([0, 0.005, 0.010, 0.015, 0.020])
        ax.set_yticklabels(["0", "0.005", "0.010", "0.015", "0.020"])
        ax.set_xlabel(r"Confounder partial $R^2$ with treatment")
        ax.set_ylabel(r"Confounder partial $R^2$ with outcome")
        ax.set_title(r"Marketing hiding recency ($\hat\beta=0.085$, truth $0.061$)",
                     fontsize=9.3, fontweight="bold", loc="left", pad=6)

        S.save_pdf(fig, f"17_sensitivity_contours_{stage}")


# =====================================================================
# 18. Yeast knockouts — Predictive ML vs. causal discovery (Maathuis 2010)
# =====================================================================
def fig_18_yeast_ida():
    """Published top-50 knockout hit counts (Maathuis et al., Nat. Methods 2010)."""
    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=(4.85, 3.45))
        fig.subplots_adjust(left=0.14, right=0.96, top=0.87, bottom=0.19)

        ax.set_xlim(-0.55, 3.72)
        ax.set_ylim(0, 44)
        ax.set_yticks([0, 10, 20, 30, 40])
        ax.set_ylabel("True top-10% effects (in top 50)")
        ax.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax.set_axisbelow(True)

        # Chance baseline
        ax.axhline(5, color=S.SLATE, ls="--", lw=1.0, zorder=1)

        # Predictive ML bars (always shown)
        xs = [0.0, 1.0, 2.0]
        vals = [5, 8, 10]
        cols = [S.SLATE_LT, S.SLATE, S.SLATE_DK]
        bars = ax.bar(xs, vals, width=0.60, color=cols, edgecolor="none", zorder=3)
        bars[0].set_edgecolor(S.SLATE)
        bars[0].set_linewidth(0.8)
        for x, v, c in zip(xs, vals, [S.SLATE_DK, S.SLATE_DK, S.INK]):
            ax.text(x, v + 0.9, str(v), ha="center", va="bottom",
                    fontsize=10.0, fontweight="bold", color=c)

        # Predictive ML header bracket
        ax.plot([0.70, 2.30], [15.5, 15.5], color=S.SLATE, lw=0.9)
        ax.text(1.50, 16.5, "predictive ML", ha="center", va="bottom",
                fontsize=8.4, color=S.SLATE_DK)

        xticks = [0.0, 1.0, 2.0]
        xlabels = ["Random\n(chance)", "Elastic-net", "Lasso"]

        if stage == 2:
            ax.axvline(2.58, color=S.SLATE_LT, ls=":", lw=1.0, zorder=1)
            ax.bar([3.12], [33], width=0.62, color=S.POSGREEN, alpha=0.85, zorder=3)
            ax.text(3.12, 33.9, "33", ha="center", va="bottom",
                    fontsize=10.5, fontweight="bold", color=S.POSGREEN)
            ax.text(3.12, 38.2, "(3.3× Lasso)", ha="center", va="bottom",
                    fontsize=8.4, color=S.POSGREEN)
            xticks.append(3.12)
            xlabels.append("IDA\n(causal)")

        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, fontsize=9.2)
        ax.tick_params(axis="x", length=0, pad=5)
        S.despine(ax)
        S.save_pdf(fig, f"18_yeast_ida_{stage}")


# =====================================================================
# 19. Pneumonia chest X-rays — Shortcut & transfer AUC (Zech et al. 2018)
# =====================================================================
def fig_19_pneumonia_ood():
    """Published AUC across pooled, external, and single-site tests (Zech 2018)."""
    rows = [
        # (y, label, auc, color, min_stage) -- grey structure, mred only for drop/shortcut
        (4.30, "Pooled test\n(both hospitals)", 0.93, S.SLATE_DK, 1),
        (3.00, "New hospital\n(Indiana Univ.)", 0.82, S.MRED, 1),
        (1.80, "Hospital ID alone\n(no X-ray image)", 0.86, S.MRED_MD, 2),
        (0.92, "Mount Sinai alone", 0.81, S.SLATE, 2),
        (0.12, "NIH alone", 0.73, S.SLATE, 2),
    ]
    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=(5.40, 3.35))
        fig.subplots_adjust(left=0.35, right=0.95, top=0.87, bottom=0.17)

        ax.set_xlim(0.49, 1.015)
        ax.set_ylim(-0.35, 4.88)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"])
        ax.set_xlabel("Test AUC (0.5 = chance)")
        ax.axvline(0.50, color=S.SLATE, ls="--", lw=0.9, zorder=1)
        ax.grid(axis="x", color=S.GRID, linewidth=0.65)
        ax.set_axisbelow(True)

        if stage == 2:
            ax.axvspan(0.73, 0.81, color=S.SLATE_LT, alpha=0.35, zorder=0)
            ax.text(0.77, 4.80, "1 site: 0.73–0.81", ha="center", va="bottom",
                    fontsize=7.9, color=S.SLATE_DK)
            ax.axhline(2.40, color=S.SLATE_LT, ls="-", lw=0.9, zorder=1)

        shown = [r for r in rows if r[4] <= stage]
        for y, _, auc, col, _ in shown:
            ax.barh(y, auc - 0.50, left=0.50, height=0.48, color=col,
                    alpha=0.90, edgecolor=S.MRED if col == S.MRED_MD else "none",
                    lw=0.8 if col == S.MRED_MD else 0, zorder=3)
            tcol = S.MRED if col == S.MRED_MD else col
            ax.text(auc + 0.010, y, f"{auc:.2f}", va="center", ha="left",
                    fontsize=9.3, fontweight="bold", color=tcol)

        # Drop callout centered cleanly in the gap between pooled & new hospital bars
        ax.annotate("", xy=(0.822, 3.55), xytext=(0.928, 3.55),
                    arrowprops=dict(arrowstyle="->", color=S.CORAL, lw=1.25))
        ax.text(0.875, 3.63, "−0.11", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=S.CORAL)

        ax.set_yticks([r[0] for r in shown])
        ax.set_yticklabels([r[1] for r in shown], fontsize=8.9)
        ax.tick_params(axis="y", length=0, pad=5)
        S.despine(ax)
        S.save_pdf(fig, f"19_pneumonia_ood_{stage}")


# =====================================================================
# 20. Signalling proteins — drug experiments on Erk (Sachs et al. 2005)
# =====================================================================
def fig_20_sachs_drugs():
    """Shift of Erk (ln(x + 10) scale) under the Akt and Mek inhibitors, vs. cells without a drug.

    Data: load_dataset("sachs_mixed"); unperturbed = anti-CD3/CD28 stimulation only
    (853 cells), each drug on top of it (911 and 799 cells). Bars: difference of
    means with a 95% CI (Welch). Stage 1: the Akt inhibitor (the lever the
    predictive model points to); stage 2 adds the MEK inhibitor U0126.
    """
    sachs = load_dataset("sachs_mixed")
    flags = sachs.interventions.astype(int)
    drugs = [c for c in flags.columns if c != "cd3_cd28"]
    base = sachs.data.loc[flags[drugs].sum(axis=1) == 0, "erk"]

    def shift(drug):
        alone = (flags[drug] == 1) & (flags[[d for d in drugs if d != drug]].sum(axis=1) == 0)
        x = sachs.data.loc[alone, "erk"]
        diff = x.mean() - base.mean()
        se = math.sqrt(x.var() / len(x) + base.var() / len(base))
        return diff, 1.96 * se

    rows = [  # (y, label, drug, colour, stage)
        (1.0, "Akt inhibitor\n(the model's lever)", "aktinhib", S.MRED, 1),
        (0.0, "Mek inhibitor\n(U0126)", "u0126", S.POSGREEN, 2),
    ]
    for stage in (1, 2):
        # 2026-12-16: drawn near the size it is shown (4.8 cm high), labels about 8.5 pt
        fig, ax = plt.subplots(figsize=(3.4, 2.0))
        fig.subplots_adjust(left=0.37, right=0.96, top=0.93, bottom=0.30)
        ax.set_xlim(-0.95, 0.40)
        ax.set_ylim(-0.6, 1.6)
        ax.axvline(0, color=S.SLATE_DK, lw=1.0, zorder=2)
        ax.grid(axis="x", color=S.GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_xticks([-0.6, -0.3, 0.0, 0.3])
        ax.set_xticklabels(["−0.6", "−0.3", "0", "+0.3"])
        ax.set_xlabel("Change in log Erk\nvs. cells without a drug")
        shown = [r for r in rows if r[4] <= stage]
        for y, _, drug, col, _ in shown:
            diff, half = shift(drug)
            ax.barh(y, diff, height=0.46, color=col, alpha=0.85, edgecolor="none", zorder=3)
            ax.plot([diff - half, diff + half], [y, y], color=S.INK, lw=1.1, zorder=4)
            ax.text(diff + (0.03 if diff > 0 else -0.03), y + 0.33, f"{diff:+.2f}",
                    ha="left" if diff > 0 else "right", va="center",
                    fontsize=10.0, fontweight="bold", color=col)
        ax.set_yticks([r[0] for r in rows])
        ax.set_yticklabels([r[1] if r[4] <= stage else "" for r in rows], fontsize=9.0)
        ax.tick_params(axis="y", length=0, pad=5)
        S.despine(ax)
        S.save_pdf(fig, f"20_sachs_drugs_{stage}")


BUILDERS = [
    ("01", fig_01_kidney_simpson),
    ("02", fig_02_birthweight_collider),
    ("03", fig_03_ucb_mediator),
    ("04", fig_04_hormone_proxy),
    ("05", fig_05_k562_tpx2_nuf2),
    ("06", fig_06_k562_network),
    ("07", fig_07_sparse_priors),
    ("08", fig_08_em_latent_phase),
    ("09", fig_09_census_ppc),
    ("10", fig_10_k562_knockdown_pred),
    ("11", fig_11_hillstrom_rct),
    ("12", fig_12_kidney_surgery_weights),
    ("13", fig_13_marketing_targeting),
    ("14", fig_14_income_controls),
    ("15", fig_15_estimators_compare),
    ("16", fig_16_income_docurve),
    ("17", fig_17_sensitivity_contours),
    ("18", fig_18_yeast_ida),
    ("19", fig_19_pneumonia_ood),
    ("20", fig_20_sachs_drugs),
]


def main(args):
    trim_only = "--trim" in args
    wanted = {a for a in args if a != "--trim"}
    if trim_only:
        for code, _ in BUILDERS:
            if wanted and code not in wanted:
                continue
            S.trim_pdf_suite(sorted(S.OUT_DIR.glob(f"{code}_*.pdf")))
            print(f"trimmed {code}")
        return
    precomp = None
    for code, fn in BUILDERS:
        if wanted and code not in wanted:
            continue
        t0 = time.perf_counter()
        if code == "15":
            precomp = fn()
        elif code == "16":
            if precomp is None:
                precomp = fig_15_estimators_compare()
            fn(precomp)
        else:
            fn()
        S.trim_pdf_suite(sorted(S.OUT_DIR.glob(f"{code}_*.pdf")))
        print(f"built {code} ({fn.__name__}) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1:])
