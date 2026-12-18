"""Build all Python-generated vector PDF figures for the workshop slides.

Writes vector PDFs to figs/out/*.pdf directly from data/*.csv and pgmpy.datasets
using the shared palette and typography in figs/_style.py. Multi-stage figures
(*_1.pdf, *_2.pdf) share identical figure sizes and subplots_adjust margins so
Beamer \\only<1> / \\only<2-> transitions never shift axes.

The figures on the slides are drawn at the size they are shown (S.slide_box: the
\\includegraphics box of the slide, about 1:1), so every label is at least 8 pt on
the slide. When an \\includegraphics size changes in sections/*.tex, change the
slide_box(...) of that figure to match. Figures 04, 07, 08, 12, 14, 16, 18, 19 and 20
are no longer on the slides (sections/cut_for_length.tex) and keep their old sizes.

Every number printed in a figure is computed here from the data; the builders print
the numbers the slide text quotes.

Run from the repository root (in the workshop Python environment):
    python figs/build_figs.py             # build all figures
    python figs/build_figs.py 01 04 17    # build selected figures by prefix
"""
import math
import shutil
import sys
import time
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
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

    # stratum gaps in whole points, the difference of the whole-percent rates shown
    # (93 - 87 = 6, 73 - 69 = 4); the overall rates keep one decimal (82.6 - 78.0 = 4.6)
    gap_sm = round(100 * sm_A[0]) - round(100 * sm_B[0])
    gap_lg = round(100 * lg_A[0]) - round(100 * lg_B[0])

    # 2026-12-17: drawn 1:1 for its box on the slide (\linewidth of a 0.48\textwidth
    # column x 5.0 cm), labels 8.5 pt. Stage 1 overall, stage 2 adds the stone-size
    # strata, stage 3 adds the case mix.
    for stage in (1, 2, 3):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=S.slide_box(216.7, 5.0), gridspec_kw={"height_ratios": [3.1, 1.0]}
        )
        fig.subplots_adjust(left=0.16, right=0.62, top=0.91, bottom=0.03, hspace=0.50)

        # Top panel: success rate. The floor (55%) keeps the lowest Wilson limit
        # (puncture, large stones: 57.9%) inside the axes.
        ax1.set_xlim(-0.32, 1.32)
        ax1.set_ylim(0.55, 0.98)
        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(["A: open", "B: puncture"])
        ax1.tick_params(axis="x", length=0)
        ax1.set_yticks([])  # every point carries its value
        S.despine(ax1, left=True)  # the spine would run through the left labels
        ax1.set_title("Success rate" + (" (bars: 95% CI)" if stage >= 2 else ""),
                      fontsize=8.5, fontweight="bold", loc="left", pad=3, color=S.INK,
                      x=-0.30)

        # Overall (naive)
        alpha_ov = 1.0 if stage == 1 else 0.55
        lw_ov = 2.0 if stage == 1 else 1.3
        ls_ov = "-" if stage == 1 else "--"
        ax1.plot([0, 1], [ov_A[0], ov_B[0]], color=S.SLATE_DK, lw=lw_ov, ls=ls_ov,
                 marker="o", ms=4.5, alpha=alpha_ov, zorder=4)
        # one decimal, so the two rates subtract to the 4.6-point gap
        ax1.text(-0.10, ov_A[0], f"{ov_A[0]:.1%}", ha="right", va="center",
                 fontsize=8.5, fontweight="bold", color=S.SLATE_DK, alpha=alpha_ov)
        ax1.text(1.10, ov_B[0], f"{ov_B[0]:.1%}", ha="left", va="center",
                 fontsize=8.5, fontweight="bold", color=S.SLATE_DK, alpha=alpha_ov)
        if stage == 1:
            ax1.text(1.70, ov_B[0], "all", ha="left", va="center",
                     fontsize=8.5, color=S.SLATE, clip_on=False)
            ax1.annotate(f"B +{100 * (ov_B[0] - ov_A[0]):.1f} pts", xy=(0.5, 0.807),
                         xytext=(0.5, 0.915), ha="center", fontsize=8.5,
                         fontweight="bold", color=S.CORAL,
                         arrowprops=dict(arrowstyle="->", color=S.CORAL, lw=1.0))
        else:  # keep the faded overall line labelled once the strata appear
            ax1.text(0.5, (ov_A[0] + ov_B[0]) / 2 + 0.018, "all", ha="center", va="bottom",
                     fontsize=8.5, color=S.SLATE, alpha=alpha_ov)

        if stage >= 2:
            # Small & Large strata: A wins in both. Stone size is a plain category, so
            # both strata are dark grey and solid (the faded dashed line is the overall
            # rate): small with circles, large with squares
            for rA, rB, lbl, col, mk, dy_lbl in [
                (sm_A, sm_B, f"small:\nA +{gap_sm} pts", S.SLATE_DK, "o", 0.006),
                (lg_A, lg_B, f"large:\nA +{gap_lg} pts", S.SLATE_DK, "s", -0.012),
            ]:
                ax1.plot([0, 1], [rA[0], rB[0]], color=col, lw=1.8, marker=mk,
                         ms=4.5 if mk == "o" else 4.0, zorder=5)
                for x, r in [(0, rA), (1, rB)]:
                    ax1.plot([x, x], [r[1], r[2]], color=col, lw=1.0, alpha=0.6, zorder=4)
                ax1.text(-0.10, rA[0], f"{rA[0]:.0%}", ha="right", va="center",
                         fontsize=8.5, fontweight="bold", color=col)
                ax1.text(1.10, rB[0] + dy_lbl, f"{rB[0]:.0%}", ha="left", va="center",
                         fontsize=8.5, fontweight="bold", color=col)
                ax1.text(1.62, rB[0] + dy_lbl, lbl, ha="left", va="center",
                         fontsize=8.5, fontweight="bold", color=col, clip_on=False,
                         linespacing=1.1)

        # Bottom panel: case mix (share of large stones), stage 3 only
        ax2.set_xlim(0, 1)
        ax2.set_ylim(-0.55, 1.55)
        S.despine(ax2, left=True, bottom=True)
        ax2.set_xticks([])
        if stage < 3:
            ax2.set_yticks([])
        else:
            ax2.set_yticks([1, 0])
            ax2.set_yticklabels(["A", "B"])
            ax2.tick_params(axis="y", length=0)
            ax2.set_title("Share of large stones", fontsize=8.5,
                          fontweight="bold", loc="left", pad=2, color=S.INK, x=-0.30)
            for y, pl in [(1, p_lg_A), (0, p_lg_B)]:
                ax2.barh(y, pl, height=0.66, color=S.SLATE_DK, lw=0)  # large: dark grey
                ax2.barh(y, 1 - pl, left=pl, height=0.66, color=S.SLATE_LT, lw=0)
                # one closed outline around the whole bar (drawn unclipped, so the
                # right border at 100% is not cut in half by the axes edge)
                ax2.add_patch(mpatches.Rectangle((0, y - 0.33), 1, 0.66, fill=False,
                                                 ec=S.SLATE_DK, lw=0.6, clip_on=False,
                                                 zorder=3))
                ax2.text(pl / 2, y, f"{pl:.0%}", ha="center", va="center",
                         fontsize=8.5, fontweight="bold", color="white")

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
    n_low = int(bd.loc[bd.low_weight == 1, "n"].sum())

    for stage in (1, 2):
        # 2026-12-17: drawn 1:1 for its box (\linewidth of the right column x 5.2 cm),
        # labels 8-8.5 pt; the axis title sits above the axes, not along it
        fig, ax = plt.subplots(figsize=S.slide_box(229.7, 5.2))
        fig.subplots_adjust(left=0.12, right=0.98, top=0.80, bottom=0.20)

        ax.set_xlim(0.45, 2.55)
        ax.set_ylim(0, 62)
        ax.set_yticks([0, 20, 40, 60])
        ax.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        # stage 1 has one group: no bare tick for the empty second slot
        ax.set_xticks([1, 2] if stage == 2 else [1])
        ax.set_xticklabels(["All births\n(2.87M)", f"Low weight <2.5 kg\n({n_low / 1000:.0f}k)"]
                           [:stage])
        ax.text(-0.10, 1.20, "Birth defects per 1,000 births", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=8.5, fontweight="bold", color=S.INK)

        def draw_pair(xc, ns, sm, rr_color, rr_text):
            dx = 0.19
            # non-smokers (light grey) vs smokers (mid grey)
            ax.bar(xc - dx, ns[0], width=0.30, color=S.SLATE_LT, zorder=2)
            ax.bar(xc + dx, sm[0], width=0.30, color=S.SLATE, zorder=2)
            ax.plot([xc - dx, xc + dx], [ns[0], sm[0]], color=rr_color, lw=1.6, zorder=3,
                    marker="o", ms=3.5, mfc=S.INK, mec=S.INK)
            ax.text(xc - dx, ns[0] + 2.0, f"{ns[0]:.1f}", ha="center", va="bottom",
                    fontsize=8.0, color=S.SLATE_DK)
            ax.text(xc + dx, sm[0] + 2.0, f"{sm[0]:.1f}", ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color=S.INK)
            # Ratio label (plain text, no decorative box)
            ymax = max(ns[0], sm[0]) + 8.0
            ax.text(xc, ymax, rr_text, ha="center", va="bottom", fontsize=8.5,
                    fontweight="bold", color=rr_color)

        draw_pair(1.0, all_ns, all_sm, S.TEAL, f"ratio {all_sm[0] / all_ns[0]:.2f}\u00d7")
        if stage == 2:
            draw_pair(2.0, low_ns, low_sm, S.CORAL, f"ratio {low_sm[0] / low_ns[0]:.2f}\u00d7")

        # one-line legend under the axis title
        p1 = mpatches.Patch(color=S.SLATE_LT, label="Non-smokers")
        p2 = mpatches.Patch(color=S.SLATE, label="Smokers")
        ax.legend(handles=[p1, p2], loc="lower left", ncol=2, bbox_to_anchor=(-0.11, 1.0),
                  handlelength=1.0, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)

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

    ys = [7.2, 5.6, 4.6, 3.6, 2.6, 1.6, 0.6]
    ylabels = ["All", "A", "B", "C", "D", "E", "F"]
    dodge = 0.19  # men just above the row, women just below (as in the Applied bars),
    #               so equal rates (departments D and F) never hide a dot
    x_gap = 1.64  # right edge of the signed-gap column (women minus men, in points)
    # Gender is a plain category, so both are grey (mblue means estimates and tools):
    # women dark grey, filled dots and dark bars; men open dots and light bars
    MEN, MEN_BAR, WOMEN = S.SLATE, S.SLATE_LT, S.SLATE_DK

    for stage in (1, 2):
        # 2026-12-17: drawn 1:1 for its box (\linewidth of a 0.45\textwidth column x
        # 5.0 cm), labels 8-8.5 pt; gap lines neutral (red/green mean wrong/right)
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=S.slide_box(195.1, 5.0), gridspec_kw={"width_ratios": [3.1, 1.0]}
        )
        fig.subplots_adjust(left=0.085, right=0.95, top=0.87, bottom=0.20, wspace=0.08)

        # the All row's rates sit beside their dots, so the axis starts well left of 0%
        ax1.set_xlim(-0.37, x_gap + 0.02)
        ax1.set_ylim(-0.1, 8.0)
        ax1.set_xticks([0, 0.4, 0.8])
        ax1.set_xticklabels(["0%", "40%", "80%"])
        ax1.set_xlabel("Admission rate", x=0.36)
        ax1.set_yticks(ys if stage == 2 else [ys[0]])
        ax1.set_yticklabels(ylabels if stage == 2 else [ylabels[0]])
        ax1.tick_params(axis="y", length=0)
        S.despine(ax1, left=True)
        for xg in (0, 0.4, 0.8):
            ax1.axvline(xg, color=S.GRID, lw=0.7, zorder=0)

        def dumbbell(y, rm, rf, s):
            ax1.plot([rm, rf], [y + dodge, y - dodge], color=S.SLATE_LT, lw=1.6, zorder=3)
            ax1.scatter([rm], [y + dodge], s=s, zorder=5, facecolors="white",
                        edgecolors=MEN, lw=1.1)
            ax1.scatter([rf], [y - dodge], color=WOMEN, s=s, zorder=5, lw=0)
            ax1.text(x_gap, y, f"{100 * (rf - rm):+.1f}".replace("-", "\u2212"),
                     ha="right", va="center", fontsize=8.5, color=S.INK,
                     fontweight="bold" if y == ys[0] else "normal")

        # Overall row, with both rates: two decimals (44.52%, 30.35%), as on the
        # previous slide, so they subtract to the -14.2-point gap
        dumbbell(ys[0], ov_m, ov_f, 34)
        ax1.text(ov_m + 0.08, ys[0] + dodge, f"{ov_m:.2%}", va="center", ha="left",
                 fontsize=8.0, fontweight="bold", color=MEN)
        ax1.text(ov_f - 0.08, ys[0] - dodge, f"{ov_f:.2%}", va="center", ha="right",
                 fontsize=8.0, fontweight="bold", color=WOMEN)
        # column header: the signed gap, women minus men, in points
        ax1.text(x_gap, 7.95, "W\u2212M", ha="right", va="bottom", fontsize=8.0,
                 color=S.SLATE_DK, clip_on=False)

        if stage == 2:
            ax1.axhline(6.4, color=S.SLATE_LT, lw=0.8, ls="--")
            for y, (d, rm, rf, _, _) in zip(ys[1:], rows):
                dumbbell(y, rm, rf, 24)

        # legend markers match the dots
        ax1.scatter([], [], s=24, facecolors="white", edgecolors=MEN, lw=1.1, label="Men")
        ax1.scatter([], [], color=WOMEN, s=24, lw=0, label="Women")
        ax1.legend(loc="lower left", ncol=2, bbox_to_anchor=(-0.13, 0.99),
                   handletextpad=0.1, columnspacing=0.7, borderaxespad=0.1,
                   fontsize=8.5)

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
            # no separator here: this panel has no All row, and its empty slot holds the label
            for y, (d, _, _, sm, sf) in zip(ys[1:], rows):
                ax2.barh(y + dodge, sm, height=0.34, color=MEN_BAR)
                ax2.barh(y - dodge, sf, height=0.34, color=WOMEN)
            share_cf = sum(sf for d, _, _, _, sf in rows if d in "CDEF")  # 0.93
            ax2.text(0.21, 6.03, f"{share_cf:.0%} of\nwomen:\nC\u2013F", ha="center",
                     va="bottom", fontsize=8.0, fontweight="bold", color=WOMEN,
                     linespacing=1.05)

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
    r_ctrl = np.corrcoef(ctrl_log["TPX2"], ctrl_log["NUF2"])[0, 1]  # 0.27

    from matplotlib.colors import LinearSegmentedColormap
    purp_cmap = LinearSegmentedColormap.from_list("latent_purp", ["#D8D8D8", S.MPURP])

    for stage in (1, 2):
        # 2026-12-17: drawn 1:1 for its box (\linewidth of a 0.63\textwidth column x
        # 5.35 cm), labels 8-8.5 pt
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=S.slide_box(273.1, 5.35), gridspec_kw={"width_ratios": [0.9, 1.2]}
        )
        fig.subplots_adjust(left=0.125, right=0.99, top=0.90, bottom=0.235, wspace=0.30)

        # Left: single-cell scatter shaded by latent G2/M phase score (mpurp ramp)
        ax1.scatter(x_sc, y_sc, c=c_sc, cmap=purp_cmap, s=4, alpha=0.45,
                    edgecolors="none", rasterized=True)
        ax1.plot(bx, by, color=S.CORAL, lw=1.8, marker="o", ms=3.5, zorder=5)
        ax1.set_xlabel("log TPX2")
        ax1.set_ylabel("log NUF2")
        ax1.set_title(f"Unperturbed (r = {r_ctrl:.2f})", fontsize=8.5, fontweight="bold",
                      pad=4)
        ax1.set_xlim(-0.1, np.percentile(x_sc, 99.2))
        ax1.set_ylim(-0.1, np.percentile(y_sc, 99.2))
        ax1.text(0.98, 0.03, "shade: cell-\ncycle phase", transform=ax1.transAxes,
                 ha="right", va="bottom", fontsize=8.0, color=S.SLATE_DK, linespacing=1.05,
                 bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))

        # Right: Seeing vs Doing effect with 95% CIs
        ax2.axhline(0, color=S.SLATE_DK, ls="--", lw=0.9, zorder=1)
        ax2.set_ylim(-62, 28)
        ax2.set_yticks([-40, -20, 0])
        ax2.set_yticklabels(["\u221240%", "\u221220%", "0%"])
        # each point is the change in the other gene: NUF2 for the first two, TPX2 for
        # the reverse knockdown. The title is wider than the panel: shifted left a little
        # so its end stays inside the figure.
        ax2.set_title("Change in the other gene", fontsize=8.5, fontweight="bold", pad=4,
                      x=0.46)
        ax2.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax2.set_axisbelow(True)
        ax2.tick_params(axis="x", length=0)

        pts = [(0, "No TPX2\ndetected\n(seeing)", see_no_tpx2, S.CORAL)]
        if stage == 2:
            pts.append((1, "TPX2\nsilenced\n(doing)", do_tpx2, S.TEAL))
            pts.append((2, "NUF2\nsilenced\n(reverse)", do_nuf2, S.TEAL))

        ax2.set_xlim(-0.5, 2.5)
        ax2.set_xticks([p[0] for p in pts])
        ax2.set_xticklabels([p[1] for p in pts], fontsize=8.0, linespacing=1.05)
        for x, _, (est, lo, hi), col in pts:
            ax2.vlines(x, 0, est, color=col, lw=2.0, alpha=0.45, zorder=2)
            ax2.plot([x, x], [lo, hi], color=col, lw=1.7, zorder=3)
            ax2.scatter([x], [est], color=col, s=26, zorder=4, lw=0)
            va = "top" if est < 0 else "bottom"
            dy = -2.5 if est < 0 else 2.5
            ax2.text(x, (lo if est < 0 else hi) + dy, f"{est:+.0f}%".replace("-", "\u2212"),
                     ha="center", va=va, fontsize=8.5, fontweight="bold", color=col)

        S.save_pdf(fig, f"05_k562_tpx2_nuf2_{stage}")


# =====================================================================
# 06. K562 PC Gene Network (curved grey edges; undirected edges red in stage 2)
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
    print(f"  PC: {len(directed) + len(undirected)} edges, {len(undirected)} undirected")

    def ring(names, cx, rx, ry):
        """Genes of one module on an ellipse, the first at the top, clockwise."""
        return {
            g: (cx + rx * math.sin(2 * math.pi * i / len(names)),
                ry * math.cos(2 * math.pi * i / len(names)))
            for i, g in enumerate(names)
        }

    centres = {"cc": (0.0, 0.0), "rb": (5.75, 0.0)}
    pos = {**ring(cell_cycle, *centres["cc"][:1], 1.85, 1.42),
           **ring(ribosome, centres["rb"][0], 1.95, 1.42)}
    module = {g: ("cc" if g in cell_cycle else "rb") for g in genes}

    def arc_points(a, b, rad, n=60):
        """Points on matplotlib's arc3 curve from a to b (equal aspect, so data = display)."""
        (x1, y1), (x2, y2) = a, b
        cx, cy = (x1 + x2) / 2 + rad * (y2 - y1), (y1 + y2) / 2 - rad * (x2 - x1)
        t = np.linspace(0, 1, n)[:, None]
        return (1 - t) ** 2 * np.array(a) + 2 * (1 - t) * t * np.array([cx, cy]) + t ** 2 * np.array(b)

    for stage in (1, 2):
        # 2026-12-17: drawn 1:1 for its box (0.96\textwidth x 5.25 cm), gene names 8.5 pt.
        # Every edge ends at the border of its gene boxes (patchA/patchB clipping), so an
        # arrowhead always touches its target and never floats between two genes; an edge
        # whose straight chord would pass behind a third gene is bent around it.
        fig, ax = plt.subplots(figsize=S.slide_box(0.96 * S.TEXTWIDTH_PT, 5.25))
        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
        fw, fh = fig.get_size_inches()
        ylim = (-2.22, 1.72)
        span_x = (ylim[1] - ylim[0]) * fw / fh
        ax.set_xlim(2.875 - span_x / 2, 2.875 + span_x / 2)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.axis("off")

        # Gene names, then one box per name in data coordinates (for the clipping)
        texts = {g: ax.text(x, y, g, ha="center", va="center", fontsize=8.5,
                            color=S.INK, zorder=5)
                 for g, (x, y) in pos.items()}
        fig.canvas.draw()
        inv = ax.transData.inverted()
        pad = inv.transform((3.0 * fig.dpi / 72, 0))[0] - inv.transform((0, 0))[0]
        boxes, extents = {}, {}
        for g, t in texts.items():
            bb = t.get_window_extent()
            (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
            box = mpatches.FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad={pad:.4f},rounding_size={pad:.4f}",
                fc="#F5F5F5", ec="#808080", lw=0.8, zorder=4)
            ax.add_patch(box)
            boxes[g] = box
            extents[g] = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)

        def hits_other_gene(u, v, rad, margin=0.06):
            pts = arc_points(pos[u], pos[v], rad)
            for g, (x0, y0, x1, y1) in extents.items():
                if g in (u, v):
                    continue
                inside = ((pts[:, 0] > x0 - margin) & (pts[:, 0] < x1 + margin)
                          & (pts[:, 1] > y0 - margin) & (pts[:, 1] < y1 + margin))
                if inside.any():
                    return True
            return False

        def bend(u, v):
            """Smallest bend, outward from the module centre first, that clears other genes."""
            (x1, y1), (x2, y2) = pos[u], pos[v]
            cx, cy = centres[module[u]]
            outward = np.sign((y2 - y1) * ((x1 + x2) / 2 - cx) - (x2 - x1) * ((y1 + y2) / 2 - cy)) or 1.0
            for r in (0.08, -0.08, 0.2, -0.2, 0.32, -0.32, 0.45, -0.45):
                if not hits_other_gene(u, v, outward * r):
                    return outward * r
            return outward * 0.08

        def edge(u, v, **kw):
            ax.add_patch(mpatches.FancyArrowPatch(
                pos[u], pos[v], patchA=boxes[u], patchB=boxes[v], shrinkA=0.5, shrinkB=0.8,
                connectionstyle=f"arc3,rad={bend(u, v):.3f}", **kw))

        # Directed edges (grey structure)
        for u, v in directed:
            edge(u, v, arrowstyle="-|>,head_length=4.2,head_width=2.2",
                 color=S.SLATE, alpha=0.75 if stage == 1 else 0.6, lw=0.8, zorder=1)
        # Undirected edges (red from stage 2: the edges whose direction PC cannot tell)
        for u, v in undirected:
            if stage == 2:
                edge(u, v, arrowstyle="-", color=S.MRED, alpha=0.95, lw=2.0, zorder=2)
            else:
                edge(u, v, arrowstyle="-", color=S.SLATE, alpha=0.75, lw=0.8, zorder=1)

        # Module captions & the centre annotation (plain text, no decorative boxes)
        for key, name in (("cc", f"Cell cycle ({len(cell_cycle)} genes)"),
                          ("rb", f"Ribosome ({len(ribosome)} genes)")):
            ax.text(centres[key][0], -1.86, name, ha="center", va="top",
                    fontsize=8.5, fontweight="bold", color=S.INK)
        n_between = sum(module[u] != module[v] for u, v in directed + undirected)
        ax.text(2.875, 0.0, f"{n_between} edges\nbetween\nmodules", ha="center", va="center",
                fontsize=8.5, color=S.SLATE_DK, linespacing=1.1)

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

    # a million simulated people, as the slide note and notebook 05 say
    n_sim = 1_000_000
    obs = census.groupby("Education").Income.mean()
    sim1 = m1.simulate(n_sim, rng=0, show_progress=False).groupby("Education", observed=False).Income.apply(lambda s: (s == 1).mean())
    sim2 = m2.simulate(n_sim, rng=0, show_progress=False).groupby("Education", observed=False).Income.apply(lambda s: (s == 1).mean())
    lvls = obs.index.to_numpy()
    women_all = (census.Sex == "Female").mean()
    women_15 = (census.loc[census.Education == 15, "Sex"] == "Female").mean()
    for lv in (13, 14, 15, 16):
        print(f"  level {lv}: real {obs[lv]:.3f}, sim (no Sex->Educ) {sim1[lv]:.3f}, "
              f"sim (+Sex->Educ) {sim2[lv]:.3f}")
    print(f"  max |sim2 - real| = {np.abs(sim2 - obs).max():.3f}; "
          f"women {women_all:.0%} overall, {women_15:.0%} of level 15")

    for stage in (1, 2):
        # 2026-12-17: drawn 1:1 for its box (0.96\textwidth x 5.80 cm), labels 8.5 pt
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=S.slide_box(0.96 * S.TEXTWIDTH_PT, 5.80), sharex=True,
            gridspec_kw={"height_ratios": [2.35, 1.0]}
        )
        fig.subplots_adjust(left=0.10, right=0.99, top=0.97, bottom=0.155, hspace=0.12)

        ax1.plot(lvls, obs, color=S.SLATE_DK, lw=1.8, marker="o", ms=3.8,
                 label=f"Census ({len(census):,} rows)", zorder=3)
        ax1.plot(lvls, sim1, color=S.CORAL, lw=1.5, ls="--", marker="o", ms=3.8,
                 mfc="white", label="Simulated (no Sex \u2192 Education)", zorder=4)
        if stage == 2:
            ax1.plot(lvls, sim2, color=S.TEAL, lw=1.6, ls="-.", marker="^", ms=4.0,
                     label="Simulated (+ Sex \u2192 Education)", zorder=5)

        ax1.set_ylim(-0.02, 0.82)
        ax1.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax1.set_ylabel(r"$P(\mathrm{Income} > 50\mathrm{K})$")
        ax1.grid(axis="y", color=S.GRID, linewidth=0.7)
        ax1.set_axisbelow(True)
        ax1.legend(loc="upper left", frameon=False, fontsize=8.5, handlelength=2.6)

        # Callout at level 15, in the empty lower right below the curve, well away from
        # the legend (beside it, the two read as one line); the arrow rises to the point
        # from below, so it never crosses the curves
        ax1.annotate(
            f"Level 15: {sim1[15]:.2f} vs. {obs[15]:.2f}\n"
            f"{women_15:.0%} women ({women_all:.0%} overall)",
            xy=(14.85, sim1[15]), xytext=(16.4, 0.092),
            ha="right", va="center", fontsize=8.5, fontweight="bold", color=S.CORAL,
            arrowprops=dict(arrowstyle="->", color=S.MRED, lw=1.0, shrinkA=3, shrinkB=2),
        )

        # Residual strip
        ax2.axhline(0, color=S.SLATE_DK, lw=0.8, ls="--")
        res1 = (sim1 - obs).to_numpy()
        ax2.vlines(lvls - 0.14, 0, res1, color=S.CORAL, lw=1.8, zorder=3)
        ax2.scatter(lvls - 0.14, res1, color=S.CORAL, s=12, zorder=4, lw=0)
        if stage == 2:
            res2 = (sim2 - obs).to_numpy()
            ax2.vlines(lvls + 0.14, 0, res2, color=S.TEAL, lw=1.8, zorder=3)
            ax2.scatter(lvls + 0.14, res2, color=S.TEAL, s=14, marker="^", zorder=4, lw=0)

        ax2.set_ylim(-0.085, 0.035)
        ax2.set_yticks([-0.06, 0.0])
        ax2.set_yticklabels(["\u2212.06", "0"])
        ax2.set_ylabel("Sim \u2212 real")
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
    desc = set(nx.descendants(dag, "RPS12"))
    no_path = [g for g in rps_genes if g not in desc]  # RPS3, RPL31
    for g in rps_genes:
        print(f"  RPS12 kd, {g}: observed {obs_r[g]:+.2f}, predicted {pred_r[g]:+.2f}")
    for g in tpx_genes:
        print(f"  TPX2 kd, {g}: observed {obs_t[g]:+.2f}, predicted {pred_t[g]:+.2f}")
    print(f"  not descendants of RPS12: {no_path}")

    for stage in (1, 2):
        # 2026-12-17: drawn 1:1 for its box (0.96\textwidth x 5.40 cm), labels 8.5 pt.
        # The legend has its own row above the panel titles (axes top 0.77), and the
        # panels are 0.30 apart, so the left panel's note clears the right panel's genes.
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=S.slide_box(0.96 * S.TEXTWIDTH_PT, 5.40))
        fig.subplots_adjust(left=0.085, right=0.985, top=0.77, bottom=0.175, wspace=0.30)

        def draw_panel(ax, gl, obs, pred, title, note_fn=None):
            ys = np.arange(len(gl))[::-1]
            ax.axvline(0, color=S.SLATE_DK, ls="--", lw=0.9, zorder=1)
            ax.set_xlim(-1.08, 0.66)  # room right of zero for the labels
            ax.set_ylim(-0.6, len(gl) - 0.4)
            ax.set_yticks(ys)
            ax.set_yticklabels(gl, fontweight="bold")
            ax.tick_params(axis="y", length=0)
            ax.set_xticks([-1.0, -0.5, 0.0])
            ax.set_xticklabels(["\u22121.0", "\u22120.5", "0"])
            ax.set_xlabel("Shift in log-expression")
            ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=4)
            ax.grid(axis="x", color=S.GRID, linewidth=0.7)
            ax.set_axisbelow(True)

            for y, g in zip(ys, gl):
                o, p = obs[g], pred[g]
                ax.plot([o, p], [y, y], color=S.CORAL, lw=1.8, alpha=0.85, zorder=2)
                ax.scatter([o], [y], color=S.TEAL, s=30, zorder=4, lw=0,
                           label="Observed (CRISPR)" if y == ys[0] else None)
                ax.scatter([p], [y], color=S.INDIGO, s=28, marker="D", zorder=5, lw=0,
                           label="Predicted (PC graph)" if y == ys[0] else None)
            if note_fn:
                note_fn(ax, ys, gl)

        def note_rps(ax, ys, gl):
            # RPS3 and RPL31 are parents of RPS12 in the learned graph, not descendants:
            # no directed path from RPS12, so the model predicts no change. A bracket right
            # of their two predicted zeros carries the label, clear of every marker.
            y3, y31 = ys[gl.index("RPS3")], ys[gl.index("RPL31")]
            xb, tick = 0.07, 0.035
            ax.plot([xb - tick, xb, xb, xb - tick], [y3 + 0.25, y3 + 0.25, y31 - 0.25, y31 - 0.25],
                    color=S.MRED, lw=0.9, zorder=3)
            ax.text(xb + 0.05, (y3 + y31) / 2, "no directed\npath:\npredicts 0", ha="left",
                    va="center", fontsize=8.5, fontweight="bold", color=S.CORAL,
                    linespacing=1.05)

        def note_tpx(ax, ys, gl):
            # observed shifts of the four genes are small (CKAP5 about -0.16), not zero
            ax.text(0.07, (ys[0] + ys[-1]) / 2, "spurious\nedges: real\nshift small",
                    ha="left", va="center", fontsize=8.5, fontweight="bold",
                    color=S.MRED, linespacing=1.05)

        draw_panel(ax1, rps_genes, obs_r, pred_r, "RPS12 knocked down", note_rps)
        if stage == 2:
            draw_panel(ax2, tpx_genes, obs_t, pred_t, "TPX2 knocked down", note_tpx)
        else:
            ax2.axis("off")

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0),
                   frameon=False, fontsize=8.5, handletextpad=0.3, columnspacing=1.5,
                   borderaxespad=0.2)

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

    # 2026-12-17: drawn 1:1 for its box (\linewidth of a 0.48\textwidth column x 4.1 cm),
    # labels 8-8.5 pt
    fig, ax = plt.subplots(figsize=S.slide_box(208.1, 4.1))
    fig.subplots_adjust(left=0.20, right=0.97, top=0.93, bottom=0.25)

    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 21.5)
    ax.set_yticks([0, 10, 20])
    ax.set_yticklabels(["0%", "10%", "20%"])
    ax.set_ylabel("Visited the website")
    ax.tick_params(axis="x", length=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"No email\n(n = {res[0][3]:,})", f"Email\n(n = {res[1][3]:,})"],
                       fontsize=8.0, linespacing=1.05)
    ax.grid(axis="y", color=S.GRID, linewidth=0.7)
    ax.set_axisbelow(True)

    # both bars are arms of the same experiment, so both are grey; posgreen marks only
    # the causal lift
    for x, e, col, fc in [(0, 0, S.SLATE_DK, S.SLATE_LT), (1, 1, S.SLATE_DK, S.SLATE_LT)]:
        est, lo, hi, _ = res[e]
        ax.bar(x, est, width=0.46, color=fc, edgecolor=col, lw=1.2, zorder=2)
        ax.plot([x, x], [lo, hi], color=col, lw=1.6, zorder=4)
        ax.text(x, hi + 0.6, f"{est:.1f}%", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=col)

    # Lift annotation, in points (the deck never writes "pp")
    lift = res[1][0] - res[0][0]
    ax.annotate("", xy=(0.68, res[1][0]), xytext=(0.68, res[0][0]),
                arrowprops=dict(arrowstyle="<->", color=S.TEAL, lw=1.3, shrinkA=0, shrinkB=0))
    ax.plot([0.23, 0.72], [res[0][0], res[0][0]], color=S.SLATE, ls=":", lw=0.9)
    ax.text(0.60, res[1][0] - 0.3, f"+{lift:.1f} points\n(causal)",
            ha="right", va="center", fontsize=8.0, fontweight="bold", color=S.POSGREEN,
            linespacing=1.05)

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

            # Proportional-width rectangles (grey = small, mblue = large; fig 01 now draws
            # both stone sizes in grey, so recolour this if the figure returns to the slides)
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

    rows = [
        # "past spending" is log_history; "spend" in hillstrom.csv is the post-email outcome
        (2, "Experiment\n(64k RCT)", rct, S.TEAL, "D"),
        (1, "Naive\n(targeted)", naive, S.CORAL, "o"),
        (0, "Adjusted:\npast spending,\nrecency", adj, S.TEAL, "o"),
    ]

    # 2026-12-17: drawn about 1:1 for the size it is shown (\linewidth of a 0.48\textwidth
    # column, width-limited, about 4.7 cm high on the slide), labels 8-8.5 pt.
    # Stage 1: experiment and naive rows, the adjusted row's slot left empty; stage 2 adds
    # the adjusted row. Same axes, ticks and size, so nothing moves between overlays.
    # 13_marketing_targeting.pdf is a copy of stage 2, for the single-figure slide.
    for stage in (1, 2):
        fig, ax = plt.subplots(figsize=S.slide_box(208.1, 4.4))
        fig.subplots_adjust(left=0.33, right=0.86, top=0.97, bottom=0.20)

        ax.axvspan(rct[1], rct[2], color=S.TEAL_LT, alpha=0.75, zorder=1)
        ax.axvline(rct[0], color=S.TEAL, ls="--", lw=1.1, zorder=2)

        shown = rows if stage == 2 else rows[:2]
        for y, _, (b, lo, hi), col, mk in shown:
            ax.plot([lo, hi], [y, y], color=col, lw=1.8, zorder=3)
            ax.scatter([b], [y], color=col, s=28, marker=mk, zorder=4, lw=0)
            ax.text(hi + 0.0025, y, f"{b:.3f}", va="center", ha="left",
                    fontsize=8.5, fontweight="bold", color=col)

        ax.set_xlim(0.042, 0.123)
        ax.set_ylim(-0.6, 2.5)
        ax.set_yticks([r[0] for r in shown])
        ax.set_yticklabels([r[1] for r in shown], fontsize=8.0, linespacing=1.05)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([0.05, 0.07, 0.09, 0.11])
        ax.set_xlabel("Effect on visit rate (95% CI)")
        ax.grid(axis="x", color=S.GRID, linewidth=0.7)
        ax.set_axisbelow(True)

        path = S.save_pdf(fig, f"13_marketing_targeting_{stage}")
    shutil.copyfile(path, S.OUT_DIR / "13_marketing_targeting.pdf")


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

    # Naive & regression: OLS with HC0 (robust) 95% intervals
    f_naive = smf.ols("visit ~ email", data=obs).fit(cov_type="HC0")
    f_reg = smf.ols("visit ~ email + log_history + recency", data=obs).fit(cov_type="HC0")

    def ols_ci(fit, v):
        lo, hi = fit.conf_int().loc[v]
        return fit.params[v], lo, hi

    # IPW (Hajek), as in notebook 06 section 9. Its 95% interval is a percentile
    # bootstrap that refits the propensity model on every resample.
    Z = obs[["log_history", "recency"]].to_numpy()
    e_arr = obs["email"].to_numpy()
    y_arr = obs["visit"].to_numpy()

    def ipw(Zb, eb, yb):
        p = LogisticRegression().fit(Zb, eb).predict_proba(Zb)[:, 1]
        w1, w0 = eb / p, (1 - eb) / (1 - p)
        return (w1 * yb).sum() / w1.sum() - (w0 * yb).sum() / w0.sum()

    ipw_est = ipw(Z, e_arr, y_arr)
    rng = np.random.default_rng(0)
    n_boot = 500
    ipw_boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(obs), len(obs))
        ipw_boots.append(ipw(Z[idx], e_arr[idx], y_arr[idx]))
    ipw_lo, ipw_hi = np.percentile(ipw_boots, [2.5, 97.5])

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
    # No interval is drawn for g-computation, double ML or the fitted network: pgmpy
    # returns their point estimates only, and borrowing the regression's standard
    # error would understate their uncertainty (about 2x for the fitted network).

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

    # rows: (label, estimate, (lo, hi) or None for a point estimate only, colour)
    mkt_rows = [
        ("naive", ols_ci(f_naive, "email")[0], ols_ci(f_naive, "email")[1:], S.MRED),
        ("regression", ols_ci(f_reg, "email")[0], ols_ci(f_reg, "email")[1:], S.MBLUE),
        ("IPW", ipw_est, (ipw_lo, ipw_hi), S.MBLUE),
        ("g-comp. (boost)", gcomp_est, None, S.MBLUE),
        ("double ML", dml_m_est, None, S.MBLUE),
        ("fitted network", net_m_est, None, S.MBLUE),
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

    inc_rows = [
        ("naive", ols_ci(inc_naive, "Education")[0], ols_ci(inc_naive, "Education")[1:], S.MRED),
        ("regression", ols_ci(inc_reg, "Education")[0], ols_ci(inc_reg, "Education")[1:], S.MBLUE),
        ("double ML", dml_i, None, S.MBLUE),
        ("fitted network", net_i_est, None, S.MBLUE),
    ]
    print(f"  experiment {truth:.4f} ({truth_lo:.4f}, {truth_hi:.4f})")
    for name, rows in (("marketing", mkt_rows), ("income", inc_rows)):
        for lbl, b, ci, _ in rows:
            ci_txt = f" ({ci[0]:.4f}, {ci[1]:.4f})" if ci is not None else ""
            print(f"  {name:9s} {lbl:16s} {b:.4f}{ci_txt}")
    print(f"  IPW bootstrap: {n_boot} resamples, propensity refitted, SE {np.std(ipw_boots):.4f}")

    # 2026-12-17: drawn 1:1 for its box (0.98\textwidth x 5.80 cm), labels 8-8.5 pt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=S.slide_box(0.98 * S.TEXTWIDTH_PT, 5.80))
    fig.subplots_adjust(left=0.185, right=0.985, top=0.84, bottom=0.25, wspace=0.47)

    def draw_rows(ax, rows, avoid=None):
        """Forest rows; a point-only label goes left of its marker if it would cross `avoid`."""
        ys = np.arange(len(rows))[::-1]
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(rows) - 0.35)
        ax.grid(axis="x", color=S.GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for y, (_, b, ci, col) in zip(ys, rows):
            if ci is not None:  # estimate with its 95% interval
                ax.plot(ci, [y, y], color=col, lw=1.6, zorder=3)
                ax.scatter([b], [y], color=col, s=26, zorder=4, lw=0)
                right = ci[1]
            else:  # point estimate only: open marker, no interval
                ax.scatter([b], [y], s=26, zorder=4, facecolors="white", edgecolors=col, lw=1.3)
                right = b
            left = ci is None and avoid is not None and b < avoid
            ax.annotate(f"{b:.3f}", xy=(right, y),
                        xytext=(-5.5 if left else (4.5 if ci is not None else 5.5), 0),
                        textcoords="offset points", va="center", ha="right" if left else "left",
                        fontsize=8.0, color=col, fontweight="bold")

    # Left: Marketing, against the experiment and its 95% interval (green band)
    ax1.axvspan(truth_lo, truth_hi, color=S.TEAL_LT, alpha=0.75, zorder=1)
    ax1.axvline(truth, color=S.TEAL, ls="--", lw=1.1, zorder=2)
    ax1.text(truth, 5.72, f"experiment {truth:.3f}", ha="center", va="bottom",
             fontsize=8.0, fontweight="bold", color=S.TEAL)
    ax1.set_xlim(0.022, 0.128)
    ax1.set_xticks([0.03, 0.05, 0.07, 0.09, 0.11])
    ax1.set_xlabel("Effect on visit rate")
    ax1.set_title("Marketing: email \u2192 visit", fontsize=8.5, fontweight="bold",
                  loc="left", pad=13, x=-0.44)
    draw_rows(ax1, mkt_rows, avoid=truth)  # labels clear of the experiment line

    # Right: Income, no ground truth
    ax2.set_xlim(0.042, 0.0625)
    ax2.set_xticks([0.045, 0.050, 0.055, 0.060])
    ax2.set_xlabel("Effect per education level")
    ax2.set_title("Income: education \u2192 >$50K ({Age, Sex})",
                  fontsize=8.5, fontweight="bold", loc="left", pad=13, x=-0.44)
    draw_rows(ax2, inc_rows)
    ax2.text(0.0620, -0.35, "no ground\ntruth line", ha="right", va="bottom",
             fontsize=8.0, color=S.SLATE, style="italic", linespacing=1.05)

    # Key: which rows carry an interval (the naive rows too: OLS with HC0)
    from matplotlib.lines import Line2D
    key = [Line2D([0], [0], color=S.SLATE_DK, lw=1.6, marker="o", ms=4.5, mew=0,
                  label="estimate with 95% CI (naive, regression: HC0; IPW: bootstrap)"),
           Line2D([0], [0], color="none", marker="o", ms=4.5, mfc="white",
                  mec=S.SLATE_DK, mew=1.3, label="point estimate only")]
    fig.legend(handles=key, loc="lower center", ncol=2, bbox_to_anchor=(0.54, 0.0),
               frameon=False, fontsize=8.0, handlelength=1.6, columnspacing=1.6,
               handletextpad=0.4)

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

        ax.text(4.6, 0.22, f"Levels 1–8\n+{100*s_low:.1f} points / level", ha="center", va="center",
                fontsize=9.0, color=S.SLATE_DK)
        ax.text(12.2, 0.54, f"HS 9 → PhD 16\n+{100*s_high:.1f} points / level", ha="center", va="center",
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
# Sensitivity analysis helpers (Cinelli & Hazlett 2020; as in notebook 06 section 13)
# =====================================================================
def _partial_r2(fit, v):
    t = fit.tvalues[v]
    return float(t**2 / (t**2 + fit.df_resid))


def _robustness_value(fit, d):
    """Cinelli & Hazlett RV: the equal strength (both partial R2) that brings the estimate to 0."""
    f = abs(fit.tvalues[d]) / np.sqrt(fit.df_resid)
    return float(0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2))


def _adjusted_estimate(fit, d, r2_d, r2_y):
    bias = fit.bse[d] * np.sqrt(fit.df_resid) * np.sqrt(r2_y * r2_d / (1 - r2_d))
    return np.sign(fit.params[d]) * (abs(fit.params[d]) - bias)


def _benchmark(outcome_fit, treatment_fit, xj):
    """(R2_D, R2_Y) of a confounder as strong as covariate xj (k = 1), as in notebook 06."""
    r2dx, r2yx = _partial_r2(treatment_fit, xj), _partial_r2(outcome_fit, xj)
    r2_d = r2dx / (1 - r2dx)
    r2zx = r2dx**2 / ((1 - r2dx) ** 2)
    r2_y = ((1 + np.sqrt(r2zx)) / np.sqrt(1 - r2zx)) ** 2 * r2yx / (1 - r2yx)
    return r2_d, r2_y


def _sensitivity_axes(ax, fit, d, xmax, ymax, levels, label_pos, zero_pos, title,
                      zero_inline=True, title_pad=4):
    """Contours of the bias-adjusted estimate (Cinelli & Hazlett 2020), shared by figs 17 and 21.

    Grey contours, the zero contour dashed red, the sign-reversal zone shaded light red.
    Contour labels go where their line runs on well past them: a label close to the axes
    edge leaves a short stub of line after it, which reads as a full stop ("0.02.").
    zero_inline=False writes the zero label as plain text at zero_pos, beside the dashed
    line rather than on it: an inline label can leave a dash fragment beside it ("0.").
    """
    xg, yg = np.meshgrid(np.linspace(1e-4, xmax, 300), np.linspace(1e-6, ymax, 300))
    zg = _adjusted_estimate(fit, d, xg, yg)
    ax.contourf(xg, yg, zg, levels=[zg.min() - 1, 0.0], colors=[S.MRED_LT], alpha=0.85, zorder=0)
    cs = ax.contour(xg, yg, zg, levels=levels, colors=S.SLATE, linewidths=0.9, zorder=1)
    ax.clabel(cs, fmt="%.2f", fontsize=8.0, inline=True, inline_spacing=3, manual=label_pos)
    cs0 = ax.contour(xg, yg, zg, levels=[0.0], colors=S.CORAL, linewidths=1.6, linestyles="--",
                     zorder=2)
    if zero_inline:
        ax.clabel(cs0, fmt="0", fontsize=8.5, inline=True, inline_spacing=3, manual=[zero_pos])
    else:
        ax.text(*zero_pos, "0", ha="center", va="center", fontsize=8.5, color=S.CORAL,
                zorder=3)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel(r"Partial $R^2$ with treatment")
    ax.set_ylabel(r"Partial $R^2$ with outcome")
    ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left", pad=title_pad, x=-0.22)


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
    truth = smf.ols("visit ~ email", data=mkt).fit().params["email"]

    rv = _robustness_value(short, "email")
    p_hist = _benchmark(short, short_d, "log_history")
    p_hist = (*p_hist, _adjusted_estimate(short, "email", *p_hist))
    p_rec = (_partial_r2(full_d, "recency"), _partial_r2(full, "recency"))
    p_rec = (*p_rec, _adjusted_estimate(short, "email", *p_rec))
    print(f"  marketing: estimate {short.params['email']:.4f} (truth {truth:.4f}), RV {rv:.3f}")
    print(f"  1x history: R2_D {p_hist[0]:.3f}, R2_Y {p_hist[1]:.4f}, adjusted {p_hist[2]:.4f}")
    print(f"  recency: R2_D {p_rec[0]:.3f}, R2_Y {p_rec[1]:.4f}, adjusted {p_rec[2]:.4f}")

    xmax, ymax = 0.40, 0.020  # zoomed on the outcome axis: the RV point lies above it
    for stage in (1, 2):
        # 2026-12-17: drawn 1:1 for its box (\linewidth of a 0.53\textwidth column x
        # 5.35 cm), labels 8-8.5 pt
        # Axes top 0.845 and title pad 7 pt: the RV triangle on the top edge (stage 2)
        # stays clear of the title. Same axes in both stages, so nothing jumps.
        fig, ax = plt.subplots(figsize=S.slide_box(229.7, 5.35))
        fig.subplots_adjust(left=0.205, right=0.965, top=0.845, bottom=0.19)
        # Stage 1 explains the method and must not reveal the recency test: neutral title.
        # Contour labels near the right edge, where the contours are far apart (0.02 a
        # little further in, so its line runs on past it); the "0" sits in the red zone
        # beside the dashed line; the top band stays free for the note on the RV point.
        title = (rf"Recency hidden: $\hat\beta = {short.params['email']:.3f}$, "
                 f"truth {truth:.3f}") if stage == 2 else \
            r"Marketing: adjusting for a hidden cause $U$"
        _sensitivity_axes(
            ax, short, "email", xmax, ymax, levels=[0.02, 0.04, 0.06],
            label_pos=[(0.335, 0.0108), (0.376, 0.0043), (0.376, 0.0013)],
            zero_pos=(0.374, 0.0179), zero_inline=False, title_pad=7,
            title=title)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4"])
        ax.set_yticks([0, 0.01, 0.02])
        ax.set_yticklabels(["0", "0.01", "0.02"])

        if stage == 2:
            # Actual recency (green) & a confounder as strong as history (blue diamond)
            ax.scatter([p_rec[0]], [p_rec[1]], color=S.TEAL, s=30, zorder=5, lw=0)
            ax.annotate(f"recency (actual):\n{p_rec[2]:.3f}", xy=(p_rec[0], p_rec[1]),
                        xytext=(0.115, 0.0026), ha="center", va="center",
                        fontsize=8.0, fontweight="bold", color=S.TEAL, linespacing=1.05,
                        arrowprops=dict(arrowstyle="->", color=S.POSGREEN, lw=0.9, shrinkB=3),
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9))
            ax.scatter([p_hist[0]], [p_hist[1]], color=S.MBLUE, s=26, marker="D", zorder=5, lw=0)
            ax.annotate(f"1\u00d7 history:\n{p_hist[2]:.3f}", xy=(p_hist[0], p_hist[1]),
                        xytext=(0.245, 0.0100), ha="center", va="center",
                        fontsize=8.0, fontweight="bold", color=S.MBLUE, linespacing=1.05,
                        arrowprops=dict(arrowstyle="->", color=S.MBLUE, lw=0.9, shrinkB=3),
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9))
            # The robustness value: the equal-strength point (rv, rv) on the zero contour.
            # It lies far above this zoomed outcome axis, so mark where it is.
            ax.plot([rv], [ymax], marker="^", ms=5.5, color=S.INK, clip_on=False, zorder=6)
            ax.annotate(f"RV point ({rv:.2f}, {rv:.2f})\nlies above this zoom",
                        xy=(rv, ymax), xytext=(rv + 0.016, ymax - 0.0007), ha="left",
                        va="top", fontsize=8.0, color=S.INK, linespacing=1.05,
                        bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9))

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


# =====================================================================
# 21. Income sensitivity contours (education -> income, {Age, Sex})
# =====================================================================
def fig_21_income_sensitivity():
    """Income sensitivity contours (notebook 06 section 13), styled and sized like fig 17.

    Education -> Income adjusted for {Age, Sex}, linear regression on the full census
    extract; benchmark: a hidden confounder as strong as the linear age term (k = 1).
    """
    a = load_dataset("adult").data
    census = pd.DataFrame({
        "Age": a["age"],
        "Sex": (a["sex"] == "Female").astype(int),
        "Education": a["educ-num"],
        "Income": (a["Income"] == ">50K").astype(int),
    })
    outcome_fit = smf.ols("Income ~ Education + Age + Sex", data=census).fit()
    treatment_fit = smf.ols("Education ~ Age + Sex", data=census).fit()
    est = outcome_fit.params["Education"]
    rv = _robustness_value(outcome_fit, "Education")
    p_age = _benchmark(outcome_fit, treatment_fit, "Age")
    p_age = (*p_age, _adjusted_estimate(outcome_fit, "Education", *p_age))
    print(f"  income: estimate {est:.4f}, RV {rv:.3f}")
    print(f"  1x age (linear term): R2_D {p_age[0]:.4f}, R2_Y {p_age[1]:.4f}, "
          f"adjusted {p_age[2]:.4f}")

    xmax = ymax = 0.5
    # 2026-12-17: drawn 1:1 for the same box as fig 17 (\linewidth of a 0.53\textwidth
    # column x 5.35 cm), labels 8-8.5 pt. 21_income_sensitivity.pdf is the whole figure;
    # 21_income_sensitivity_1.pdf (contours and RV, no benchmark) is for an optional reveal.
    for stage in (1, 2):
        _fig_21_stage(stage, outcome_fit, est, rv, p_age, xmax, ymax)


def _fig_21_stage(stage, outcome_fit, est, rv, p_age, xmax, ymax):
    fig, ax = plt.subplots(figsize=S.slide_box(229.7, 5.35))
    fig.subplots_adjust(left=0.205, right=0.965, top=0.90, bottom=0.19)
    _sensitivity_axes(
        ax, outcome_fit, "Education", xmax, ymax, levels=[0.02, 0.04],
        label_pos=[(0.15, 0.30), (0.07, 0.12)],
        zero_pos=(0.45, 0.16),
        title=rf"Education $\rightarrow$ income: $\hat\beta = {est:.3f}$")
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4", "0.5"])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticklabels(["0", "0.1", "0.2", "0.3", "0.4", "0.5"])

    # The robustness value: the equal-strength point on the zero contour
    ax.plot([0, rv], [0, rv], color=S.SLATE_LT, lw=0.8, ls=":", zorder=1)
    ax.scatter([rv], [rv], s=30, facecolors="white", edgecolors=S.INK, lw=1.3, zorder=6)
    ax.annotate(f"RV = {rv:.2f}\n(equal strength)", xy=(rv, rv), xytext=(0.405, 0.43),
                ha="center", va="center", fontsize=8.0, color=S.INK, linespacing=1.05,
                arrowprops=dict(arrowstyle="->", color=S.INK, lw=0.9, shrinkB=4),
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9))
    if stage == 1:
        S.save_pdf(fig, "21_income_sensitivity_1")
        return
    # Benchmark: a hidden confounder as strong as the linear age term
    ax.scatter([p_age[0]], [p_age[1]], color=S.MBLUE, s=26, marker="D", zorder=5, lw=0,
               clip_on=False)
    ax.annotate(f"1\u00d7 age (linear term):\n{p_age[2]:.3f}", xy=(p_age[0], p_age[1]),
                xytext=(0.325, 0.075), ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=S.MBLUE, linespacing=1.05,
                arrowprops=dict(arrowstyle="->", color=S.MBLUE, lw=0.9, shrinkB=3),
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9))

    S.save_pdf(fig, "21_income_sensitivity")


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
    ("21", fig_21_income_sensitivity),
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
