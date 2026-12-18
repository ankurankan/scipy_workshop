"""Shared visual style and color grammar for workshop slide & notebook figures.

Every data figure in the slides (figs/out/*.pdf) and matching plots in the
notebooks use this module so typography, spacing, and color semantics match
throughout the workshop.
"""
from pathlib import Path
import re
import shutil
import subprocess
import matplotlib as mpl
import matplotlib.pyplot as plt

# Deck palette from main.tex (lines 27-30), per CLAUDE.md Principle 4:
# grey for structure; colour only for fixed semantic meanings.
SLATE = "#7A7A7A"       # neutral mid grey (black!52) -- observational / structure
SLATE_LT = "#D0D0D0"    # neutral light grey (black!18) -- reference / baseline fill
SLATE_DK = "#454545"    # neutral dark grey (black!73) -- primary neutral line/text
GRID = "#ECECEC"        # subtle reference gridlines (black!8)
INK = "#1F1F1F"         # primary dark text/axes (black!88)

MRED = "#C82828"        # main.tex mred (200,40,40) -- bias / bad control / alert / error
MRED_LT = "#F8E5E5"     # mred!12
MRED_MD = "#E6A2A2"     # mred!42 -- intermediate severity / secondary alert
MBLUE = "#234BC8"       # main.tex mblue (35,75,200) -- fitted model / primary curve
MBLUE_LT = "#E5E9F8"    # mblue!12
MPURP = "#823CAA"       # main.tex mpurp (130,60,170) -- latent / unmeasured cause
MPURP_LT = "#F0E8F5"    # mpurp!12
POSGREEN = "#148C3C"    # main.tex posgreen (20,140,60) -- valid causal / RCT / truth
POSGREEN_LT = "#E3F1E8" # posgreen!12

# Semantic aliases kept for readability in build_figs.py
TEAL, TEAL_LT = POSGREEN, POSGREEN_LT
CORAL, CORAL_LT = MRED, MRED_LT
INDIGO, INDIGO_LT = MBLUE, MBLUE_LT
PURPLE, PURPLE_LT = MPURP, MPURP_LT

OUT_DIR = Path(__file__).resolve().parent / "out"


# \textwidth of the 16:9 Boadilla deck, in TeX points (1/72.27 in)
TEXTWIDTH_PT = 433.48


def slide_box(width_pt, height_cm):
    r"""figsize (inches) of a figure shown in an \includegraphics box at 1:1.

    width_pt is the box width in TeX points (e.g. \linewidth of the column, or
    0.96 * TEXTWIDTH_PT), height_cm the box's height=...cm. The figures are drawn at
    the size they are shown, so a 8.5 pt matplotlib label is 8.5 pt on the slide
    (body text is 11 pt). trim_pdf_suite then crops the blank margins, and
    keepaspectratio scales the result up slightly to fill the box.
    """
    return width_pt / 72.27, height_cm / 2.54


def apply_style():
    """Apply crisp matplotlib rcParams for figures drawn 1:1 on Beamer 16:9 slides."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#808080",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.labelpad": 2.5,
        "axes.titlepad": 4.0,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "text.color": INK,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.transparent": True,
    })


def despine(ax, left=False, bottom=False):
    """Remove top/right spines (and optionally left/bottom)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if left:
        ax.spines["left"].set_visible(False)
    if bottom:
        ax.spines["bottom"].set_visible(False)


def save_pdf(fig, name, tight=False):
    """Save figure to figs/out/<name>.pdf.

    Use tight=False (with explicit subplots_adjust) for multi-stage overlay figures
    so stage 1 and stage 2 align with zero pixel shift in Beamer.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.pdf"
    kwargs = {"bbox_inches": "tight", "pad_inches": 0.04} if tight else {}
    fig.savefig(path, format="pdf", **kwargs)
    plt.close(fig)
    return path


def trim_pdf_suite(paths, pad_pt=2.5):
    """Crop overlay PDFs (e.g. *_1.pdf, *_2.pdf) to their shared union ink bbox.

    Uses Ghostscript (vector-preserving, CompatibilityLevel 1.5 for alpha) so
    multi-stage Beamer overlays remain pixel-locked with zero shift while
    stripping excess matplotlib canvas margins.
    """
    paths = [Path(p) for p in paths if Path(p).exists()]
    if not paths or shutil.which("gs") is None:
        return
    xs0, ys0, xs1, ys1 = [], [], [], []
    for p in paths:
        out = subprocess.check_output(
            ["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=bbox", str(p)],
            stderr=subprocess.STDOUT, text=True,
        )
        m = re.search(
            r"%%HiResBoundingBox:\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",
            out,
        )
        if not m:
            continue
        x0, y0, x1, y1 = map(float, m.groups())
        if x1 > x0 and y1 > y0:
            xs0.append(x0); ys0.append(y0); xs1.append(x1); ys1.append(y1)
    if not xs0:
        return
    bx0, by0 = max(0.0, min(xs0) - pad_pt), max(0.0, min(ys0) - pad_pt)
    bx1, by1 = max(xs1) + pad_pt, max(ys1) + pad_pt
    box = f"{bx0:.2f} {by0:.2f} {bx1:.2f} {by1:.2f}"
    for p in paths:
        tmp = p.with_suffix(".crop.pdf")
        subprocess.check_call([
            "gs", "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
            "-dCompatibilityLevel=1.5", "-sDEVICE=pdfwrite",
            f"-sOutputFile={tmp}",
            "-c", f"[/CropBox [{box}] /MediaBox [{box}] /PAGES pdfmark",
            "-f", str(p),
        ])
        tmp.replace(p)
