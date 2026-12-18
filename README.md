# Asking "What If?": Hands-on Causal Analysis with pgmpy

Materials for the SciPy India 2026 workshop: six hands-on notebooks, nine worked
case studies, the datasets, and the Beamer slides.

## Setup

You need Python 3.10 or newer and `git` (pgmpy is installed from its development
branch). Run these commands in a terminal.

1. Get the workshop materials:

       git clone https://github.com/ankurankan/scipy_workshop
       cd scipy_workshop

2. Create and activate an environment.

   Linux and macOS:

       python3 -m venv .venv
       source .venv/bin/activate

   Windows (Command Prompt or PowerShell):

       py -m venv .venv
       .venv\Scripts\activate

   On Ubuntu without the venv module, first run `sudo apt install python3-venv`.

3. Install pgmpy and the other packages:

       pip install -r notebooks/requirements.txt

4. Start JupyterLab from the repository root (the `scipy_workshop` folder):

       jupyter lab

   Then open `notebooks/01_when_prediction_misleads.ipynb`. Starting from the root
   keeps `notebooks/`, `appendix/` and `data/` visible in the file browser. Each
   notebook runs in its own folder, so its relative data paths work.

Run the first cell of notebook 01 before the workshop. It checks the environment
and downloads the pgmpy datasets that later notebooks use (the Adult census and the
Sachs proteins), so it needs an internet connection once.

## Contents

    notebooks/   01-06: one notebook per hands-on block, worked examples
    appendix/    01-09: worked case studies of the motivating examples
    data/        datasets and the scripts that build them; sources in data/README.md
    sections/    the slides, one file per section (main.tex includes them)
    figs/        figs/build_figs.py writes the figures to figs/out/

## Building the slides (maintainers)

The slides need a LaTeX installation with `latexmk`, and the workshop Python
environment for the figures:

    make            # builds the figures if figs/out/ is missing, then main.pdf
    make figs       # rebuilds all figures
    make check      # runs every slide listing and every notebook cell
    make notebooks  # rebuilds the notebooks from notebooks/src/, with outputs

`make` uses `python3`; pass `PYTHON=...` to use another interpreter, for example
`make PYTHON=.venv/bin/python`.
