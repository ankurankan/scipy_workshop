.PHONY: all clean check notebooks figs

all: main.pdf

# Python with the participants' packages (notebooks/requirements.txt, pgmpy dev),
# e.g. make check PYTHON=~/venvs/workshop/bin/python
PYTHON ?= python3

clean :
	rm -f main.aux main.bbl main.blg main.fls main.fdb_latexmk main.pdf main.log main.out main.nav main.toc main.snm

# figs/build_figs.py writes the slide figures to figs/out/*.pdf (git-ignored).
# `make figs` rebuilds all of them.
figs :
	OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 $(PYTHON) figs/build_figs.py

# On a fresh clone figs/out/ has no PDFs yet: build them once before the deck. The
# prerequisite is order-only, so existing figures are never rebuilt for being older.
FIGS_OUT := $(wildcard figs/out/*.pdf)

main.pdf : main.tex $(wildcard sections/*.tex) $(wildcard data/*) $(wildcard figs/*) $(FIGS_OUT) | $(if $(FIGS_OUT),,figs)
	latexmk -pdf -use-make main.tex

# latexmk -use-make asks make for any file LaTeX could not find; a missing figure
# (e.g. one added since the last build) is made by running the figure builder.
figs/out/%.pdf :
	$(PYTHON) figs/build_figs.py

# run every Python listing and compare printed output with the slides,
# then run every cell of every notebook
SECTIONS = $(shell ls sections/[0-9]*.tex | sort -V)
check :
	$(PYTHON) check_snippets.py $(SECTIONS)
	$(PYTHON) notebooks/build_notebooks.py --check

# rebuild all notebooks from notebooks/src/, with their outputs
notebooks :
	$(PYTHON) notebooks/build_notebooks.py --execute
