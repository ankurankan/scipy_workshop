.PHONY: all clean check notebooks figs

all: main.pdf

clean :
	rm -f main.aux main.bbl main.blg main.fls main.fdb_latexmk main.pdf main.log main.out main.nav main.toc main.snm

figs :
	$(PYTHON) figs/build_figs.py

main.pdf : main.tex $(wildcard sections/*.tex) $(wildcard data/*) $(wildcard figs/*) $(wildcard figs/out/*.pdf)
	latexmk -pdf -use-make main.tex

# Python with the participants' packages (notebooks/requirements.txt, pgmpy dev),
# e.g. make check PYTHON=~/venvs/workshop/bin/python
PYTHON ?= python3

# run every Python listing and compare printed output with the slides,
# then run every cell of every notebook (participant and solutions versions)
SECTIONS = $(shell ls sections/[0-9]*.tex | sort -V)
check :
	$(PYTHON) check_snippets.py $(SECTIONS)
	$(PYTHON) notebooks/build_notebooks.py --check

# rebuild all notebooks from notebooks/src/; store outputs in the solutions versions
notebooks :
	$(PYTHON) notebooks/build_notebooks.py --execute
