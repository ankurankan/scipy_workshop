"""Build the appendix notebooks from their sources in appendix/src/.

One tutorial notebook per motivating example of the workshop (the nine examples
of the first draft; three are still on the slides: Berkeley, birth weight and the
K562 knockdowns). Each appendix/src/NN_name.py
defines TITLE, ABOUT and CELLS, built with md() and code() from
notebooks/src/_cells.py, and becomes appendix/NN_name.ipynb. Like the
workshop notebooks, each notebook is a worked analysis.

Cells run in one namespace per notebook, from appendix/ (data are in ../data/).
The runner records printed output and matplotlib figures, so print what should
be shown rather than relying on a cell's last expression.

Usage (from the deck directory, in the Python environment participants use):
    python appendix/build_appendix.py [NN ...]            write the notebooks
    python appendix/build_appendix.py --check [NN ...]    run every code cell (writes nothing)
    python appendix/build_appendix.py --execute [NN ...]  write, storing the outputs
"""
import importlib
import importlib.util
import pathlib
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = pathlib.Path(__file__).resolve().parent
DECK = HERE.parent
SRC = HERE / "src"

# reuse the workshop runner (one namespace per notebook, stdout and figures captured)
_spec = importlib.util.spec_from_file_location("build_notebooks", DECK / "notebooks" / "build_notebooks.py")
bn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bn)
bn.HERE = HERE  # run() changes into this folder, so ../data/ resolves the same way
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(DECK / "notebooks" / "src"))  # _cells.py


def build(spec):
    number = spec.__name__.split("_")[0]
    cells = [new_markdown_cell(
        f"# {spec.TITLE}\n\n"
        f"*Asking \"What If?\": Hands-on Causal Analysis with pgmpy*, SciPy India 2026 workshop: "
        f"appendix notebook {number}.\n\n"
        + spec.ABOUT.strip() + "\n\n"
        "Run it from the `appendix/` folder; the data are in `../data/` "
        "(sources in `../data/README.md`).")]
    for kind, *args in spec.CELLS:
        if kind == "md":
            cells.append(new_markdown_cell(args[0]))
        elif kind == "code":
            cells.append(new_code_cell(args[0]))
        else:
            raise ValueError(f"{spec.__name__}: appendix notebooks use md() and code() only, not {kind}")
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main(args):
    flags = {a for a in args if a.startswith("--")}
    wanted = [a for a in args if not a.startswith("--")]
    sources = sorted(p.stem for p in SRC.glob("[0-9][0-9]_*.py"))
    if wanted:
        sources = [s for s in sources if s.split("_")[0] in wanted]
    failed = 0
    for name in sources:
        nb = build(importlib.import_module(name))
        path = HERE / f"{name}.ipynb"
        if "--check" in flags:
            failed += bn.run(nb, path.name)
            continue
        if "--execute" in flags:
            failed += bn.run(nb, path.name, store=True)
        nbformat.write(nb, path)
        print(f"wrote {path.relative_to(DECK)}")
    print(f"{len(sources)} notebooks, {failed} failing cells")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
