"""Build the workshop notebooks from their sources in notebooks/src/.

Each notebooks/src/NN_name.py defines TITLE, ABOUT and CELLS (built with the
helpers in src/_cells.py) and becomes notebooks/NN_name.ipynb. The notebooks are
worked examples, not exercises: each worked(...) step shows its question, the code
that answers it, and a "What happened" discussion of the output. Code that only
draws a figure goes in its own plot(...) cell, collapsed by default (cell metadata
jupyter.source_hidden), and each notebook ends with a "Summary" section.

NN is the notebook's place in the workshop: one notebook per hands-on block
(01 When Prediction Misleads, 02 What If with causal graphs, 03 building the
graph, 04 causal discovery, 05 fitting and simulating, 06 inference). Each
notebook follows the slides of the section files named in its SLIDE_SECTIONS,
in slide order. Code that also appears on a slide is copied from the slide with
slide(...), so the notebook and the deck cannot drift apart.

Cells run in one namespace per notebook, from notebooks/ (data are in ../data/).

Usage (from the deck directory, in the Python environment participants use):
    python notebooks/build_notebooks.py [NN ...]            write the notebooks
    python notebooks/build_notebooks.py --check [NN ...]    run every code cell
                                                            (writes nothing)
    python notebooks/build_notebooks.py --execute [NN ...]  write, storing the outputs
"""
import base64
import contextlib
import importlib
import io
import os
import pathlib
import re
import sys
import time
import traceback

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output

HERE = pathlib.Path(__file__).resolve().parent
DECK = HERE.parent
SRC = HERE / "src"
sys.path.insert(0, str(SRC))
os.environ.setdefault("MPLBACKEND", "Agg")

LISTING = re.compile(r"\\begin\{lstlisting\}(?:\[(.*?)\])?\n(.*?)\\end\{lstlisting\}", re.S)
FRAME = re.compile(r"\\begin\{frame\}\[fragile\]\{(.*?)\}(.*?)\\end\{frame\}", re.S)


def slide_listings(section):
    """Code listings (not output boxes) of one section file, keyed by frame title."""
    tex = next(DECK.glob(f"sections/{section}*.tex")).read_text()
    code = {}
    for title, body in FRAME.findall(tex):
        blocks = [b for opts, b in LISTING.findall(body)
                  if "style=output" not in (opts or "") and "style=shell" not in (opts or "")]
        if blocks:
            code[title] = "\n".join(blocks).replace('"data/', '"../data/').rstrip("\n")
    return code


def build(spec):
    """Notebook for one source module."""
    required = getattr(spec, "SLIDE_SECTIONS", [])  # every listing of these must be used
    slides = {s: slide_listings(s) for s in required}
    used = set()
    number = spec.__name__.split("_")[0]
    cells = [new_markdown_cell(
        f"# {spec.TITLE}\n\n"
        f"*Asking \"What If?\": Hands-on Causal Analysis with pgmpy*, SciPy India 2026 workshop: "
        f"notebook {number}.\n\n"
        + spec.ABOUT.strip() + "\n\n"
        + "Every step is worked out: run the cells in order, read the output, and change "
          "the inputs to explore. Cells that only draw a figure start collapsed in JupyterLab "
          "(click the `...` to show the code). Run it from the `notebooks/` folder; the data "
          "are in `../data/` (sources in `../data/README.md`).")]
    for kind, *args in spec.CELLS:
        if kind == "md":
            cells.append(new_markdown_cell(args[0]))
        elif kind == "code":
            cells.append(new_code_cell(args[0]))
        elif kind == "plot":
            cell = new_code_cell(args[0])
            cell.metadata["jupyter"] = {"source_hidden": True}
            cell.metadata["tags"] = ["plot"]
            cells.append(cell)
        elif kind == "slide":
            section, title = args
            if section not in slides:
                slides[section] = slide_listings(section)
            cells.append(new_code_cell(slides[section][title]))
            used.add((section, title))
        elif kind == "worked":
            prompt, solution, discussion = args
            cells.append(new_markdown_cell(f"**Worked example.** {prompt}"))
            cells.append(new_code_cell(solution))
            cells.append(new_markdown_cell(f"**What happened.** {discussion}"))
        else:
            raise ValueError(kind)
    unused = {(s, t) for s in required for t in slides[s]} - used
    assert not unused, f"{spec.__name__}: slide code not in the notebook: {sorted(unused)}"
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def figure_outputs():
    """Close open matplotlib figures and return them as PNG display outputs."""
    if "matplotlib.pyplot" not in sys.modules:
        return []
    plt = sys.modules["matplotlib.pyplot"]
    outs = []
    for num in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(num).savefig(buf, format="png", dpi=90, bbox_inches="tight")
        outs.append(new_output("display_data", data={
            "image/png": base64.b64encode(buf.getvalue()).decode(), "text/plain": "<Figure>"}))
    plt.close("all")
    return outs


def run(nb, label, store=False):
    """Run the code cells in one namespace from notebooks/; return the number of failures."""
    ns, failed, count = {"__name__": "__main__"}, 0, 0
    cwd = os.getcwd()
    os.chdir(HERE)
    try:
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            count += 1
            out = io.StringIO()
            start = time.perf_counter()
            try:
                with contextlib.redirect_stdout(out):
                    exec(compile(cell.source, f"<{label} cell {count}>", "exec"), ns)
                last = out.getvalue().strip().splitlines()[-1:]
                print(f"ok    {label} cell {count} ({time.perf_counter() - start:.1f} s): "
                      f"{last[0][:90] if last else ''}")
            except Exception:
                failed += 1
                print(f"FAIL  {label} cell {count} ({time.perf_counter() - start:.1f} s)")
                traceback.print_exc()
            if store:
                cell.execution_count = count
                cell.outputs = ([new_output("stream", name="stdout", text=out.getvalue())]
                                if out.getvalue() else []) + figure_outputs()
            else:
                figure_outputs()
    finally:
        os.chdir(cwd)
    return failed


def main(args):
    flags = {a for a in args if a.startswith("--")}
    wanted = [a for a in args if not a.startswith("--")]
    sources = sorted(p.stem for p in SRC.glob("[0-9][0-9]_*.py"))
    if wanted:
        sources = [s for s in sources if s.split("_")[0] in wanted]
    failed = 0
    for name in sources:
        spec = importlib.import_module(name)
        nb = build(spec)
        path = HERE / f"{name}.ipynb"
        if "--check" in flags:  # run in memory; leave the written notebook untouched
            failed += run(nb, path.name)
            continue
        if "--execute" in flags:
            failed += run(nb, path.name, store=True)
        nbformat.write(nb, path)
        print(f"wrote {path.relative_to(DECK)}")
    print(f"{len(sources)} notebooks, {failed} failing cells")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
