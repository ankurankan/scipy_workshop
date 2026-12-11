"""TEMPORARY staging builder for the notebook consolidation (2026-12-11); deleted at the switch.

Builds notebooks_next/src/NN_name.py into notebooks_next/NN_name{,_solutions}.ipynb with the
workshop builder (notebooks/build_notebooks.py): same cell helpers, same slide() lookup, same
runner. Cells run from notebooks_next/, so ../data/ resolves as it does from notebooks/.

    python notebooks_next/build_next.py --check NN      run every cell of both versions
    python notebooks_next/build_next.py --execute NN    write both, outputs in the solutions
"""
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DECK = HERE.parent
_spec = importlib.util.spec_from_file_location("build_notebooks", DECK / "notebooks" / "build_notebooks.py")
bn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bn)
bn.HERE, bn.SRC = HERE, HERE / "src"
sys.path.insert(0, str(DECK / "notebooks" / "src"))  # _cells.py
sys.path.insert(0, str(HERE / "src"))

if __name__ == "__main__":
    sys.exit(bn.main(sys.argv[1:]))
