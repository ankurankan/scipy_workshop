"""Run every Python listing in the given .tex files and check printed output.

Listings with the same ``name=`` run in order in one namespace (across files,
in the order given), so a slide can build on the previous one. Colour escapes
like ``(*\\textcolor{c}{...}*)`` are stripped first. Shell listings
(``style=shell``) are skipped. A listing with ``style=output`` is not run: it
must equal what the code listing just before it printed.

Run from the deck directory (snippets read ``data/...``).
Usage: python check_snippets.py sections/*.tex
"""

import contextlib
import io
import re
import sys
import traceback
from collections import defaultdict

LISTING = re.compile(r"\\begin\{lstlisting\}(?:\[(.*?)\])?\n(.*?)\\end\{lstlisting\}", re.S)
ESCAPE = re.compile(r"\(\*\\textcolor\{[^}]*\}\{(.*?)\}\*\)")


def clean(text):
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def main(paths):
    namespaces = defaultdict(lambda: {"__name__": "__main__"})
    counts = defaultdict(int)
    failed = blocks = 0
    last = None  # (label, stdout) of the previous code listing
    for path in paths:
        for opts, body in LISTING.findall(open(path).read()):
            opts = opts or ""
            if "style=shell" in opts:
                continue
            if "style=output" in opts:
                if last is None or clean(last[1]) != clean(body):
                    failed += 1
                    print(f"FAIL  output after {last[0] if last else '?'} differs:\n"
                          f"--- slide\n{clean(body)}\n--- actual\n{clean(last[1]) if last else ''}")
                else:
                    print(f"ok    output of {last[0]}")
                last = None
                continue
            name = re.search(r"name=(\w+)", opts)
            name = name.group(1) if name else f"anon{blocks}"
            counts[name] += 1
            blocks += 1
            label = f"{path}:{name} block {counts[name]}"
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    exec(compile(ESCAPE.sub(r"\1", body), label, "exec"), namespaces[name])
                print(f"ok    {label}")
                last = (label, out.getvalue())
            except Exception:
                failed += 1
                print(f"FAIL  {label}")
                traceback.print_exc()
                last = None
    print(f"{blocks} code blocks, {failed} failures")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
