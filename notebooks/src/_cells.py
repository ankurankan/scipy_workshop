"""Cell helpers for the notebook sources (see ../build_notebooks.py)."""
from textwrap import dedent


def _clean_md(text):
    """Dedent a triple-quoted string whether text starts on line 1 or line 2."""
    lines = text.splitlines()
    if len(lines) > 1 and lines[0].strip() and not lines[0].startswith((" ", "\t")):
        return (lines[0].strip() + "\n" + dedent("\n".join(lines[1:]))).strip()
    return dedent(text).strip()


def md(text):
    """A markdown cell."""
    return ("md", _clean_md(text))


def code(text):
    """A code cell."""
    return ("code", dedent(text).strip("\n"))


def plot(text):
    """A code cell that only draws a figure. It is kept apart from the analysis cells and
    starts collapsed in JupyterLab, so the analysis code reads as one piece."""
    return ("plot", dedent(text).strip("\n"))


def slide(section, title):
    """The code listing(s) of the [fragile] frame `title` in sections/<section>*.tex."""
    return ("slide", section, title)


def worked(prompt, solution, discussion):
    """A worked example: the question, the code that answers it, and what the output shows."""
    return ("worked", _clean_md(prompt), dedent(solution).strip("\n"), _clean_md(discussion))
