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
    """A code cell that is the same in both versions."""
    return ("code", dedent(text).strip("\n"))


def slide(section, title):
    """The code listing(s) of the [fragile] frame `title` in sections/<section>*.tex."""
    return ("slide", section, title)


def exercise(prompt, starter, solution, discussion):
    """Prompt + starter cell (participants) or solution cell + discussion (solutions)."""
    return ("exercise", _clean_md(prompt), dedent(starter).strip("\n"),
            dedent(solution).strip("\n"), _clean_md(discussion))
