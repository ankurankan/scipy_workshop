"""Cell helpers for the notebook sources (see ../build_notebooks.py)."""
from textwrap import dedent


def md(text):
    """A markdown cell."""
    return ("md", dedent(text).strip())


def code(text):
    """A code cell that is the same in both versions."""
    return ("code", dedent(text).strip("\n"))


def slide(section, title):
    """The code listing(s) of the [fragile] frame `title` in sections/<section>*.tex."""
    return ("slide", section, title)


def exercise(prompt, starter, solution, discussion):
    """Prompt + starter cell (participants) or solution cell + discussion (solutions)."""
    return ("exercise", dedent(prompt).strip(), dedent(starter).strip("\n"),
            dedent(solution).strip("\n"), dedent(discussion).strip())
