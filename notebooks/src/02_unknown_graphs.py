"""Notebook 02 (section 2, When the Causes Are Unknown): genes and proteins.

Seeing vs doing on real knockdowns (K562 Perturb-seq extract in ../data), and
how little correlations reveal about a known signalling network (Sachs et al.
2005, loaded with pgmpy).
"""
from _cells import code, exercise, md, slide

TITLE = "When the Causes Are Unknown"
ABOUT = """
Two biological systems where nobody can draw the causal graph from memory. In
single cells we compare what the data *show* (seeing) with what happens when a
gene is silenced (doing). In signalling proteins we compare correlations with a
network that biologists have mapped. About 15 minutes, take-home.
"""
SLIDE_SECTIONS = ["2_"]

CELLS = [
    code('''
        import itertools

        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf
        from pgmpy.datasets import load_dataset
    '''),

    md("""
        ## 1. Does TPX2 regulate NUF2?

        One row per K562 cell from the essential-gene Perturb-seq screen (Replogle et al.,
        *Cell* 2022, via CausalBench): normalized expression of the genes TPX2 and NUF2.
        `knockdown` says which gene CRISPR silenced in that cell: `none` for the
        10,691 unperturbed cells. In unperturbed cells, a model predicts that a cell
        without TPX2 has 45% less NUF2:
    """),
    slide("2_", "Example 4: Will Knocking Down TPX2 Lower NUF2?"),
    exercise(
        """Test the prediction. 212 cells had TPX2 silenced. By how much does NUF2
        change in those cells, compared with the unperturbed cells?""",
        '''
        kd = g[g.knockdown == "TPX2"]  # cells with TPX2 silenced
        print(f"TPX2 is zero in {(kd.TPX2 == 0).mean():.0%} of these cells")
        # Exercise: relative change of mean NUF2 in kd compared with ctrl
        ''',
        '''
        kd = g[g.knockdown == "TPX2"]  # cells with TPX2 silenced
        print(f"TPX2 is zero in {(kd.TPX2 == 0).mean():.0%} of these cells")
        change = kd.NUF2.mean() / ctrl.NUF2.mean() - 1
        print(f"NUF2 after silencing TPX2: {change:+.0%}")
        ''',
        """TPX2 is gone in every cell (CausalBench keeps only cells where the knockdown
        took), but NUF2 barely moves: $-2\\%$ against the predicted $-45\\%$ (Welch
        $t = -0.7$ on log counts, as on the slide). Seeing and doing disagree."""),
    exercise(
        """Maybe the arrow points the other way. Compute seeing and doing for
        NUF2 $\\rightarrow$ TPX2 (404 cells had NUF2 silenced).""",
        '''
        def seeing(cause, effect):
            """Predicted change in `effect` when `cause` is absent (unperturbed cells)."""
            fit = smf.ols(f"{effect} ~ I({cause} > 0)", data=ctrl).fit()
            return fit.params["Intercept"] / ctrl[effect].mean() - 1


        print(f"seeing, NUF2 -> TPX2: {seeing('NUF2', 'TPX2'):+.0%}")
        # Exercise: doing, the change in TPX2 in cells with NUF2 silenced
        ''',
        '''
        def seeing(cause, effect):
            """Predicted change in `effect` when `cause` is absent (unperturbed cells)."""
            fit = smf.ols(f"{effect} ~ I({cause} > 0)", data=ctrl).fit()
            return fit.params["Intercept"] / ctrl[effect].mean() - 1


        print(f"seeing, NUF2 -> TPX2: {seeing('NUF2', 'TPX2'):+.0%}")
        kd = g[g.knockdown == "NUF2"]
        print(f"doing,  NUF2 -> TPX2: {kd.TPX2.mean() / ctrl.TPX2.mean() - 1:+.0%}")
        ''',
        """Seeing $-20\\%$, doing $+3\\%$: neither gene regulates the other. Both are
        mitotic genes, switched on together when a cell prepares to divide. The cell
        cycle is a hidden common cause: it creates the association, and silencing
        either gene leaves the other untouched. Nothing in the unperturbed data
        alone tells you this."""),

    md("""
        ## 2. Signalling proteins: correlations vs a known network

        Nine phosphorylated proteins and two phospholipids (PIP2, PIP3), measured in
        single human T cells (Sachs et al.,
        *Science* 2005), with the consensus network biologists assembled from the
        literature (`ground_truth`, 20 edges). We use the 853 cells with the standard
        stimulation and no drug.
    """),
    code('''
        sachs = load_dataset("sachs_mixed")
        V = ["raf", "mek", "plc", "pip2", "pip3", "erk", "akt", "pka", "pkc", "p38", "jnk"]
        flags = sachs.interventions.astype(int)  # stimulation and drug indicators
        unperturbed = (flags.cd3_cd28 == 1) & (flags.drop(columns="cd3_cd28").sum(axis=1) == 0)
        base = sachs.data.loc[unperturbed, V]
        C = base.corr()
        edges = list(sachs.ground_truth.edges())
        print(f"{len(base)} cells, {len(edges)} known edges")
        print(C.round(2).loc[["raf", "mek", "erk", "akt", "pka"], ["raf", "mek", "erk", "akt", "pka"]])
    '''),
    exercise(
        """If correlation were a good guide to the network, known edges would show
        strong correlations and other pairs would not. How many of the 20 known
        edges have $|r| \\geq 0.2$? How many of the 55 pairs have $|r| \\geq 0.2$
        in total?""",
        '''
        pairs = list(itertools.combinations(V, 2))
        # Exercise: count known edges with |r| >= 0.2, and all pairs with |r| >= 0.2
        ''',
        '''
        pairs = list(itertools.combinations(V, 2))
        strong_edges = [(a, b) for a, b in edges if abs(C.loc[a, b]) >= 0.2]
        strong_pairs = [(a, b) for a, b in pairs if abs(C.loc[a, b]) >= 0.2]
        print(f"known edges with |r| >= 0.2: {len(strong_edges)} of {len(edges)}")
        print(f"all pairs with |r| >= 0.2:   {len(strong_pairs)} of {len(pairs)}")
        print(f"r(mek, erk) = {C.loc['mek', 'erk']:.2f}")
        ''',
        """Only 7 of the 20 known edges show $|r| \\geq 0.2$ (those 7 are exactly the
        7 strong pairs). Even the textbook edge Mek $\\rightarrow$ Erk has
        $r = 0.02$ in these cells. Correlations find a few edges, miss most, and
        never give the direction."""),
    exercise(
        """Erk and Akt correlate strongly ($r = 0.87$). The consensus network has
        Erk $\\rightarrow$ Akt, *and* PKA $\\rightarrow$ Erk, PKA $\\rightarrow$ Akt.
        Remove the part explained by PKA: correlate the residuals of Erk and Akt
        after regressing each on PKA. How much of the correlation is left?""",
        '''
        r = C.loc["erk", "akt"]
        print(f"r(erk, akt) = {r:.2f}")
        # Exercise: partial correlation of erk and akt given pka
        ''',
        '''
        r = C.loc["erk", "akt"]
        print(f"r(erk, akt) = {r:.2f}")
        res_erk = smf.ols("erk ~ pka", data=base).fit().resid
        res_akt = smf.ols("akt ~ pka", data=base).fit().resid
        print(f"r(erk, akt | pka) = {res_erk.corr(res_akt):.2f}")
        ''',
        """The correlation barely changes after removing PKA, so PKA is not the
        reason Erk and Akt move together in these cells. A strong correlation is
        compatible with a direct edge, a common cause, or both; telling them apart
        needs the rules for reading a graph (next section) and, often,
        interventions."""),

    md("""
        ## Take-home

        In both systems the unperturbed data show associations that do not survive
        an intervention, and miss edges that do exist. To predict what an
        intervention will do, we need a causal graph: from knowledge, from data plus
        assumptions, or from experiments.
    """),
]
