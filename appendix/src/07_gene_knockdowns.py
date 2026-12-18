"""Appendix notebook 07: which gene regulates which? (K562 Perturb-seq knockdowns)

The long version of the discovery section's slide "Will Knocking Down
TPX2 Lower NUF2?" (sections/7_causal_discovery.tex), with the cut frame "Example 7:
Knockdowns Reveal the Direction" (sections/cut_for_length.tex). Data: data/k562_genes.csv
(data/k562_extract.py), the same cells as data/k562_tpx2_nuf2.csv.
"""
from _cells import code, md

TITLE = "Which Gene Regulates Which? Knockdowns in Single Cells"
ABOUT = """
In unperturbed K562 cells the genes TPX2 and NUF2 are correlated, and a model
trained on those cells predicts that a cell without TPX2 has 45% less NUF2. We test
that prediction on cells in which TPX2 was knocked down, compare three causal graphs
that fit the correlation, trace the association to a hidden common cause (the cell
cycle), and use a second pair of genes, RPS6 and RPL5, to show how knockdowns reveal
a direction that a correlation cannot. Runs in a few seconds.
"""

CELLS = [
    md("""
        ## 1. The problem: does TPX2 regulate NUF2?

        Inside a cell, genes switch one another on and off. Knowing which gene
        regulates which tells biologists where to intervene: which gene to target to
        change another. But a human cell has thousands of active genes, and for most
        pairs nobody knows whether one regulates the other, or in which direction.
        Nobody can draw the causal graph.

        Take two genes, **TPX2** and **NUF2**. Both work during cell division: TPX2
        helps assemble the mitotic spindle, NUF2 is part of the kinetochore that
        attaches chromosomes to it. In cells left alone, the two are correlated. The
        decision: *to lower NUF2, should we knock down TPX2?*

        A predictive analysis answers yes. Train a model on unperturbed cells and ask
        what NUF2 looks like in cells without TPX2: about 45% lower. Read as a recipe
        for action, that says "remove TPX2 and NUF2 falls by 45%". This notebook tests
        that recipe against an experiment and then asks which causal graph explains
        both what we see and what the experiment does.
    """),
    code('''
        import itertools
        import math

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf
        from scipy import stats

        from pgmpy.base import DAG
        from pgmpy.causal_discovery import PC
        from pgmpy.ci_tests import Pearsonr
    '''),

    md("""
        ## 2. The data: a Perturb-seq screen

        **Perturb-seq** (Replogle et al., *Cell* 2022) combines two techniques:

        - **CRISPR interference (CRISPRi)**: a guide RNA steers a disabled Cas9 protein,
          fused to a repressor, to the start of one gene. The gene is *knocked down*:
          its expression is silenced, though the DNA is left intact.
        - **Single-cell RNA sequencing**: the RNA molecules of each cell are counted,
          gene by gene, along with the guide, so we know which gene was knocked down in
          which cell.

        The cells are K562, a human leukemia cell line. Which guide a cell receives is
        random. **Control cells** receive a non-targeting guide: they go through the
        same procedure, but no gene is knocked down. Control cells show the system as
        it runs on its own (*seeing*); knockdown cells show what happens when we set a
        gene (*doing*). Because the guides land at random, the two groups are otherwise
        comparable, like the arms of a randomized trial.

        Counts are **normalized** so that a cell that was sequenced more deeply does not
        look as if it expressed more of every gene, and stored as
        log(1 + normalized count). CausalBench (Chevalley et al., *Commun. Biol.* 2025)
        packaged the essential-gene screen in K562 as a benchmark: 622 genes and 162,751
        cells, available in pgmpy as `load_dataset("causalbench_k562")`. CausalBench
        keeps only knockdown cells in which the target's expression was low: at or
        below the 10th percentile of the control cells. For a gene that often goes
        undetected that percentile is zero, so for TPX2 and NUF2 the kept knockdown
        cells are those in which the target was not detected at all, a tie with the
        cutoff (next cell). That shows the knockdown lowered its target, not that it
        silenced it completely: single-cell sequencing misses many molecules, and
        TPX2 goes undetected in 14% of the control cells too.

        We use an extract, `data/k562_genes.csv` (built by `data/k562_extract.py`): 19
        genes, all control cells, and the cells in which one of the 19 genes was knocked
        down. Nine genes are active when a cell prepares to divide (the G2/M phase of the
        cell cycle: TPX2, NUF2 and seven others), ten code for ribosomal proteins.
        Single-cell counts are small, and often a gene is not detected at all in a cell.
        Percentage changes below use the normalized counts; correlations and tests use
        the log scale, where the counts are less skewed.
    """),
    code('''
        cells = pd.read_csv("../data/k562_genes.csv")  # log(1 + normalized count)
        genes = [c for c in cells.columns if c != "knockdown"]
        counts = np.expm1(cells[genes])  # back to normalized counts
        control = cells.knockdown == "none"
        ctrl = counts[control]
        print(f"{len(cells):,} cells, {len(genes)} genes, {control.sum():,} control cells")
        print("knockdown cells:", cells.knockdown.value_counts()[["TPX2", "NUF2", "RPS6", "RPL5"]].to_dict())
        print(f"gene pairs in the full screen of 622 genes: {math.comb(622, 2):,}")
        print()
        print(ctrl[["TPX2", "NUF2"]].describe().loc[["mean", "50%", "max"]].round(2))
        print(f"not detected in control cells: TPX2 {(ctrl.TPX2 == 0).mean():.0%}, NUF2 {(ctrl.NUF2 == 0).mean():.0%}")
        for g in ["TPX2", "NUF2"]:
            kd = counts.loc[cells.knockdown == g, g]
            print(f"{g}: 10th percentile in control cells {ctrl[g].quantile(0.1):.2f}; "
                  f"not detected in {(kd == 0).mean():.0%} of its knockdown cells")
        r = cells.loc[control, ["TPX2", "NUF2"]].corr().iloc[0, 1]
        print(f"r(TPX2, NUF2) in control cells = {r:.2f}")
    '''),

    md("""
        ## 3. The naive analysis: predict NUF2 from TPX2

        TPX2 and NUF2 are correlated in the control cells ($r = 0.27$), and TPX2 is not
        detected in 14% of them. Regress NUF2 on an indicator "TPX2 detected". The
        intercept is the mean NUF2 in the cells without TPX2; compare it with the mean
        over all control cells. (The workshop slide "Will Knocking Down TPX2 Lower
        NUF2?" quotes this −45%, computed from `data/k562_tpx2_nuf2.csv`, the same
        cells.) A plain
        linear regression on TPX2 is shown for comparison.
    """),
    code('''
        def pct(x):
            """A relative change as a whole-number percentage, e.g. -0.451 -> '-45%'."""
            value = round(100 * x)
            return f"{value:+d}%" if value else "0%"


        fit = smf.ols("NUF2 ~ I(TPX2 > 0)", data=ctrl).fit()
        seeing = fit.params["Intercept"] / ctrl.NUF2.mean() - 1
        print(f"NUF2 in control cells without TPX2: {pct(seeing)}")
        linear = smf.ols("NUF2 ~ TPX2", data=ctrl).fit()
        print(f"linear model at TPX2 = 0:           {pct(linear.params['Intercept'] / ctrl.NUF2.mean() - 1)}")
    '''),
    md("""
        Both models agree: a cell without TPX2 has 42–45% less NUF2. As a prediction
        about unperturbed cells this is correct. The tempting next step is the
        decision: knock down TPX2 to lower NUF2 by about 45%. That is a claim about
        *doing*, and the control cells were never set up to answer it.

        ## 4. The causal analysis

        ### Step 1: doing. What happens to NUF2 when TPX2 is knocked down?

        The experiment exists: 212 cells had TPX2 knocked down. Compare their mean
        NUF2 with the control cells. To judge noise, a Welch *t* statistic on the log
        scale (the difference in means in units of its standard error; |*t*| below
        about 2 is within noise).
    """),
    code('''
        def change(knocked_down, gene):
            """Relative change of `gene`'s mean normalized count in the cells where
            `knocked_down` was knocked down, vs. control; Welch t on the log scale."""
            kd = cells.knockdown == knocked_down
            rel = counts.loc[kd, gene].mean() / ctrl[gene].mean() - 1
            t = stats.ttest_ind(cells.loc[kd, gene], cells.loc[control, gene], equal_var=False).statistic
            return rel, t


        tpx2_kd = counts[cells.knockdown == "TPX2"]
        print(f"TPX2 knockdown cells: TPX2 {pct(change('TPX2', 'TPX2')[0])}, "
              f"not detected in {(tpx2_kd.TPX2 == 0).mean():.0%} of them")
        doing, t = change("TPX2", "NUF2")
        print(f"NUF2: seeing predicts {pct(seeing)}, doing gives {pct(doing)} (t = {t:.1f})")
    '''),
    md("""
        TPX2 is not detected in any of the 212 knockdown cells, yet NUF2 changes by
        −2% (*t* = −0.7): no detectable change, against the 45% drop that seeing
        predicted. Seeing and doing disagree.

        Perhaps the arrow points the other way, NUF2 → TPX2. The same comparison in
        reverse, with the 404 NUF2-knockdown cells:
    """),
    code('''
        fit = smf.ols("TPX2 ~ I(NUF2 > 0)", data=ctrl).fit()
        seeing_rev = fit.params["Intercept"] / ctrl.TPX2.mean() - 1
        doing_rev, t_rev = change("NUF2", "TPX2")
        print(f"TPX2: seeing predicts {pct(seeing_rev)}, doing gives {pct(doing_rev)} (t = {t_rev:.1f})")

        seedo = 100 * pd.DataFrame(
            {"seeing: control cells without the gene": [seeing, seeing_rev],
             "doing: knockdown cells": [doing, doing_rev]},
            index=["remove TPX2:\\nchange in NUF2", "remove NUF2:\\nchange in TPX2"])
        ax = seedo.plot.bar(rot=0, color=["#9a9a9a", "#148C3C"], width=0.7, figsize=(6, 3.4))
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%+.0f%%", padding=2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(ylabel="change (%)", ylim=(-55, 10))
        ax.spines[["top", "right"]].set_visible(False)
    '''),
    md("""
        Seeing predicts −20%; knocking NUF2 down changes TPX2 by +3% (*t* = −1.0, also
        within noise; the mean count and the mean log value do not even agree on the
        sign). Neither knockdown moves the other gene, although each gene predicts the
        other well in unperturbed cells.

        ### Step 2: three causal graphs that fit the correlation

        A correlation of 0.27 fits three graphs equally well: TPX2 → NUF2,
        NUF2 → TPX2, or a common cause U of both that nobody measured (a *latent*
        variable, TPX2 ← U → NUF2). In unperturbed cells all three predict that the
        genes are associated; observational data alone cannot choose.

        Knockdowns can. Add the knockdown to the graph as a new cause, a switch the
        experimenter flips, pointing into its target. The knockdown can change another
        gene only if an open path (an open *valve* at every node on it) leads from the
        switch to that gene, that is, if the two are *d-connected*. pgmpy's
        `is_dconnected` answers this for each graph:
    """),
    code('''
        def candidates(a, b):
            return {f"{a} → {b}": DAG([(a, b)]), f"{b} → {a}": DAG([(b, a)]),
                    "common cause": DAG([("U", a), ("U", b)], latents={"U"})}

        def knockdown_moves(graph, target, gene):
            g = graph.copy()
            g.add_edge(f"knock down {target}", target)  # the experimenter's switch
            return g.is_dconnected(f"knock down {target}", gene)

        def predictions(a, b):
            return pd.DataFrame({name: {"correlated": g.is_dconnected(a, b),
                                        f"{a} knockdown moves {b}": knockdown_moves(g, a, b),
                                        f"{b} knockdown moves {a}": knockdown_moves(g, b, a)}
                                 for name, g in candidates(a, b).items()}).T

        print(predictions("TPX2", "NUF2"))
        print(candidates("TPX2", "NUF2")["common cause"].to_admg().get_edges(data=True))
    '''),
    md("""
        All three graphs predict the correlation. Only the common cause predicts that
        neither knockdown moves the other gene, which is what Step 1 found. On the path
        knock down TPX2 → TPX2 ← U → NUF2, TPX2 is a *collider*: the valve is shut, so
        the switch cannot reach NUF2. (The last line is the third graph with U projected
        out: an *acyclic directed mixed graph*, ADMG, in which the bidirected edge `<>`
        stands for a hidden common cause.)

        A caution on what "no change" means: with 212 and 404 knockdown cells, an effect
        of a few percent could hide in the noise. What the data rule out is an effect of
        the size that seeing predicted (−45% and −20%).

        ### Step 3: what is the common cause?

        Cells go through a cycle: they grow (G1 phase), copy their DNA (S), then prepare
        for and carry out division (G2 and M). TPX2 and NUF2 are both mitosis genes,
        expressed mostly in G2/M. If the **cell-cycle phase** is the common cause, the
        control cells without TPX2 should be mostly cells outside G2/M: every other G2/M
        gene should be low in them as well, and genes unrelated to division should not.
        The extract has seven more G2/M marker genes (from the list of Tirosh et al.,
        *Science* 2016) and ten ribosomal-protein genes to compare:
    """),
    code('''
        g2m = ["CDK1", "NDC80", "SMC4", "TTK", "RANGAP1", "CKAP5", "CENPE"]  # other G2/M markers
        ribosomal = [g for g in genes if g.startswith(("RPS", "RPL"))]
        no_tpx2 = ctrl.TPX2 == 0
        diff = ctrl[no_tpx2].mean() / ctrl.mean() - 1
        print(f"control cells without TPX2 ({no_tpx2.sum():,}) vs all control cells:")
        print(f"  the 7 other G2/M genes:  {pct(diff[g2m].min())} to {pct(diff[g2m].max())}")
        print(f"  the 10 ribosomal genes:  {pct(diff[ribosomal].min())} to {pct(diff[ribosomal].max())}")
    '''),
    md("""
        Every other G2/M gene is 28–60% lower in the cells without TPX2; the ribosomal
        genes are not lower (0% to +7%). So a missing TPX2 marks a cell outside G2/M,
        and so does a low NUF2. The cell cycle is a well-known hidden confounder in
        single-cell data (Buettner et al., *Nat. Biotechnol.* 2015).

        The graph is a **fork**: TPX2 ← phase → NUF2. The fork is a *back door* from
        TPX2 to NUF2, and its valve is open, so the genes move together. Conditioning on
        the middle of a fork (comparing cells at the same phase) shuts the valve. No cell
        records its phase, but the seven other G2/M genes track it: their mean (log
        scale) is a **phase score**. pgmpy's `Pearsonr` conditional independence test
        reports the partial correlation (the score's linear effect removed from both
        genes) and a p-value:
    """),
    code('''
        fork = pd.DataFrame({"TPX2": cells.loc[control, "TPX2"], "NUF2": cells.loc[control, "NUF2"],
                             "phase_score": cells.loc[control, g2m].mean(axis=1)})
        test = Pearsonr(data=fork)
        for given in [[], ["phase_score"]]:
            independent = test(X="TPX2", Y="NUF2", Z=given, significance_level=0.01)
            print(f"given {given}: r = {test.statistic_:.2f}, p = {test.p_value_:.0e}, "
                  f"independent: {independent}")
    '''),
    md("""
        Given the phase score the correlation halves, from 0.27 to 0.13, but the test
        still rejects independence: with 10,691 cells even 0.13 is far from zero. Why
        only half? The graph says that conditioning on the *phase* shuts the valve. We
        conditioned on the *score*, a noisy measurement of the phase: a child of the
        phase, not the phase itself. pgmpy's $d$-separation shows the difference. Then,
        in the data: build the score from 1, 2, ..., 7 of the marker genes (averaging
        the partial correlation over every subset of that size).
    """),
    code('''
        proxy = DAG([("phase", "TPX2"), ("phase", "NUF2"), ("phase", "phase_score")], latents={"phase"})
        for z in ["phase", "phase_score"]:
            print(f"TPX2 ⟂ NUF2 | {z}: {not proxy.is_dconnected('TPX2', 'NUF2', observed=[z])}")

        partial = {0: fork[["TPX2", "NUF2"]].corr().iloc[0, 1]}  # 0 genes: no conditioning
        for k in range(1, len(g2m) + 1):
            values = []
            for subset in itertools.combinations(g2m, k):
                data = fork[["TPX2", "NUF2"]].assign(score=cells.loc[control, list(subset)].mean(axis=1))
                test = Pearsonr(data=data)
                test(X="TPX2", Y="NUF2", Z=["score"])
                values.append(test.statistic_)
            partial[k] = np.mean(values)
        print("partial correlation by genes in the score:", {k: round(float(v), 2) for k, v in partial.items()})
    '''),
    code('''
        fig, ax = plt.subplots(figsize=(5.5, 3))
        ax.plot(list(partial), list(partial.values()), marker="o", color="#555555", lw=2)
        for k in [0, 1, len(g2m)]:
            ax.annotate(f"{partial[k]:.2f}", (k, partial[k]), textcoords="offset points",
                        xytext=(0, 8), ha="center")
        ax.set(xlabel="G2/M marker genes in the phase score (0 = no conditioning)",
               ylabel="correlation of TPX2 and NUF2\\ngiven the score", ylim=(0, 0.32))
        ax.spines[["top", "right"]].set_visible(False)
    '''),
    md("""
        Conditioning on the phase would make the genes independent in this graph;
        conditioning on the score does not. In the data, averaging more marker genes
        gives a less noisy measure of the phase, and the valve shuts further: 0.27
        without conditioning, 0.23 with one marker gene, 0.13 with all seven. A
        confounder measured with error leaves part of the back door open, and the
        remainder acts like a hidden common cause. Whether a perfect measure of the phase
        would shut the valve completely, these data cannot say: the two genes may share
        other causes as well. For the decision, it does not matter: the knockdown
        already answered it, and the fork explains why seeing misled.

        ### Step 4: when there is an arrow, which way does it point?

        A second pair: **RPS6** and **RPL5**, ribosomal proteins of the small (40S) and
        the large (60S) ribosomal subunit. They are correlated in the control cells. A
        correlation is symmetric: it is the same whichever gene we call the cause.
        Knockdowns are not symmetric.
    """),
    code('''
        r = cells.loc[control, ["RPS6", "RPL5"]].corr().iloc[0, 1]
        print(f"r(RPS6, RPL5) in control cells = {r:.2f}")
        direction = {}
        for a, b in [("RPS6", "RPL5"), ("RPL5", "RPS6")]:
            rel, t = change(a, b)
            n = (cells.knockdown == a).sum()
            print(f"knock down {a} ({n} cells, {a} {pct(change(a, a)[0])}): {b} {pct(rel)} (t = {t:.1f})")
            direction[f"knock down {a}:\\nchange in {b}"] = rel

        ax = (100 * pd.Series(direction)).plot.bar(rot=0, color="#148C3C", width=0.5, figsize=(4.5, 3.2))
        ax.bar_label(ax.containers[0], labels=[pct(v) for v in direction.values()], padding=2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(ylabel="change (%)", ylim=(-35, 5))
        ax.spines[["top", "right"]].set_visible(False)
    '''),
    md("""
        Knocking down RPS6 (166 cells) lowers RPL5 by 28% (*t* = −14.8); knocking down
        RPL5 (140 cells) leaves RPS6 unchanged (0%, *t* = −0.8). The same three
        graphs, now for this pair, with what the data show added as the last row. A
        knockdown counts as moving a gene if |*t*| > 5, a strict cut (as in workshop
        notebook 04): silencing an essential gene can shift a cell's state broadly, and
        small side effects should not count as arrows. The last lines ask whether the
        effect is specific to RPL5: the median change of the other ribosomal genes after
        each knockdown.
    """),
    code('''
        def observed(a, b):
            """The same three questions, answered by the data."""
            test = Pearsonr(data=cells.loc[control, [a, b]])
            clear = lambda kd, gene: bool(abs(change(kd, gene)[1]) > 5)
            return {"correlated": not test(X=a, Y=b, Z=[], significance_level=0.01),
                    f"{a} knockdown moves {b}": clear(a, b), f"{b} knockdown moves {a}": clear(b, a)}


        table = predictions("RPS6", "RPL5")
        table.loc["observed in the data"] = observed("RPS6", "RPL5")
        print(table.to_string())
        print()
        for a in ["RPS6", "RPL5"]:
            others = [g for g in ribosomal if g != a]
            moved = pd.Series({g: change(a, g)[0] for g in others})
            print(f"knock down {a}: median change of the other {len(others)} ribosomal genes {pct(moved.median())}")
    '''),
    md("""
        Only RPS6 → RPL5 matches. Two limits on that conclusion. First, the knockdowns
        do not rule out a common cause *in addition* to the arrow; the correlation may
        mix both. Second, the arrow is a **total effect**: lowering RPS6 lowers RPL5,
        through whatever path, not necessarily directly. The RPS6 knockdown lowers the
        other ribosomal genes by a median of −29%, the RPL5 knockdown by −7%. The
        effect on RPL5 looks like part of a broad response of the ribosomal genes to
        losing RPS6, rather than a dedicated RPS6 → RPL5 regulator. The knockdowns say
        *that* RPS6 affects RPL5, not *how*.

        ### Step 5: can the graph be learned from the control cells?

        Drawing candidate graphs pair by pair does not scale to 622 genes. **Causal
        discovery** learns a graph from data. The PC algorithm (workshop notebook 04)
        starts from a complete graph, removes every edge whose endpoints are independent
        given some set of other genes (using CI tests like the one above), then orients
        the edges that the pattern of independences allows. Run it on the four genes,
        using the control cells only:
    """),
    code('''
        four = ["TPX2", "NUF2", "RPS6", "RPL5"]
        pc = PC(ci_test="pearsonr", significance_level=0.01, return_type="pdag", show_progress=False)
        learned = pc.fit(cells.loc[control, four]).causal_graph_
        print("directed:  ", sorted(learned.directed_edges))
        print("undirected:", sorted(learned.undirected_edges))
        print(cells.loc[control, four].corr().round(2))
    '''),
    md("""
        PC keeps three edges: TPX2 – NUF2, RPS6 – RPL5, and an unexpected RPL5 – TPX2
        (a weak correlation, −0.09, but 10,691 cells detect it). It orients none: PC
        found no collider among these four genes, and without one the control cells
        cannot tell the directions apart. Now check each edge against all twelve knockdown comparisons
        (rows: the gene knocked down; columns: the gene measured):
    """),
    code('''
        effects = pd.DataFrame({kd: {g: "{} (t = {:.1f})".format(pct(change(kd, g)[0]), change(kd, g)[1])
                                     for g in four if g != kd} for kd in four}).T
        print(effects[four].fillna("--"))

        # PC's edges, oriented by the knockdowns, TPX2 - NUF2 replaced by the hidden phase U
        explained = DAG([("RPS6", "RPL5"), ("RPL5", "TPX2"), ("U", "TPX2"), ("U", "NUF2")], latents={"U"})
        for kd in four:
            predicted = [g for g in four if g != kd and knockdown_moves(explained, kd, g)]
            clear = [g for g in four if g != kd and abs(change(kd, g)[1]) > 5]
            print(f"knock down {kd}: predicted to move {predicted}, clearly moved {clear}")
    '''),
    md("""
        The knockdowns settle each of PC's edges:

        - **TPX2 – NUF2**: neither knockdown detectably moves the other gene. As in
          Step 2, an effect of a few percent could hide in the noise; what the
          knockdowns rule out is an arrow of the size seeing predicted. The edge is
          explained by the hidden cell-cycle phase. PC assumes that every common
          cause is measured, so it can only draw a hidden cause as an edge.
        - **RPS6 – RPL5**: oriented by the knockdowns, RPS6 → RPL5 (Step 4).
        - **RPL5 – TPX2**: knocking down RPL5 lowers TPX2 by 38% (*t* = −6.4); knocking
          down TPX2 leaves RPL5 within noise (+2%, *t* = −0.6). So RPL5 → TPX2, again
          as a total effect. Its sign
          is the opposite of the correlation (−0.09): the association mixes this effect
          with other paths, which only the knockdown separates.

        The resulting graph, RPS6 → RPL5 → TPX2 ← U → NUF2, predicts exactly the clear
        changes that the knockdowns show, including the 32% drop of TPX2 after the RPS6
        knockdown (via RPL5, or by another path: the knockdowns cannot tell). It is
        consistent with the experiments, not proven by them; other graphs fit as well
        (an additional direct arrow RPS6 → TPX2, for example). One comparison falls
        between the clear changes and the nulls: the NUF2 knockdown lowers RPS6 by 4%
        (*t* = −3.1), a small effect below the cut that the graph does not explain.
    """),
    md("""
        ## 5. Take-home

        - **Seeing is not doing.** In unperturbed cells, a cell without TPX2 has 45%
          less NUF2; knocking TPX2 down changes NUF2 by −2%. The decision "target TPX2
          to lower NUF2" would have failed.
        - **Observational data fit several causal graphs; interventions choose.** For
          TPX2 and NUF2 the knockdowns point to a common cause, the cell-cycle phase. For
          RPS6 and RPL5 they give a direction (RPS6 → RPL5) that the symmetric
          correlation cannot.
        - **A noisy proxy shuts a back door only partly.** Conditioning on a phase score
          lowers the correlation from 0.27 to 0.13, not to zero.
        - **Discovery proposes, experiments decide.** PC on control cells finds the
          skeleton but no directions, and it turns the hidden common cause into an edge.
          Workshop notebook 04 goes further: PC on all 19 genes, a check of the learned
          network against every knockdown, and knockdowns added to discovery as extra
          variables.

        Sources: Replogle et al., *Cell* 2022 (Perturb-seq data); Chevalley et al.,
        *Commun. Biol.* 2025 (CausalBench); Tirosh et al., *Science* 2016 (G2/M marker
        genes); Buettner et al., *Nat. Biotechnol.* 2015 (the cell cycle as a hidden
        confounder in single-cell data).
    """),
]
