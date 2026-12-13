"""Notebook 02 (sections 3 and 4, Answering "What If?" with Causal Graphs).

In the order of the slides (reworked 2026-12-11 around what a graph can do): the claims
of the income graph; the Whickham tables written into pgmpy, the tables as a simulator
(from the slide), seeing versus doing (from the slide), graph surgery with pgmpy, which
answers Example 1; why adjusting for age was right (a back door) and restricting to
small babies wrong (a collider, simulated and in the 1991 births); d-separation on the
income graph; the TPX2-NUF2 fork measured through a proxy, and Fisher's hidden gene.
"""
from _cells import code, exercise, md, slide

TITLE = 'Answering "What If?" with Causal Graphs'
ABOUT = """
A causal graph is a model of how the data were generated. In the order of the slides,
this notebook lists the claims of the income graph, gives each arrow of the smoking
graph (the Whickham survey) its strength with one table per node, runs the tables as a
program, and intervenes, in the program and with pgmpy's do-operator: that answers
Example 1. Then it shows why adjusting for age was right and restricting to small
babies wrong (a back door and a collider), reads paths with $d$-separation, and ends
with common causes measured badly (genes) or not at all (Fisher's gene). Live in the
session (about 8 minutes): sections 1, 5 and 8; section 5 needs sections 2-4 run first.
The rest is take-home (about 30 minutes).
"""
SLIDE_SECTIONS = ["3_", "4_"]

CELLS = [
    code('''
        import numpy as np
        import pandas as pd
        from pgmpy.base import DAG
        from pgmpy.ci_tests import Pearsonr
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork
    '''),

    md("""
        ## 1. Every missing arrow is a claim *(live, 1 min)*

        A causal graph is a DAG: one node per variable, and an arrow wherever a
        variable listens to another. In pgmpy a `DAG` is the list of its edges. The
        (illustrative) income graph from the slides has 10 pairs of variables and 7
        arrows. An arrow only says an effect *may* exist; each of the 3 missing arrows
        claims an independence. pgmpy lists them (section 8 shows how it reads them
        off the graph; notebook 03 tests them against the census):
    """),
    code('''
        income = DAG([("Age", "Education"), ("Age", "Income"),
                      ("Education", "Occupation"), ("Education", "Income"),
                      ("Sex", "Occupation"), ("Sex", "Income"),
                      ("Occupation", "Income")])
        print(income.get_independencies())
    '''),

    md("""
        ## 2. Quantifying the arrows: one table per node *(take-home; run sections 2-3 before section 5)*

        Section 1 used only the shape of a graph. Each arrow also has a
        strength: one table per node, its distribution given its parents. These are
        the tables of the smoking graph from the slides (Age $\\rightarrow$ Smoking,
        Age $\\rightarrow$ Death, Smoking $\\rightarrow$ Death), from the 1,314 women of
        the Whickham survey (Appleton et al., *The American Statistician* 1996): for
        example 533 of the 1,072 women under 65 smoked, so
        $P(S{=}1 \\mid \\text{under 65}) = .497$. Here we write them into pgmpy by
        hand; notebook 05 learns them from the data. A `TabularCPD` has one column per
        combination of the parents' states.
    """),
    code('''
        ages = {"age": ["18-64", "65+"]}
        p_age = TabularCPD("age", 2, [[0.816], [0.184]], state_names=ages)
        p_smoker = TabularCPD("smoker", 2, [[0.503, 0.798],     # smoker = 0, by age
                                            [0.497, 0.202]],    # smoker = 1
                              evidence=["age"], evidence_card=[2],
                              state_names={"smoker": [0, 1], **ages})
        p_died = TabularCPD("died", 2, [[0.879, 0.818, 0.145, 0.143],    # died = 0
                                        [0.121, 0.182, 0.855, 0.857]],   # died = 1
                            evidence=["age", "smoker"], evidence_card=[2, 2],
                            state_names={"died": [0, 1], "smoker": [0, 1], **ages})

        whickham = DiscreteBayesianNetwork(
            [("age", "smoker"), ("age", "died"), ("smoker", "died")])
        whickham.add_cpds(p_age, p_smoker, p_died)
        for node in ["age", "smoker", "died"]:
            print(whickham.get_cpds(node).to_dataframe(), end="\\n\\n")
    '''),
    exercise(
        """Multiply the three tables to get $P(A{=}\\text{18-64}, S{=}1, D{=}1)$
        (a smoker under 65 who died) and compare it with the share of such women in
        the data (97 of 1,314). Use `whickham.get_cpds(node).get_value(**state)`.""",
        '''
        cpd = {node: whickham.get_cpds(node) for node in ["age", "smoker", "died"]}
        print(f"share in the data: {97 / 1314:.4f}")
        # Exercise: P(18-64) * P(smoker | 18-64) * P(died | 18-64, smoker)
        ''',
        '''
        cpd = {node: whickham.get_cpds(node) for node in ["age", "smoker", "died"]}
        print(f"share in the data: {97 / 1314:.4f}")
        product = (cpd["age"].get_value(age="18-64")
                   * cpd["smoker"].get_value(smoker=1, age="18-64")
                   * cpd["died"].get_value(died=1, age="18-64", smoker=1))
        print(f"product of tables: {product:.4f}")
        ''',
        """Both are 0.0738: the three tables hold everything in the joint
        distribution, $P(A, S, D) = P(A)\\, P(S \\mid A)\\, P(D \\mid A, S)$ (the causal
        Markov condition). With all three arrows present on three binary nodes, that
        saves nothing (7 numbers either way); with many variables and few parents each,
        the tables are far smaller than the joint table."""),

    md("""
        ## 3. A causal graph is a simulator *(take-home; run before section 5)*

        The graph with its tables is a recipe: one line per node, parents first, with
        the probabilities of the tables above. The formula for `died` reproduces the
        four death rates of the last table. The code is the slide's:
    """),
    slide("3_", "A Causal Graph Is a Simulator"),
    md("""
        Simpson's paradox comes back: smokers die less often overall (0.24 vs 0.31),
        although they die more often under 65 and as often at 65 and over. Nothing in
        the code is paradoxical: the smokers were mostly the younger women.
    """),

    md("""
        ## 4. Seeing filters, doing rewrites *(take-home)*

        *Seeing* keeps the rows of the smokers. *Doing* replaces the smoking line, so
        everyone smokes, and reruns the rest unchanged (the code on the slide):
    """),
    slide("3_", "Seeing Filters, Doing Rewrites"),
    exercise(
        """Intervene the other way: nobody smokes. Does smoking raise or lower the
        death rate under intervention, and by how much?""",
        '''
        smoke_do = np.full(n, True)  # <- nobody smokes instead
        died_do = coin(0.121 + 0.734*old + 0.061*smoke_do - 0.059*old*smoke_do)
        print(f"doing:  {died_do.mean():.2f}")
        ''',
        '''
        smoke_do = np.full(n, False)  # do(S = no)
        died_do = coin(0.121 + 0.734*old + 0.061*smoke_do - 0.059*old*smoke_do)
        print(f"doing:  {died_do.mean():.2f}")
        ''',
        """$P(D \\mid do(\\text{no})) \\approx 0.26$ against $P(D \\mid do(\\text{yes}))
        \\approx 0.31$: smoking adds about 5 points. Seeing said the opposite (smokers
        0.24, non-smokers 0.31), because the women who *did* smoke were mostly under
        65, while under the intervention the age mix is the population's."""),

    md("""
        ## 5. An intervention is graph surgery *(live, 3 min)*

        Setting smoking ourselves cuts every arrow into it; the ages and the body's
        response stay as they were. `DAG.do` performs the surgery on the graph, and
        `CausalInference` answers do-queries from the tables of section 2 (run
        sections 2-3 first):
    """),
    code('''
        print("observed:  ", sorted(whickham.edges()))
        print("do(smoker):", sorted(whickham.do(["smoker"]).edges()))
        doing = CausalInference(whickham).query(
            ["died"], do={"smoker": 1}, show_progress=False)
        print(f"P(died = 1 | do(smoker = 1)) = {doing.get_value(died=1):.3f}")
    '''),
    exercise(
        """Example 1's what-if: how much does smoking change the death rate? Ask
        pgmpy what happens if nobody smokes, and take the difference.""",
        '''
        inference = CausalInference(whickham)
        everyone = inference.query(["died"], do={"smoker": 1}, show_progress=False).get_value(died=1)
        nobody = 0  # <- the same query with smoker = 0
        print(f"everyone smokes: {everyone:.3f}, nobody: {nobody:.3f}, difference {everyone - nobody:+.3f}")
        ''',
        '''
        inference = CausalInference(whickham)
        everyone = inference.query(["died"], do={"smoker": 1}, show_progress=False).get_value(died=1)
        nobody = inference.query(["died"], do={"smoker": 0}, show_progress=False).get_value(died=1)
        print(f"everyone smokes: {everyone:.3f}, nobody: {nobody:.3f}, difference {everyone - nobody:+.3f}")
        ''',
        """0.306 against 0.256: smoking adds 5.0 points of deaths (notebook 01's
        additive regression gave +5.4 because it weights the +6.1 under-65 gap more
        heavily than the population share). The model of notebook 01
        said smokers die 7.5 points *less* often. That is Example 1 answered: the same
        tables, but the graph said which one to cut (the habits of each generation,
        $P(S \\mid A)$) and which to keep."""),
    exercise(
        """*(take-home)* Compute the same number by hand with the truncated factorization: drop the
        table for smoking and average $P(D{=}1 \\mid A, S{=}s)$ over $P(A)$. Do it for
        $s = 1$ and $s = 0$.""",
        '''
        for s in [1, 0]:
            by_hand = 0  # <- sum over a of P(a) * P(died = 1 | a, smoker = s); use p_age, p_died
            print(f"do(smoker = {s}), by hand: {by_hand:.3f}")
        ''',
        '''
        for s in [1, 0]:
            by_hand = sum(p_age.get_value(age=a) * p_died.get_value(died=1, age=a, smoker=s)
                          for a in ["18-64", "65+"])
            print(f"do(smoker = {s}), by hand: {by_hand:.3f}")
        ''',
        """$0.816 \\times 0.182 + 0.184 \\times 0.857 = 0.306$ and
        $0.816 \\times 0.121 + 0.184 \\times 0.855 = 0.256$: the simulator's 0.31 and
        0.26 of section 4, without sampling noise. The intervention keeps the
        population's mix of ages and the body's response; only the habits of each
        generation, $P(S \\mid A)$, are gone."""),
    md("""
        A randomized trial does the same surgery with a coin: the coin becomes the
        only parent of smoking.
    """),
    exercise(
        """*(take-home)* The paradox comes from age: half of the women under 65 smoked, a fifth of
        those 65 and over. Make smoking ignore age (a coin decides) and rerun the
        rest of the simulator. Does smoking still look protective?""",
        '''
        smoke_rct = coin(np.where(old, 0.202, 0.497))  # <- make smoking ignore age
        died_rct = coin(0.121 + 0.734*old + 0.061*smoke_rct - 0.059*old*smoke_rct)
        print(f"smokers:     {died_rct[smoke_rct].mean():.2f}")
        print(f"non-smokers: {died_rct[~smoke_rct].mean():.2f}")
        ''',
        '''
        smoke_rct = coin(0.5)  # a coin decides, whatever the age
        died_rct = coin(0.121 + 0.734*old + 0.061*smoke_rct - 0.059*old*smoke_rct)
        print(f"smokers:     {died_rct[smoke_rct].mean():.2f}")
        print(f"non-smokers: {died_rct[~smoke_rct].mean():.2f}")
        ''',
        """Now the smokers die more often (0.31 vs 0.26), the do-numbers above, as
        they do under 65 (and, barely, at 65 and over). Changing one line of the
        program, the mechanism for Smoking, removed the paradox: with a coin, both
        groups have the same mix of ages. Comparing the two arms of a trial answers
        the doing question directly."""),

    md("""
        ## 6. Example 1: why adjusting for age was right *(take-home)*

        Association flows along paths, and every node in the middle of a path is a
        valve. In a chain (Smoking $\\rightarrow$ Tar $\\rightarrow$ Cancer) and in a
        fork, conditioning on the middle shuts the valve.

        Two paths connect smoking and death: the causal path Smoking $\\rightarrow$
        Death, and Smoking $\\leftarrow$ Age $\\rightarrow$ Death, a fork through age,
        open. A *back-door path* starts with an arrow into the treatment. Seeing
        measures everything that flows along both paths; doing cuts the arrow into
        smoking and keeps only the causal one. pgmpy answers both from the same tables:
        `VariableElimination` conditions (seeing), `CausalInference` intervenes
        (doing).
    """),
    code('''
        seeing, doing = VariableElimination(whickham), CausalInference(whickham)
        see = {s: seeing.query(["died"], evidence={"smoker": s},
                               show_progress=False).get_value(died=1) for s in [1, 0]}
        do = {s: doing.query(["died"], do={"smoker": s},
                             show_progress=False).get_value(died=1) for s in [1, 0]}
        for label, p in [("seeing:", see), ("doing:", do)]:
            print(f"{label:<8} smokers {p[1]:.2f}, non-smokers {p[0]:.2f}, "
                  f"difference {p[1] - p[0]:+.3f}")
    '''),
    md("""
        Seeing makes smoking look protective; doing says it adds 5 points. The back
        door can also be shut without intervening: compare smokers with non-smokers
        within each age group (the table for `died` in section 2) and average the two
        differences with the population's age shares. That is the sum of section 5,
        so observational data give the doing answer. Which variables shut every back
        door, in any graph, is the topic of notebook 06. (The whole Whickham analysis:
        appendix notebook 02.)
    """),

    md("""
        ## 7. Example 2: why restricting to small babies was wrong *(take-home)*

        A collider valve works the other way round: shut on its own, opened by
        conditioning. Build one from scratch: smoking and birth defects are
        independent here, and both make a low birth weight more likely.
    """),
    exercise(
        """Compare the defect rate of smokers' and non-smokers' babies, first among
        all babies, then among low-weight babies only.""",
        '''
        rng = np.random.default_rng(1)
        n = 1_000_000
        smoker = rng.random(n) < 0.20
        defect = rng.random(n) < 0.02                           # independent of smoking
        low = rng.random(n) < 0.05 + 0.10*smoker + 0.30*defect  # collider

        print(f"all babies:  {defect[smoker].mean():.3f} vs {defect[~smoker].mean():.3f}")
        # Exercise: the same comparison among low-weight babies
        ''',
        '''
        rng = np.random.default_rng(1)
        n = 1_000_000
        smoker = rng.random(n) < 0.20
        defect = rng.random(n) < 0.02                           # independent of smoking
        low = rng.random(n) < 0.05 + 0.10*smoker + 0.30*defect  # collider

        print(f"all babies:  {defect[smoker].mean():.3f} vs {defect[~smoker].mean():.3f}")
        print(f"low weight:  {defect[smoker & low].mean():.3f} vs {defect[~smoker & low].mean():.3f}")
        ''',
        """Overall the rates are equal (2%). Among low-weight babies, smokers' babies
        have half the defect rate (about 6% vs 12%): a small baby needs a reason, and
        if the mother smoked, smoking already explains it. Nothing causal changed;
        selecting on the collider created the association."""),
    md("""
        The same pattern in the real births of 1991 (NCHS; counts by smoking, low birth
        weight and any of 22 recorded congenital anomalies), non-smokers first. The
        full birth-weight paradox: appendix notebook 04.
    """),
    code('''
        bd = pd.read_csv("../data/birth_defects_1991.csv")


        def defects_per_1000(rows):
            rate = rows.groupby("smoker").apply(
                lambda g: 1000 * g.n[g.defect == 1].sum() / g.n.sum(), include_groups=False)
            return f"{rate[0]:.1f} vs {rate[1]:.1f} (ratio {rate[1] / rate[0]:.2f})"


        print(f"{bd.n.sum():,} births")
        print("all babies:", defects_per_1000(bd))
        print("low weight:", defects_per_1000(bd[bd.low_weight == 1]))
    '''),

    md("""
        ## 8. Reading the income graph *(live, 4 min)*

        The three valves give one rule, *$d$-separation*. A path is blocked by a set
        $Z$ if it has a chain or fork whose middle is in $Z$, or a collider with
        neither it nor its descendants in $Z$. $X$ and $Y$ are $d$-separated by $Z$ if
        every path between them is blocked; then $X \\perp Y \\mid Z$ in every
        distribution that factorizes over the graph. Reading it needs no data and no
        numbers. `income.is_dconnected(a, b, observed=z)` asks the opposite: is some
        path still open?
    """),
    exercise(
        """For each pair below, first write down whether association can flow
        between the two (an open path, given the conditioning set), then check with
        `income.is_dconnected(a, b, observed=z)`.""",
        '''
        queries = [("Age", "Occupation", []),
                   ("Sex", "Education", []),
                   ("Sex", "Education", ["Occupation"]),
                   ("Age", "Occupation", ["Education"])]
        # Exercise: your guess first, then check each query
        ''',
        '''
        queries = [("Age", "Occupation", []),
                   ("Sex", "Education", []),
                   ("Sex", "Education", ["Occupation"]),
                   ("Age", "Occupation", ["Education"])]
        for a, b, z in queries:
            print(f"{a} - {b} | {z}: d-connected = {income.is_dconnected(a, b, observed=z)}")
        ''',
        """Age and Occupation: connected through the chain via Education (open
        valve). Sex and Education: every path runs into a collider (Occupation or
        Income), so they are $d$-separated. Conditioning on Occupation opens that
        collider and connects them: "controlling for Occupation" in a study of
        Education $\\rightarrow$ Income opens the path Education $\\rightarrow$
        Occupation $\\leftarrow$ Sex $\\rightarrow$ Income, and shuts the causal path
        through Occupation (both valves flip). Conditioning on Education shuts the
        chain from Age to Occupation. The two $d$-separations are two of the
        three claims listed in section 1."""),

    md("""
        ## 9. Example 4: a proxy cannot shut the back door *(take-home)*

        TPX2 and NUF2 are correlated in unperturbed K562 cells, yet knocking either one
        down leaves the other unchanged (notebook 01; the full story in appendix
        notebook 07). Both are mitosis genes: the cell-cycle phase drives both, a fork
        like age in section 6.
        The phase is not measured, but seven other mitosis (G2/M) marker genes in the
        data track it (Tirosh et al., *Science* 2016). Their average is a cell-cycle
        score. A partial-correlation test from `pgmpy.ci_tests`, first without
        conditioning:
    """),
    code('''
        cells = pd.read_csv("../data/k562_genes.csv")
        control = cells[cells.knockdown == "none"]
        g2m = ["CDK1", "NDC80", "SMC4", "TTK", "RANGAP1", "CKAP5", "CENPE"]
        genes = pd.DataFrame({"TPX2": control.TPX2, "NUF2": control.NUF2,
                              "cell_cycle": control[g2m].mean(axis=1)})  # numeric columns only
        print(f"{len(genes):,} control cells")
        test = Pearsonr(data=genes)
        independent = test(X="TPX2", Y="NUF2", Z=[])
        print(f"independent: {independent}, r = {test.statistic_:.2f}, p = {test.p_value_:.1e}")
    '''),
    exercise(
        "Condition on the cell-cycle score. What happens to the correlation?",
        '''
        independent = test(X="TPX2", Y="NUF2", Z=[])  # <- condition on the cell-cycle score
        print(f"independent: {independent}, r = {test.statistic_:.2f}, p = {test.p_value_:.1e}")
        ''',
        '''
        independent = test(X="TPX2", Y="NUF2", Z=["cell_cycle"])
        print(f"independent: {independent}, r = {test.statistic_:.2f}, p = {test.p_value_:.1e}")
        ''',
        """Given the score the partial correlation halves, from 0.27 to 0.13:
        lower, not zero, and with 10,691 cells even 0.13 is far from independent. We
        conditioned on the score, not on the phase: the score is an effect of the
        phase, off the path TPX2 ← phase → NUF2, so the back door stays open, only
        weaker. The part of the phase the score misses (and any other shared cause)
        still flows. Notebook 03 tests every
        independence a graph implies in this way."""),

    md("""
        ## 10. Hidden common causes *(take-home)*

        Fisher's objection (1958), as a simulation. Add a variable nobody recorded: a
        gene that makes smoking more likely and death more likely. In this world
        smoking itself does **nothing**: there is no arrow Smoking $\\rightarrow$
        Death. Ages and smoking rates are those of the Whickham women.
    """),
    code('''
        rng = np.random.default_rng(3)
        old = coin(0.18)
        gene = coin(0.30)                                                # never recorded
        smoke = coin(np.where(old, 0.21, 0.50) * np.where(gene, 1.6, 0.74))
        died = coin(0.10 + 0.73*old + 0.15*gene)                         # no smoking term


        def death_rate_if(s):
            """Death rate if we set smoking to `s` for everyone."""
            return coin(0.10 + 0.73*old + 0.15*gene + 0*s).mean()


        print(f"smoking: {smoke[~old].mean():.2f} under 65, {smoke[old].mean():.2f} at 65+")
        print(f"seeing (smoker - non-smoker): {died[smoke].mean() - died[~smoke].mean():+.3f}")
        print(f"doing  (smoker - non-smoker): "
              f"{death_rate_if(np.full(n, True)) - death_rate_if(np.full(n, False)):+.3f}")
    '''),
    exercise(
        """Adjust for age, the variable we do have: compare smokers with non-smokers
        within each age group, and average the two differences weighted by how common
        each group is. Does it recover the doing effect?""",
        '''
        strata = {"under 65": ~old, "65+": old}
        # Exercise: sum over groups of P(group) * (death | smoker, group - death | non-smoker, group)
        ''',
        '''
        strata = {"under 65": ~old, "65+": old}
        adjusted = sum(g.mean() * (died[smoke & g].mean() - died[~smoke & g].mean())
                       for g in strata.values())
        print(f"adjusted for age (smoker - non-smoker): {adjusted:+.3f}")
        ''',
        """Adjusting for age gives about $+0.05$, the doing difference of the real
        Whickham tables (section 6), although here smoking does nothing (the doing
        difference is zero up to simulation noise). Within each age group the smokers
        carry the gene more often. The back door Smoking $\\leftarrow$ Gene
        $\\rightarrow$ Death stays open, and no analysis of the recorded variables can
        shut it: the recorded data cannot tell this world from one where smoking
        kills. That was Fisher's point. How strong such a hidden cause would have to
        be is the sensitivity analysis of notebook 06."""),

    md("""
        ## Take-home

        A causal graph is a program that generates the data, one table per node. Its
        missing arrows are claims, read off with $d$-separation: chains and forks are
        blocked by conditioning, colliders are opened by it. An intervention replaces
        one mechanism and keeps the rest. Seeing and doing differ when a back door is
        open; comparing within levels of the common cause shuts it, but only if that
        cause was recorded.
    """),
]
