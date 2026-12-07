"""Notebook 03 (section 3, Causal Graphs): what a graph is and what it says about data.

d-separation queries on the income graph, a CI test of the TPX2-NUF2 fork,
colliders by simulation and in the 1991 births, the probability tables with pgmpy,
the simulator (from the slide), and (take-home) a faithfulness violation.
"""
from _cells import code, exercise, md, slide

TITLE = "Causal Graphs"
ABOUT = """
A causal graph is a model of how the data were generated. This notebook reads
independencies off the income graph, tests them in data, quantifies the arrows of
the kidney-stone graph with probability tables fitted by pgmpy, and runs the
tables as a program. About 20 minutes in all; exercise 1 (reading independencies
off the income graph) is the live part, the rest are take-home.
"""
SLIDE_SECTIONS = ["3_"]

CELLS = [
    code('''
        import numpy as np
        import pandas as pd
        from pgmpy.base import DAG
        from pgmpy.ci_tests import Pearsonr
        from pgmpy.inference import VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork
    '''),

    md("""
        ## 1. Reading independencies off a graph

        The (illustrative) income graph from the slides. Every missing arrow claims an
        independence; pgmpy lists them with $d$-separation.
    """),
    code('''
        income = DAG([("Age", "Education"), ("Age", "Income"),
                      ("Education", "Occupation"), ("Education", "Income"),
                      ("Sex", "Occupation"), ("Sex", "Income"),
                      ("Occupation", "Income")])
        print(income.get_independencies())
    '''),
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
        collider and connects them. Conditioning on Education shuts the chain from
        Age to Occupation. The three independencies listed above are exactly the
        three missing arrows."""),

    md("""
        ## 2. Forks: conditioning on a common cause

        TPX2 and NUF2 are correlated in unperturbed K562 cells, yet knocking either one
        down leaves the other unchanged (notebook 02). Both are mitosis genes: the
        cell-cycle phase drives both, a fork. The phase is not measured, but seven other
        mitosis (G2/M) marker genes in the data track it (Tirosh et al., *Science*
        2016). Their average is a cell-cycle score. A partial-correlation test from
        `pgmpy.ci_tests`, without conditioning:
    """),
    code('''
        cells = pd.read_csv("../data/k562_genes.csv")
        control = cells[cells.knockdown == "none"]
        g2m = ["CDK1", "NDC80", "SMC4", "TTK", "RANGAP1", "CKAP5", "CENPE"]
        genes = pd.DataFrame({"TPX2": control.TPX2, "NUF2": control.NUF2,
                              "cell_cycle": control[g2m].mean(axis=1)})  # numeric columns only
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
        conditioning on the middle of a fork shuts the valve. It does not shut
        completely, and with 10,691 cells even 0.13 is far from independent. The score
        measures the phase imperfectly, and the genes may share other causes; the part
        of the common cause we did not capture still flows. Testing every
        independence a graph implies is the topic of the Building and Checking
        block."""),

    md("""
        ## 3. Colliders: conditioning creates association

        Build a collider from scratch: smoking and birth defects are independent
        here, and both make a low birth weight more likely.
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
        The same pattern in 2.84 million real births (NCHS 1991; counts by smoking,
        low birth weight and any of 22 recorded congenital anomalies):
    """),
    code('''
        bd = pd.read_csv("../data/birth_defects_1991.csv")


        def defects_per_1000(rows):
            rate = rows.groupby("smoker").apply(
                lambda g: 1000 * g.n[g.defect == 1].sum() / g.n.sum())
            return f"{rate[0]:.1f} vs {rate[1]:.1f} (ratio {rate[1] / rate[0]:.2f})"


        print("all babies:", defects_per_1000(bd))
        print("low weight:", defects_per_1000(bd[bd.low_weight == 1]))
    '''),

    md("""
        ## 4. Quantifying the arrows: one table per node

        The sections above used only the shape of a graph. Each arrow also has a
        strength: one table per node, its distribution given its parents. pgmpy
        estimates the tables from the patients (one row per patient, rebuilt from the
        counts) and multiplies them back together when we ask a question.
    """),
    code('''
        k = pd.read_csv("../data/kidney_stones.csv")  # counts by treatment, size, success
        patients = k.loc[k.index.repeat(k.n)].drop(columns="n").reset_index(drop=True)

        kidney = DiscreteBayesianNetwork(
            [("size", "treatment"), ("size", "success"), ("treatment", "success")])
        kidney.fit(patients)
        print(kidney.get_cpds("size"))  # no parents: one probability per state
        for node in ["treatment", "success"]:
            print(kidney.get_cpds(node).to_dataframe().round(2), end="\\n\\n")
    '''),
    exercise(
        """Multiply the three tables to get $P(S{=}\\text{small}, T{=}\\text{A},
        R{=}1)$ and compare it with the share of such patients in the data (81 of
        700). Use `kidney.get_cpds(node).get_value(**state)`.""",
        '''
        cpd = {node: kidney.get_cpds(node) for node in ["size", "treatment", "success"]}
        print(f"share in the data: {81 / 700:.4f}")
        # Exercise: P(small) * P(A | small) * P(success | small, A)
        ''',
        '''
        cpd = {node: kidney.get_cpds(node) for node in ["size", "treatment", "success"]}
        print(f"share in the data: {81 / 700:.4f}")
        product = (cpd["size"].get_value(size="small")
                   * cpd["treatment"].get_value(treatment="A", size="small")
                   * cpd["success"].get_value(success=1, size="small", treatment="A"))
        print(f"product of tables: {product:.4f}")
        ''',
        """Both are 0.1157: the three tables hold everything in the joint
        distribution. With three nodes that saves nothing (7 numbers either way); with
        622 genes and at most three parents each it is about 5,000 numbers instead
        of $10^{187}$."""),
    md("""
        With the tables, pgmpy answers observational questions. *Seeing*: the
        recovery rate among patients who got A (the same 0.78 as in the data):
    """),
    code('''
        seeing = VariableElimination(kidney).query(
            ["success"], evidence={"treatment": "A"}, show_progress=False)
        print(f"P(success = 1 | treatment = A) = {seeing.get_value(success=1):.2f}")
    '''),

    md("""
        ## 5. The tables as a simulator

        Stone size $\\rightarrow$ Treatment, Stone size $\\rightarrow$ Recovery,
        Treatment $\\rightarrow$ Recovery. One line per node, parents first, with the
        probabilities of the tables above (700 patients; Charig et al., *BMJ*
        1986). The code is the slide's:
    """),
    slide("3_", "A Causal Graph Is a Simulator"),
    exercise(
        """The paradox comes from the doctor's rule: A for 77% of large stones but
        24% of small ones. Make the doctor ignore the stone (a coin decides) and
        rerun the rest. Which treatment looks better now?""",
        '''
        A = coin(np.where(small, 0.24, 0.77))  # <- make the doctor ignore the stone
        rec = coin(0.69 + 0.18*small + 0.04*A + 0.02*small*A)
        print(f"P(R | got A) = {rec[A].mean():.2f}")
        print(f"P(R | got B) = {rec[~A].mean():.2f}")
        ''',
        '''
        A = coin(0.5)  # a coin decides, whatever the stone
        rec = coin(0.69 + 0.18*small + 0.04*A + 0.02*small*A)
        print(f"P(R | got A) = {rec[A].mean():.2f}")
        print(f"P(R | got B) = {rec[~A].mean():.2f}")
        ''',
        """A now looks better (0.83 vs 0.78), as it is for each stone size. Changing
        one line of the program, the mechanism for Treatment, removed the paradox:
        with a coin, both groups have the same mix of stones. This is what a
        randomized trial does, and what the next section calls an intervention."""),

    md("""
        ## 6. Take-home: when the data hide an arrow (faithfulness)

        The pill raises the risk of thrombosis directly, and lowers it by preventing
        pregnancy, which itself raises the risk (G. Hesslow, *Philosophy of Science*
        1976). The numbers below are made up so that the two paths cancel.
    """),
    exercise(
        """Is pill use associated with thrombosis overall? And among women who are
        not pregnant?""",
        '''
        rng = np.random.default_rng(2)
        n = 2_000_000
        pill = rng.random(n) < 0.5
        pregnant = rng.random(n) < 0.40 - 0.35*pill                 # the pill prevents pregnancy
        thrombosis = rng.random(n) < 0.010 + 0.014*pill + 0.040*pregnant

        print(f"overall: {thrombosis[pill].mean():.4f} vs {thrombosis[~pill].mean():.4f}")
        # Exercise: the same comparison among women who are not pregnant
        ''',
        '''
        rng = np.random.default_rng(2)
        n = 2_000_000
        pill = rng.random(n) < 0.5
        pregnant = rng.random(n) < 0.40 - 0.35*pill                 # the pill prevents pregnancy
        thrombosis = rng.random(n) < 0.010 + 0.014*pill + 0.040*pregnant

        print(f"overall: {thrombosis[pill].mean():.4f} vs {thrombosis[~pill].mean():.4f}")
        print(f"not pregnant: {thrombosis[pill & ~pregnant].mean():.4f} "
              f"vs {thrombosis[~pill & ~pregnant].mean():.4f}")
        ''',
        """Overall the risks are equal (about 0.026): the direct effect (+0.014) and the
        effect through pregnancy ($-0.35 \\times 0.04 = -0.014$) cancel. Among
        non-pregnant women the pill more than doubles the risk (0.024 vs 0.010).
        *Faithfulness* assumes such exact cancellations do not happen; causal
        discovery relies on it."""),

    md("""
        ## Take-home

        A causal graph is a program that generates the data. Its missing arrows
        imply independencies that can be read off with $d$-separation and tested in
        data; chains and forks are blocked by conditioning, colliders are opened by
        it.
    """),
]
