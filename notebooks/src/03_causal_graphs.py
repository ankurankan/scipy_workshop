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
the smoking graph (the Whickham survey) with probability tables fitted by pgmpy,
and runs the tables as a program. About 20 minutes in all; exercise 1 (reading independencies
off the income graph) is the live part, the rest are take-home.
"""
SLIDE_SECTIONS = ["3_"]

CELLS = [
    code('''
        import numpy as np
        import pandas as pd
        from pgmpy.base import DAG
        from pgmpy.ci_tests import Pearsonr
        from pgmpy.inference import CausalInference, VariableElimination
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
        The same pattern in 2.87 million real births (NCHS 1991; counts by smoking,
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
        estimates the tables from the 1,314 Whickham women (one row per woman, rebuilt
        from the counts) and multiplies them back together when we ask a question.
    """),
    code('''
        w = pd.read_csv("../data/whickham.csv")  # counts by smoker, age group, died
        women = w.loc[w.index.repeat(w.n)].drop(columns="n").reset_index(drop=True)

        whickham = DiscreteBayesianNetwork(
            [("age", "smoker"), ("age", "died"), ("smoker", "died")])
        whickham.fit(women)
        print(whickham.get_cpds("age"))  # no parents: one probability per state
        for node in ["smoker", "died"]:
            print(whickham.get_cpds(node).to_dataframe().round(2), end="\\n\\n")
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
        distribution. With three nodes that saves nothing (7 numbers either way); with
        622 genes and at most three parents each it is about 5,000 numbers instead
        of $10^{187}$."""),
    md("""
        With the tables, pgmpy answers observational questions. *Seeing*: the death
        rate among the women who smoked (the same 0.24 as in the data):
    """),
    code('''
        seeing = VariableElimination(whickham).query(
            ["died"], evidence={"smoker": 1}, show_progress=False)
        print(f"P(died = 1 | smoker = 1) = {seeing.get_value(died=1):.2f}")
    '''),
    md("""
        **Two graphs, one table** (the second slide on the ladder of causation).
        Reverse the arrow between age and smoking. Every pair of variables is still
        joined, so this graph fits the data just as well. Ask both graphs a rung-2
        question: if every woman smoked, what share would die?
    """),
    code('''
        reversed_graph = DiscreteBayesianNetwork(
            [("smoker", "age"), ("age", "died"), ("smoker", "died")])
        reversed_graph.fit(women)
        for name, model in [("age -> smoker", whickham), ("smoker -> age", reversed_graph)]:
            q = CausalInference(model).query(["died"], do={"smoker": 1}, show_progress=False)
            print(f"{name}: P(died | do(smoker = 1)) = {q.get_value(died=1):.3f}")
        joints = [VariableElimination(m).query(["age", "smoker", "died"], show_progress=False)
                  for m in (whickham, reversed_graph)]
        print(f"largest difference in P(age, smoker, died): "
              f"{abs(joints[0].values - joints[1].values).max():.3f}")
    '''),
    md("""
        The same joint distribution, two answers: 0.31 if age decides who smokes,
        0.24 if smoking decided age. The data cannot choose between the graphs;
        knowledge can, since smoking does not change a woman's age.
    """),

    md("""
        ## 5. The tables as a simulator

        Age $\\rightarrow$ Smoking, Age $\\rightarrow$ Death, Smoking $\\rightarrow$
        Death. One line per node, parents first, with the probabilities of the tables
        above, to three decimals (1,314 women; Appleton et al., *The American
        Statistician* 1996). The code is the slide's:
    """),
    slide("3_", "A Causal Graph Is a Simulator"),
    exercise(
        """The paradox comes from age: half of the women under 65 smoked, a fifth of
        those 65 and over. Make smoking ignore age (a coin decides) and rerun the
        rest. Does smoking still look protective?""",
        '''
        smoke = coin(np.where(old, 0.202, 0.497))  # <- make smoking ignore age
        died = coin(0.121 + 0.734*old + 0.061*smoke - 0.059*old*smoke)
        print(f"smokers:     {died[smoke].mean():.2f}")
        print(f"non-smokers: {died[~smoke].mean():.2f}")
        ''',
        '''
        smoke = coin(0.5)  # a coin decides, whatever the age
        died = coin(0.121 + 0.734*old + 0.061*smoke - 0.059*old*smoke)
        print(f"smokers:     {died[smoke].mean():.2f}")
        print(f"non-smokers: {died[~smoke].mean():.2f}")
        ''',
        """Now the smokers die more often (0.31 vs 0.26), as they do under 65 (and,
        barely, at 65 and over).
        Changing one line of the program, the mechanism for Smoking, removed the
        paradox: with a coin, both groups have the same mix of ages. This is what a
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
