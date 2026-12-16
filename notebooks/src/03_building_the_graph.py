"""Notebook 03 (sections 5 and 6: the opening of Part 1, Building the Causal Model).

Merges the old notebooks 05 (Meet the Data) and 06 (Building and Checking the Graph).
Sections 1-3 serve the slide "Before the Hands-On: Meet the Data"
(sections/5_three_questions.tex): the three datasets, one descriptive question each.
They are not run live, but participants run them before section 4 (they load its data).
Sections 4-7 follow sections/6_building_the_graph.tex and its hands-on slide "Hands-On:
Building and Checking Graphs": the income graph by hand (code from the slide), its
missing arrows as d-separation claims and one CI test ("Missing Arrows Are Testable",
with the get_independencies() cell of old notebook 03), all implied independences with
effect sizes ("Checking a Graph Against Data"), and the marketing graph with Fisher's C.
"""
from _cells import code, exercise, md, slide

TITLE = "Meeting the Data and Building the Graph"
ABOUT = """
Three questions, three datasets. **Marketing:** did an email bring customers to
the website (Hillstrom, a randomized experiment)? **Biology:** if a gene is silenced, which
other genes respond (K562 knockdown cells)? **Society:** does education raise
income (UCI Adult census extract)? Part 1 of the workshop builds a causal model for
them, starting with the graph.

Sections 1-3 meet the data, one descriptive question per dataset: not run live,
about 10 minutes, but run them before section 4. Sections 4-7 draw the income and marketing graphs by hand and test the
independences they imply: the live hands-on, about 20 minutes, with two exercises marked
*live*. In the session, run all cells of sections 1-3 first (they load the data), then
start at section 4. Learning graphs from data is notebook 04.
"""
SLIDE_SECTIONS = ["5_", "6_"]

CELLS = [
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd

        from pgmpy.base import DAG
        from pgmpy.ci_tests import PillaiTrace
        from pgmpy.datasets import load_dataset
        from pgmpy.metrics import FisherC, ImpliedCIs
    '''),

    md("""
        ## 1. Marketing: the Hillstrom email experiment *(run before section 4)*

        64,000 customers who bought in the last year were randomly split into three
        groups of about 21,300: a men's merchandise email, a women's merchandise
        email, or no email (K. Hillstrom, MineThatData challenge, 2008). Over the
        next two weeks we see whether they visited the website (`visit`), bought
        (`conversion`) and how much they spent (`spend`). Everything else was
        recorded *before* the emails went out.
    """),
    code('''
        mkt = pd.read_csv("../data/hillstrom.csv")
        mkt["email"] = (mkt.segment != "No E-Mail").astype(int)  # 1 = got either email
        print(mkt.shape)
        print(mkt.segment.value_counts().to_string())
        print(mkt.head(3).T.to_string())
    '''),
    md("""
        Because the emails were assigned by lot, customers with and without an email
        should look alike *before* the email. A quick balance check on three
        pre-treatment variables:
    """),
    code('''
        print(mkt.groupby("email")[["history", "recency", "newbie"]].mean().round(2).to_string())
    '''),
    exercise(
        """Compare the visit and purchase rates of customers with
        and without an email. Because of randomization, the difference is the
        causal effect of the email.""",
        '''
        rates = mkt.groupby("email")[["visit"]].mean()  # <- add "conversion"
        print(rates.round(4).to_string())
        ''',
        '''
        rates = mkt.groupby("email")[["visit", "conversion"]].mean()
        print(rates.round(4).to_string())
        print(f"effect on visits: {rates.visit[1] - rates.visit[0]:+.1%} points, "
              f"on purchases: {rates.conversion[1] - rates.conversion[0]:+.2%} points")
        ''',
        """An email raises the visit rate from 10.6% to 16.7% (+6.1 points) and the
        purchase rate from 0.57% to 1.07% (+0.5 points). The groups were balanced
        before the email (mean spend last year \\$241 vs. \\$243), so these differences
        are causal effects. This is the ground truth that notebook 06 tries to recover
        from a deliberately biased subsample."""),
    exercise(
        """*(optional)* Split the effect by email type: does the men's or the
        women's email work better?""",
        '''
        print(mkt.groupby("email")[["visit", "conversion", "spend"]].mean().round(4).to_string())
        # <- group by `segment` instead
        ''',
        '''
        print(mkt.groupby("segment")[["visit", "conversion", "spend"]].mean().round(4).to_string())
        ''',
        """The men's email works best: 18.3% visits, 1.25% purchases and \\$1.42
        average spend, against 15.1%, 0.88% and \\$1.08 for the women's email and
        10.6%, 0.57% and \\$0.65 without an email."""),

    md("""
        ## 2. Biology: knockdown cells *(run before section 4)*

        Single K562 leukemia cells from a Perturb-seq screen (Replogle et al., *Cell*
        2022, as packaged by CausalBench, Chevalley et al. 2025). In each cell, one
        gene was silenced with CRISPR interference, or none (control cells). Values
        are log(1 + normalized count). This extract keeps 19 genes in two groups:
        9 cell-cycle genes active in the G2/M phase, and 10 ribosomal-protein genes.
        (Appendix notebook 07 follows two of them, TPX2 and NUF2, through their
        knockdowns.)
    """),
    code('''
        cells = pd.read_csv("../data/k562_genes.csv")
        genes = [c for c in cells.columns if c != "knockdown"]
        control = cells[cells.knockdown == "none"]
        print(f"{len(cells):,} cells, {len(genes)} genes; {len(control):,} control cells; "
              "knockdown cells per gene:")
        print(cells.knockdown.value_counts().drop("none").to_string())
    '''),
    exercise(
        """Knockdown vs. control cells: compare the expression of TPX2 in
        TPX2-knockdown cells with control cells, as a percentage change of the mean
        normalized count. Then do the same for one more gene. (CausalBench kept only
        knockdown cells whose target fell, so this checks the data rather than
        finding anything.)""",
        '''
        def change(gene, knocked_down):
            """% change of `gene`'s mean normalized count when `knocked_down` is silenced."""
            kd = cells[cells.knockdown == knocked_down][gene]
            return 100 * (np.expm1(kd).mean() / np.expm1(control[gene]).mean() - 1)

        print(f"TPX2 in TPX2-knockdown cells: {change('TPX2', 'TPX2'):+.0f}%")
        # <- try another gene, e.g. RPS6
        ''',
        '''
        def change(gene, knocked_down):
            """% change of `gene`'s mean normalized count when `knocked_down` is silenced."""
            kd = cells[cells.knockdown == knocked_down][gene]
            return 100 * (np.expm1(kd).mean() / np.expm1(control[gene]).mean() - 1)

        print(f"TPX2 in TPX2-knockdown cells: {change('TPX2', 'TPX2'):+.0f}%")
        tpx2 = cells[cells.knockdown == "TPX2"].TPX2
        print(f"TPX2 detected in {(tpx2 > 0).sum()} of {len(tpx2)} TPX2-knockdown cells, "
              f"in {(control.TPX2 > 0).mean():.0%} of control cells")
        print(f"RPS6 in RPS6-knockdown cells: {change('RPS6', 'RPS6'):+.0f}%")
        own = pd.Series({g: change(g, g) for g in genes})
        print(f"median over all 19 genes: {own.median():+.0f}%")
        ''',
        """As constructed, each knockdown silences its target: TPX2 is not detected in any of the 212
        TPX2-knockdown cells (−100%; it is detected in 86% of control cells), and
        RPS6 drops by 95%. The median over the 19 genes is −95%. Partly by
        construction: CausalBench keeps cells in which the target fell at or below the
        10th percentile of control cells. The knockdowns are interventions on single
        genes; the other 18 genes show what responds."""),

    md("""
        ## 3. Society: the Adult census extract *(run before section 4)*

        32,561 adults from the 1994 US Current Population Survey (Becker and Kohavi,
        UCI Machine Learning Repository, 1996), loaded through pgmpy. It records
        demographics, education, occupation and whether income exceeded \\$50K.
        Nobody was assigned an education, so there is no experiment to check against.
        The dataset ships with expert knowledge: sex, race and country of birth come
        first in time.
    """),
    code('''
        adult = load_dataset("adult")
        print(adult.data.shape)
        print(adult.expert_knowledge)
    '''),
    md("""
        The rest of the workshop uses a numeric version with the names of the deck's
        income graph. `Education` is the education level `educ-num`, from 1 (preschool)
        to 16 (doctorate); 9 = high-school graduate, 13 = bachelor's degree.
        `Occupation` keeps all 15 categories (`unknown` = not recorded).
    """),
    code('''
        a = adult.data
        income = pd.DataFrame({
            "Age": a["age"],
            "Sex": (a["sex"] == "Female").astype(int),               # 1 = female
            "Race": (a["race"] == "White").astype(int),              # 1 = white
            "Native": (a["nat-count"] == "United-States").astype(int),  # 1 = US (583 missing -> 0)
            "Education": a["educ-num"],                              # 1 (preschool) to 16 (doctorate)
            "Married": (a["mar-stat"] == "Married-civ-spouse").astype(int),
            "Occupation": a["occup"].astype("string").fillna("unknown"),  # 1,843 not recorded
            "Hours": a["hrs-wk"],                                    # hours worked per week
            "Income": (a["Income"] == ">50K").astype(int),           # 1 = income > $50K
        })
        print(income.describe().round(2).T[["mean", "min", "max"]].to_string())
        print(f"Occupation: {income.Occupation.nunique()} categories")
    '''),
    exercise(
        """What share of people earn more than \\$50K at each
        education level? Is the comparison causal?""",
        '''
        share = income.groupby("Sex").Income.mean()  # <- group by "Education"
        print(share.round(3).to_string())
        ''',
        '''
        share = income.groupby("Education").Income.mean()
        print(share.round(3).to_string())
        print(f"high-school graduates (9): {share[9]:.0%}; bachelor (13): {share[13]:.0%}; doctorate (16): {share[16]:.0%}")
        fig, ax = plt.subplots(figsize=(6.0, 2.6))
        ax.plot(share.index, share, "o-", color="#2563EB", lw=2)
        ax.set(xticks=[1, 4, 9, 13, 16], xticklabels=["1", "4", "HS 9", "BA 13", "16"],
               xlabel="Education level", ylabel="P(Income > $50K)", title="Observed share earning > $50K (not causal)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        ''',
        """The share rises from 0% (preschool) and 16% for high-school graduates
        (level 9) to 41% with a bachelor's degree (13) and 74% with a doctorate
        (16). It is not a causal effect: people who studied longer differ
        in age, background and ability, and nothing was randomized. Separating the
        effect from these differences is what the rest of the workshop is about."""),

    md("""
        ## 4. By hand: the income graph

        *The live hands-on starts here. Run all cells above first: sections 1-3 load
        the data.*

        A causal model is a graph plus parameters fitted from data (notebook 05). The
        graph can be drawn by hand from domain knowledge, learned from data by causal
        discovery, or both combined (notebook 04). By hand works with a handful of
        variables and a clear time order: age and sex are settled at birth, education at
        school, occupation at work, income last. An arrow can only point forward in time,
        so the time order sets each arrow's direction; which arrows exist is knowledge.
        The illustrative income graph, with the code from the slide:
    """),
    slide("6_", "By Hand: Encoding Domain Knowledge"),

    md("""
        ## 5. Missing arrows are testable

        Drawing an arrow is cheap: it says an effect *may* exist. Leaving one out is a
        claim, and $d$-separation turns each such claim into an independence. The
        smallest case, with three variables: Graph 1 has all three arrows, Graph 2
        drops Age $\\rightarrow$ Occupation.
    """),
    code('''
        graph1 = DAG([("Age", "Education"), ("Education", "Occupation"), ("Age", "Occupation")])
        graph2 = DAG([("Age", "Education"), ("Education", "Occupation")])
        for name, g in [("Graph 1", graph1), ("Graph 2", graph2)]:
            print(f"{name} implies: {g.get_independencies().get_assertions()}")
    '''),
    md("""
        Graph 1 implies nothing, so no data can contradict it. Graph 2 claims that age
        and occupation are independent among people with the same education. The
        income graph leaves out three arrows, so it makes three claims: age and sex are
        unrelated, sex does not affect education, and age affects occupation only
        through education.
    """),
    code('''
        print(income_graph.get_independencies())
    '''),
    md("""
        Each claim is a statement about data, so a conditional independence (CI) test
        can check it. `Occupation` has 15 categories, so we use a test for mixed data:
        Pillai's trace (Ankan and Textor, AAAI 2023), from `pgmpy.ci_tests`. Called
        with `X`, `Y` and the conditioning set `Z`, it returns `True` if the data are
        compatible with the independence at the 5% level. Checking one of the three claims:
    """),
    code('''
        inc = income[list(income_graph.nodes())].astype({"Occupation": "category"})
        pillai = PillaiTrace(data=inc)
        independent = pillai(X="Age", Y="Occupation", Z=["Education"])
        print(f"Age ⟂ Occupation | Education: independent = {independent}, p = {pillai.p_value_:.3f}")
    '''),
    md("""
        Rejected: the graph is wrong somewhere. Had the test passed, the graph would
        survive but not be proven: another graph may imply the same independences, a
        hidden common cause between adjacent nodes leaves all implied independences
        unchanged, or the test may lack power (or miss nonlinear dependence). A test
        can reject a graph, never prove it.
    """),

    md("""
        ## 6. Checking the income graph against data

        `ImpliedCIs` finds a minimal basis of conditional independences implied by the
        graph (one per missing arrow; other implied independences follow from them) and
        tests each with the chosen CI test:
    """),
    code('''
        income_tests = ImpliedCIs(ci_test="pillai", show_progress=False).evaluate(
            X=inc, causal_graph=income_graph)
        print(income_tests.round(4).to_string())
    '''),
    md("""
        All three claims are rejected. With 32,561 people, even negligible
        dependences are significant, so look at the *size* of each dependence too:
        every pgmpy CI test stores an effect size after it runs (here partial $\\eta^2$:
        how strong the dependence is, not a causal effect).
    """),
    code('''
        for u, v, z in income_tests[["u", "v", "cond_vars"]].itertuples(index=False):
            pillai(X=u, Y=v, Z=z)
            print(f"{u} ⟂ {v} | {z}: p = {pillai.p_value_:.3f}, effect size = {pillai.effect_size_:.4f}")
    '''),
    exercise(
        """*(live, 5 min)* Which failure points to a missing arrow? Add it and test
        again. What could explain the other two?""",
        '''
        revised = income_graph.copy()
        # <- add the arrow: revised.add_edge("...", "...")
        print(ImpliedCIs(ci_test="pillai", show_progress=False)
              .evaluate(X=inc, causal_graph=revised).round(4).to_string())
        ''',
        '''
        revised = income_graph.copy()
        revised.add_edge("Age", "Occupation")  # experience: older workers hold different jobs
        print(ImpliedCIs(ci_test="pillai", show_progress=False)
              .evaluate(X=inc, causal_graph=revised).round(4).to_string())
        print(income.groupby("Sex")[["Age", "Education"]].mean().round(3).to_string())
        ''',
        """The largest effect (0.028) is age on occupation given education: people
        move into other jobs with experience, so `Age → Occupation` belongs in the
        graph. Age and sex are not a missing arrow. Women in the data are younger
        (36.9 vs. 39.4 years), yet sex does not cause age: the extract keeps only
        adults who worked (hours > 0) and had some income (the extraction conditions
        in the UCI documentation), and in 1994 fewer older women were in paid work.
        Selecting on a common *effect* of age and sex, a collider, most likely creates
        the dependence. Women's and men's mean education levels differ by 0.07 (10.036
        vs. 10.103; effect size 0.0002): tiny on average because `Education` is coded
        numerically here, so Pillai's trace tests only the difference in means. We keep
        the graph for now and revisit it: notebook 05 treats `Education` as 16 discrete
        levels, and its simulation check exposes where the sex difference hides (the
        highest education levels) and adds `Sex → Education`."""),

    md("""
        ## 7. By hand: the marketing graph

        The same steps for the email experiment. Time order does most of the work.
        Purchase history, recency and whether the customer is new were recorded
        *before* the email; the email was assigned by lot, so no arrow points into it;
        a purchase needs a website visit first. All variables are numeric, so a fast
        partial-correlation test (`pearsonr`) gives a linear approximation (4 of the 6
        variables are binary and `conversion` is always 0 when `visit = 0`, so treat
        borderline p-values with care); past spending is skewed, so it enters as its
        logarithm.
    """),
    code('''
        mkt["log_history"] = np.log(mkt.history)
        marketing = DAG([
            ("newbie", "recency"), ("newbie", "log_history"), ("recency", "log_history"),
            ("newbie", "visit"), ("recency", "visit"), ("log_history", "visit"),
            ("email", "visit"),       # the effect we care about
            ("visit", "conversion"),  # buying requires a visit
        ])
        m = mkt[list(marketing.nodes())]
        marketing_tests = ImpliedCIs(ci_test="pearsonr", show_progress=False).evaluate(
            X=m, causal_graph=marketing)
        print(marketing_tests.round(3).to_string())
    '''),
    md("""
        Each row is one missing arrow, turned into a conditional independence by
        $d$-separation and tested on the 64,000 customers. A small p-value means the
        data contradict that missing arrow. The randomization claims (email
        independent of history, recency and newbie) all pass.
    """),
    exercise(
        """*(live, 5 min)* One implied independence fails at the 5% level. Add the
        arrow it points to, then compare the whole graph before and after with
        Fisher's C test (a global p-value combining Shipley's d-separation basis of
        implied independences).""",
        '''
        fixed = marketing.copy()
        # <- add the missing arrow: fixed.add_edge("...", "...")
        for name, g in [("hand-drawn", marketing), ("fixed", fixed)]:
            p = FisherC(ci_test="pearsonr", show_progress=False).evaluate(X=m, causal_graph=g)
            print(f"{name}: Fisher's C p = {p:.3f}")
        ''',
        '''
        fixed = marketing.copy()
        fixed.add_edge("log_history", "conversion")
        for name, g in [("hand-drawn", marketing), ("fixed", fixed)]:
            p = FisherC(ci_test="pearsonr", show_progress=False).evaluate(X=m, causal_graph=g)
            print(f"{name}: Fisher's C p = {p:.3f}")
        print(ImpliedCIs(ci_test="pearsonr", show_progress=False)
              .evaluate(X=m, causal_graph=fixed).round(3).to_string())
        ''',
        """The weakest test is `log_history ⟂ conversion | visit` (p = 0.011; borderline
        among 7 tests—it would not clear a Bonferroni cutoff of 0.05/7 = 0.007, and
        Fisher's C over Shipley's parent-union basis gives p = 0.070, which does not
        reject at 5%). Note that `FisherC` uses parent-union conditioning sets (so the
        basis p-values are independent under the null), rather than directly pooling
        the 7 minimal-separator p-values printed by `ImpliedCIs` above. Still, domain
        knowledge agrees: among customers who visited, big past spenders buy more
        often. Adding `log_history → conversion` raises Fisher's C from p = 0.070 to
        p = 0.36 (on the same data, so treat the post-edit jump cautiously), and every
        remaining implied independence passes.
        Note what passing does *not* show: a graph can pass every test and still be
        wrong, because Markov-equivalent graphs imply the same independences (and
        hidden confounders between linked nodes change none of them)."""),

    md("""
        ## Take-home

        | | Marketing | Biology | Society |
        |---|---|---|---|
        | Data | 64,000 customers | 15,204 cells, 19 genes | 32,561 adults |
        | Intervention | email (randomized) | gene knockdown | education (chosen) |
        | Ground truth | the experiment | the knockdowns | none |

        * Two datasets contain their own answer key; we use them to check methods that
          we then have to trust on the third.
        * A hand-drawn graph is a set of testable claims: by $d$-separation each missing
          arrow implies an independence, and a failed CI test points to a missing arrow
          (or to how the data were selected).
        * A test can reject a graph, never prove it: Markov-equivalent graphs imply the
          same independences.
        * Next: learning the graph from data when no one can draw it (notebook 04), then
          its parameters, which make it a simulator (notebook 05).
    """),
]
