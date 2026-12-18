"""Notebook 03 (sections 5 and 6: the opening of Part 1, Building the Causal Model).

Merges the old notebooks 05 (Meet the Data) and 06 (Building and Checking the Graph).
Sections 1-3: the three datasets, one descriptive question each (their preview slide,
"Before the Hands-On: Meet the Data", was cut on 2026-12-17). Participants run them at the
start of the first hands-on: they load the data of section 4.
Sections 4-7 follow sections/6_building_the_graph.tex and its hands-on slide "Hands-On:
Building and Checking Graphs": the income graph by hand (code from the slide), its
missing arrows as d-separation claims and one CI test ("Missing Arrows Are Testable",
with the get_independencies() cell of old notebook 03), all implied independences with
effect sizes ("Checking a Graph Against Data"), and the marketing graph with Fisher's C.
2026-12-17: paper details, session markers and the take-home removed; plotting code in
plot(...) cells; the notebook ends with a summary.
2026-12-18: the marketing slide ("Marketing: The Weakest Claim Points to an Arrow") was
cut; section 7 stays as at-home material. p-values print as "< 0.001" rather than 0.
"""
from _cells import code, md, plot, slide, worked

TITLE = "Meeting the Data and Building the Graph"
ABOUT = """
Three questions, three datasets. **Marketing:** did an email bring customers to
the website (Hillstrom, a randomized experiment)? **Biology:** if a gene is silenced, which
other genes respond (K562 knockdown cells)? **Society:** does education raise
income (UCI Adult census extract)? Part 1 of the workshop builds a causal model for
them, starting with the graph.

Sections 1-3 meet the data, one descriptive question per dataset. Sections 4-7 draw
the income and marketing graphs by hand and test the independences they imply. To start
at section 4, run all cells of sections 1-3 first: they load the data. Learning graphs
from data is notebook 04.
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


        def p_text(p):
            """A p-value as text: '< 0.001' instead of a rounded 0."""
            return "< 0.001" if p < 0.001 else f"{p:.3f}"
    '''),

    md("""
        ## 1. Marketing: the Hillstrom email experiment

        64,000 customers who bought in the last year were randomly split into three
        groups of about 21,300: a men's merchandise email, a women's merchandise
        email, or no email. Over the next two weeks we see whether they visited the
        website (`visit`), bought (`conversion`) and how much they spent (`spend`).
        Everything else was recorded *before* the emails went out.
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
    worked(
        """Compare the visit and purchase rates of customers with
        and without an email. Because of randomization, the difference is the
        causal effect of the email.""",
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
    worked(
        """*(optional)* Split the effect by email type: does the men's or the
        women's email work better?""",
        '''
        print(mkt.groupby("segment")[["visit", "conversion", "spend"]].mean().round(4).to_string())
        ''',
        """The men's email works best: 18.3% visits, 1.25% purchases and \\$1.42
        average spend, against 15.1%, 0.88% and \\$1.08 for the women's email and
        10.6%, 0.57% and \\$0.65 without an email."""),

    md("""
        ## 2. Biology: knockdown cells

        Single K562 leukemia cells from a Perturb-seq screen. In each cell, one gene
        was silenced with CRISPR interference, or none (control cells). Values are
        log(1 + normalized count). This extract keeps 19 genes in two groups: 9
        cell-cycle genes and 10 ribosomal-protein genes.
        (`../appendix/07_gene_knockdowns.ipynb` follows two of them, TPX2 and NUF2,
        through their knockdowns.)
    """),
    code('''
        cells = pd.read_csv("../data/k562_genes.csv")
        genes = [c for c in cells.columns if c != "knockdown"]
        control = cells[cells.knockdown == "none"]
        print(f"{len(cells):,} cells, {len(genes)} genes; {len(control):,} control cells; "
              "knockdown cells per gene:")
        print(cells.knockdown.value_counts().drop("none").to_string())
    '''),
    worked(
        """Knockdown vs. control cells: compare the expression of TPX2 in
        TPX2-knockdown cells with control cells, as a percentage change of the mean
        normalized count. Then do the same for one more gene. (The extract keeps only
        knockdown cells whose target fell, so this checks the data rather than
        finding anything.)""",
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
        """Each knockdown silences its target: TPX2 is not detected in any of the 212
        TPX2-knockdown cells (−100%; it is detected in 86% of control cells), and
        RPS6 drops by 95%. The median over the 19 genes is −95%. The knockdowns are
        interventions on single genes; the other 18 genes show what responds."""),

    md("""
        ## 3. Society: the Adult census extract

        32,561 adults from the 1994 US Current Population Survey, loaded through
        pgmpy. It records demographics, education, occupation and whether income
        exceeded \\$50K.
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
    worked(
        """What share of people earn more than \\$50K at each
        education level? Is the comparison causal?""",
        '''
        share = income.groupby("Education").Income.mean()
        print(share.round(3).to_string())
        print(f"high-school graduates (9): {share[9]:.0%}; bachelor (13): {share[13]:.0%}; doctorate (16): {share[16]:.0%}")
        ''',
        """The share rises from 0% (preschool) and 16% for high-school graduates
        (level 9) to 41% with a bachelor's degree (13) and 74% with a doctorate
        (16). It is not a causal effect: people who studied longer differ
        in age, background and ability, and nothing was randomized. Separating the
        effect from these differences is what the rest of the workshop is about."""),
    plot('''
        # Plot: share earning more than $50K at each education level
        fig, ax = plt.subplots(figsize=(6.0, 2.6))
        ax.plot(share.index, share, "o-", color="#2563EB", lw=2)
        ax.set(xticks=[1, 4, 9, 13, 16], xticklabels=["1", "4", "HS 9", "BA 13", "16"],
               xlabel="Education level", ylabel="P(Income > $50K)", title="Observed share earning > $50K (not causal)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
    '''),

    md("""
        ## 4. By hand: the income graph

        *Run all cells above first: sections 1-3 load the data.*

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
        Pillai's trace, from `pgmpy.ci_tests`. Called
        with `X`, `Y` and the conditioning set `Z`, it returns `True` if the data are
        compatible with the independence at the 5% level. Checking one of the three claims:
    """),
    code('''
        inc = income[list(income_graph.nodes())].astype({"Occupation": "category"})
        pillai = PillaiTrace(data=inc)
        independent = pillai(X="Age", Y="Occupation", Z=["Education"])
        print(f"Age ⟂ Occupation | Education: independent = {independent}, p {p_text(pillai.p_value_)}")
    '''),
    md("""
        Rejected: the data contradict this claim, under the test's assumptions. That
        does not yet say what is wrong. One rejection can be chance (more so when
        many claims are tested), and a real dependence can have several explanations:
        a missing arrow, a hidden common cause, or the way the data were selected.
        Had the test passed, the graph would survive but not be proven: another graph
        may imply the same independences, some hidden common causes leave the implied
        independences unchanged, or the test may lack power (or miss nonlinear
        dependence). A test can challenge a graph, never prove it.
    """),

    md("""
        ## 6. Checking the income graph against data

        `ImpliedCIs` selects one conditional independence per missing arrow, implied
        by the graph (a set of checks, not every independence the graph implies), and
        tests each with the chosen CI test:
    """),
    code('''
        income_tests = ImpliedCIs(ci_test="pillai", show_progress=False).evaluate(
            X=inc, causal_graph=income_graph)
        print(income_tests.assign(**{"p-value": income_tests["p-value"].map(p_text)}).to_string())
    '''),
    md("""
        All three claims are rejected at 5%. Two cautions before reading them. Three
        tests at once call for a multiple-testing view: at a Bonferroni cutoff of
        0.05/3 = 0.017, the education–sex claim (p = 0.027) would survive. And with
        32,561 people even negligible dependences are significant, so look at the
        *size* of each dependence too: every pgmpy CI test stores an effect size
        after it runs (here partial $\\eta^2$: how strong the dependence is, not a
        causal effect).
    """),
    code('''
        for u, v, z in income_tests[["u", "v", "cond_vars"]].itertuples(index=False):
            pillai(X=u, Y=v, Z=z)
            print(f"{u} ⟂ {v} | {z}: p {p_text(pillai.p_value_)}, effect size = {pillai.effect_size_:.4f}")
    '''),
    worked(
        """Which failure points to a missing arrow? Add it and test
        again. What could explain the other two?""",
        '''
        revised = income_graph.copy()
        revised.add_edge("Age", "Occupation")  # experience: older workers hold different jobs
        revised_tests = ImpliedCIs(ci_test="pillai", show_progress=False).evaluate(
            X=inc, causal_graph=revised)
        print(revised_tests.assign(**{"p-value": revised_tests["p-value"].map(p_text)}).to_string())
        print(income.groupby("Sex")[["Age", "Education"]].mean().round(3).to_string())
        ''',
        """The largest dependence (0.028) is age with occupation given education. Its
        size says which claim to examine first; domain knowledge supplies the arrow:
        people move into other jobs with experience, so we add `Age → Occupation`.
        Age and sex are not a missing arrow. Women in the data are younger (36.9 vs.
        39.4 years), yet sex does not cause age. One plausible explanation is
        selection: the extract keeps only adults who worked (hours > 0) and had some
        income, and in 1994 fewer older women were in paid work. Selecting on a
        common *effect* of age and sex, a collider, can create such a dependence; the
        data alone cannot confirm this hypothesis. Women's and men's mean
        education levels differ by 0.07 (10.036 vs. 10.103; effect size 0.0002): tiny
        on average because `Education` is coded numerically here, so Pillai's trace
        tests only the difference in means. We keep the graph for now and revisit it:
        notebook 05 treats `Education` as 16 discrete levels, and its simulation check
        exposes where the sex difference hides (the highest education levels) and adds
        `Sex → Education`."""),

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
    worked(
        """One implied independence fails at the 5% level. Add the
        arrow it points to, then compare the whole graph before and after with
        Fisher's C test (one p-value for the whole graph, combining a basis of its
        implied independences).""",
        '''
        fixed = marketing.copy()
        fixed.add_edge("log_history", "conversion")
        for name, g in [("hand-drawn", marketing), ("fixed", fixed)]:
            p = FisherC(ci_test="pearsonr", show_progress=False).evaluate(X=m, causal_graph=g)
            print(f"{name}: Fisher's C p = {p:.3f}")
        print(ImpliedCIs(ci_test="pearsonr", show_progress=False)
              .evaluate(X=m, causal_graph=fixed).round(3).to_string())
        ''',
        """The weakest test is `log_history ⟂ conversion | visit` (p = 0.011). It is
        borderline: with 7 tests it would not clear a Bonferroni cutoff of 0.05/7 =
        0.007, and Fisher's C for the whole graph gives p = 0.070, which does not
        reject at 5%. (`FisherC` tests its own basis, conditioning on parents, so it
        does not simply pool the 7 p-values printed above.) Still, domain knowledge
        agrees: among customers who visited, big past spenders buy more often. Adding
        `log_history → conversion` raises the Fisher's C p-value from 0.070 to 0.36 (on the
        same data, so treat the jump with caution), and every remaining implied
        independence passes. Passing does *not* show the graph is right:
        Markov-equivalent graphs imply the same independences, and hidden confounders
        between linked nodes change none of them."""),

    md("""
        ## Summary

        Two of the three datasets carry their own answer key; they check the methods we
        then have to trust on the third.

        1. **Marketing:** the email was assigned by lot, so the raw difference is its
           effect: visits rise from 10.6% to 16.7% (+6.1 points), purchases from 0.57%
           to 1.07%.
        2. **Biology:** each knockdown silences its target (median −95% over the 19
           genes), so the other genes show what responds.
        3. **Society:** the share earning more than \\$50K rises from 16% (high school)
           to 41% (bachelor's) and 74% (doctorate), but education was chosen, not
           assigned, so this is not its effect.
        4. **Income graph:** a hand-drawn graph is a set of testable claims, one per
           missing arrow. All three of the income graph's claims fail at 5%; the
           largest dependence (effect size 0.028), read with domain knowledge, points
           to the missing arrow Age → Occupation, and the age–sex dependence may come
           from how the data were selected.
        5. **Marketing graph:** the one failure (p = 0.011, borderline) points to
           `log_history → conversion`; adding it raises the Fisher's C p-value from
           0.070 to 0.36.
        6. **A test can challenge a graph, never prove it:** Markov-equivalent graphs
           imply the same independences.

        Notebook 04 learns the graph from data when no one can draw it.
    """),
]
