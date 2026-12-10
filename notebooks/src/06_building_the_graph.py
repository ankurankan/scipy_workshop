"""Notebook 06 (section 6, Building and Checking the Graph).

About 20 minutes of hands-on. The first route to a causal graph: by hand. The
marketing and income graphs are written down from domain knowledge and checked
against the independences they imply.
"""
from _cells import code, exercise, md

TITLE = "Building and Checking the Graph"
ABOUT = """
Step 1 of the workflow: write down a causal graph and confront it with data.
We draw the marketing and income graphs by hand and test the independences they
imply; a failed test points to a missing arrow, or to how the data were
selected. About 20 minutes; both exercises are live. Learning graphs from data
is the next notebook.
"""

CELLS = [
    code('''
        import numpy as np
        import pandas as pd

        from pgmpy.base import DAG
        from pgmpy.ci_tests import PillaiTrace
        from pgmpy.datasets import load_dataset
        from pgmpy.metrics import FisherC, ImpliedCIs
    '''),
    md("Two of the datasets, prepared as in notebook 05:"),
    code('''
        mkt = pd.read_csv("../data/hillstrom.csv")
        mkt["email"] = (mkt.segment != "No E-Mail").astype(int)
        mkt["log_history"] = np.log(mkt.history)

        a = load_dataset("adult").data
        income = pd.DataFrame({
            "Age": a["age"], "Sex": (a["sex"] == "Female").astype(int),
            "Race": (a["race"] == "White").astype(int),
            "Native": (a["nat-count"] == "United-States").astype(int),
            "Education": a["educ-num"],
            "Married": (a["mar-stat"] == "Married-civ-spouse").astype(int),
            "Occupation": a["occup"].astype(str), "Hours": a["hrs-wk"],
            "Income": (a["Income"] == ">50K").astype(int)})
        print(len(mkt), len(income))
    '''),

    md("""
        ## 1. By hand: the marketing graph

        Time order does most of the work. Purchase history, recency and whether the
        customer is new were recorded *before* the email; the email was assigned by
        lot, so no arrow points into it; a purchase needs a website visit first.
        Every arrow below is a claim that an effect *may* exist; every missing arrow
        is a claim that it does not.
    """),
    code('''
        marketing = DAG([
            ("newbie", "recency"), ("newbie", "log_history"), ("recency", "log_history"),
            ("newbie", "visit"), ("recency", "visit"), ("log_history", "visit"),
            ("email", "visit"),       # the effect we care about
            ("visit", "conversion"),  # buying requires a visit
        ])
        m = mkt[list(marketing.nodes())]
        tests = ImpliedCIs(ci_test="pearsonr", show_progress=False).evaluate(X=m, causal_graph=marketing)
        print(tests.round(3).to_string())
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
        Fisher's C test (one p-value that combines all implied independences).""",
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
        among 7 tests, and Fisher's C over all of them gives 0.070): among
        customers who visited, big past spenders buy more often. Adding
        `log_history → conversion` raises Fisher's C from p = 0.070 to p = 0.36,
        and every remaining implied independence passes.
        Note what passing does *not* show: a graph can pass every test and still be
        wrong, because Markov-equivalent graphs imply the same independences."""),

    md("""
        ## 2. By hand: the income graph

        The illustrative graph from the deck: age, sex, education, occupation and
        income. It makes three claims by omission: age and sex are unrelated, sex
        does not affect education, and age affects occupation only through
        education. `Occupation` has 15 categories, so we use a test for mixed data
        (Pillai's trace, pgmpy's default for mixed data).
    """),
    code('''
        income_graph = DAG([
            ("Age", "Education"), ("Education", "Occupation"), ("Sex", "Occupation"),
            ("Education", "Income"), ("Occupation", "Income"),
            ("Age", "Income"), ("Sex", "Income"),
        ])
        inc = income[list(income_graph.nodes())].astype({"Occupation": "category"})
        tests = ImpliedCIs(ci_test="pillai", show_progress=False).evaluate(X=inc, causal_graph=income_graph)
        print(tests.round(4).to_string())
    '''),
    md("""
        All three claims are rejected. With 32,561 people, even negligible
        dependences are significant, so look at the *size* of each dependence too.
        Every pgmpy CI test stores an effect size after it runs:
    """),
    code('''
        pillai = PillaiTrace(data=inc)
        for u, v, z in tests[["u", "v", "cond_vars"]].itertuples(index=False):
            pillai(u, v, z)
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
        print(income.groupby("Sex")[["Age", "Education"]].mean().round(2).to_string())
        ''',
        """The largest effect (0.028) is age on occupation given education: people
        move into other jobs with experience, so `Age → Occupation` belongs in the
        graph. Age and sex are not a missing arrow. Women in the data are younger
        (36.9 vs. 39.4 years), yet sex does not cause age: the extract keeps only
        adults who worked (hours > 0) and had some income (the extraction conditions
        in the UCI documentation), and in 1994 fewer older women were in paid work. Selecting on a common
        *effect* of age and sex, a collider, most likely creates the dependence. Women's and
        men's mean education levels differ by 0.07 (10.036 vs. 10.103; effect size
        0.0002): tiny on average, so we keep the graph for now and revisit it.
        Notebook 08's simulation check shows where the difference hides (the highest
        education levels) and adds `Sex → Education`."""),

    md("""
        ## Take-home

        * A hand-drawn graph is a set of testable claims: each missing arrow implies
          an independence, and a failed test points to a missing arrow (or to how the
          data were selected).
        * Passing every test does not prove a graph: Markov-equivalent graphs imply
          the same independences.
        * Next notebook: learning the graph from data when no one can draw it.
    """),
]
