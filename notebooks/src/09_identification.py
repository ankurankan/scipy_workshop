"""Notebook 09 (section 9, Identification): which variables to adjust for.

About 15 minutes. Backdoor paths and adjustment sets from the graph, for the
randomized and the targeted email campaign and for education and income; then
the estimates under good and bad controls; (take-home) hidden variables, the
front door and the ID algorithm.
"""
from _cells import code, exercise, md, slide

TITLE = "Identification"
ABOUT = """
Step 2 of the workflow: read off the graph which variables to adjust for, and
which to leave alone. We compare the randomized email experiment with a
targeted campaign carved out of it, see what a mediator does to the estimate,
and find the valid adjustment sets for education and income. Section 5 asks
what changes when some variables were never recorded. About 15 minutes:
exercises marked *live* are done in the session, *take-home* ones later.
"""

CELLS = [
    code('''
        import matplotlib.pyplot as plt
        import networkx as nx
        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf

        from pgmpy.base import DAG
        from pgmpy.datasets import load_dataset
        from pgmpy.identification import Adjustment, Frontdoor

        mkt = pd.read_csv("../data/hillstrom.csv")
        mkt["email"] = (mkt.segment != "No E-Mail").astype(int)
        mkt["log_history"] = np.log(mkt.history)
    '''),
    md("""
        A helper that lists the **backdoor paths** from an exposure to an outcome
        (paths that start with an arrow *into* the exposure) and says whether each
        is open or blocked given an adjustment set. A path is blocked if it passes
        through an adjusted non-collider, or through a collider that is not adjusted
        and has no adjusted descendant.
    """),
    code('''
        def backdoor_paths(graph, exposure, outcome, adjust=()):
            adjust = set(adjust)
            for path in nx.all_simple_paths(nx.Graph(list(graph.edges())), exposure, outcome):
                if not graph.has_edge(path[1], exposure):
                    continue  # starts with an arrow out of the exposure: a causal or other path
                open_ = True
                for a, b, c in zip(path, path[1:], path[2:]):
                    if graph.has_edge(a, b) and graph.has_edge(c, b):  # collider a -> b <- c
                        open_ &= bool(({b} | nx.descendants(graph, b)) & adjust)
                    else:
                        open_ &= b not in adjust
                arrows = "".join(f" {'→' if graph.has_edge(u, v) else '←'} {v}" for u, v in zip(path, path[1:]))
                print(f"  {'OPEN   ' if open_ else 'blocked'}  {path[0]}{arrows}")
    '''),

    md("""
        ## 1. The randomized experiment

        The marketing graph from notebook 06. The email was assigned by lot, so no
        arrow points into `email`: there is no backdoor path, and the simple
        difference in visit rates is the causal effect.
    """),
    code('''
        rct_graph = DAG([
            ("newbie", "recency"), ("newbie", "log_history"), ("recency", "log_history"),
            ("newbie", "visit"), ("recency", "visit"), ("log_history", "visit"),
            ("email", "visit"), ("visit", "conversion"), ("log_history", "conversion"),
        ], roles={"exposures": "email", "outcomes": "visit"})

        print("backdoor paths from email to visit:")
        backdoor_paths(rct_graph, "email", "visit")
        identified, ok = Adjustment().identify(rct_graph)
        print("minimal adjustment set:", identified.get_role("adjustment"))
    '''),
    md("""
        `Adjustment(variant="all")` lists every valid set. It tries every subset of
        the observed variables, leaving out the exposure, the outcome, and anything
        caused by a variable on a causal path from one to the other (so the run time
        grows quickly with graph size). In an experiment, any set of pre-treatment
        variables is
        valid; adjusting for them is optional (it can make the estimate more precise).
    """),
    code('''
        valid, ok = Adjustment(variant="all").identify(rct_graph)
        print([g.get_role("adjustment") for g in valid])
        truth = mkt.groupby("email").visit.mean().diff().iloc[-1]
        print(f"true effect of an email on visits (experiment): {truth:.4f}")
    '''),

    md("""
        ## 2. A targeted campaign

        Most campaigns are not randomized: the marketing team emails its best
        customers. We mimic this by subsampling the experiment. Each customer is kept
        with a probability that depends on the email and on a "best customer" score
        (high past spending, recent purchase): emailed customers are kept when the
        score is high, customers without an email when it is low. Notebook 10 uses
        the same subsample.
    """),
    code('''
        def targeted(d, seed=3, strength=1.5):
            """Subsample in which emailed customers are mostly the best customers."""
            rng = np.random.default_rng(seed)
            z = lambda x: (x - x.mean()) / x.std()
            score = z(d.log_history) - z(d.recency)  # high spending, recent purchase
            p_keep = 1 / (1 + np.exp(-strength * np.where(d.email == 1, score, -score)))
            return d[rng.random(len(d)) < p_keep].reset_index(drop=True)


        obs = targeted(mkt)
        print(f"{len(obs):,} customers kept, {obs.email.mean():.0%} emailed")
        print(obs.groupby("email")[["history", "recency"]].mean().round(1).to_string())
        naive = obs.groupby("email").visit.mean().diff().iloc[-1]
        print(f"naive difference in visit rates: {naive:.4f} (truth {truth:.4f})")
    '''),
    md("""
        In the subsample, emailed customers spent \\$356 last year on average against
        \\$131 for the others, and they visit more for reasons unrelated to the email:
        the naive difference (0.106) is 74% larger than the true effect (0.061). In
        the graph, history and recency now point into `email`. (Strictly, selection
        is a collider `email → kept ← history, recency` that we condition on; the
        adjustment below is valid because selection depends on nothing else.)
    """),
    code('''
        targeted_graph = rct_graph.copy()
        targeted_graph.add_edges_from([("log_history", "email"), ("recency", "email")])
        print("backdoor paths from email to visit:")
        backdoor_paths(targeted_graph, "email", "visit")
    '''),
    exercise(
        """*(live, 4 min)* Find the minimal adjustment set with `Adjustment` and check
        that it blocks every backdoor path. Then estimate the effect with a linear
        regression that adjusts for it. Does it recover the true effect?""",
        '''
        identified, ok = Adjustment().identify(targeted_graph)
        adjust = []  # <- identified.get_role("adjustment")
        backdoor_paths(targeted_graph, "email", "visit", adjust)
        fit = smf.ols("visit ~ email", data=obs).fit()  # <- add the adjustment set
        print(f"adjusted estimate: {fit.params['email']:.4f} (truth {truth:.4f})")
        ''',
        '''
        identified, ok = Adjustment().identify(targeted_graph)
        adjust = identified.get_role("adjustment")
        print("adjust for:", adjust)
        backdoor_paths(targeted_graph, "email", "visit", adjust)
        fit = smf.ols("visit ~ email + " + " + ".join(adjust), data=obs).fit()
        print(f"adjusted estimate: {fit.params['email']:.4f} (truth {truth:.4f})")
        ''',
        """The minimal set is {log_history, recency}. The graph has 13 backdoor
        paths from email to visit, 9 of them open; adjusting for the two variables
        blocks all of them, including the paths through `newbie`, which therefore
        need not be adjusted for. The adjusted estimate is 0.060 against the true
        0.061 and the naive 0.106."""),

    md("""
        ## 3. A bad control: the mediator

        Now the outcome is a purchase (`conversion`). Purchases happen only after a
        visit, so `visit` lies on the causal path `email → visit → conversion`. It
        predicts purchases very well, which tempts us to "control" for it.
    """),
    exercise(
        """*(live, 3 min)* Estimate the effect of an email on purchases, adjusting
        for {log_history, recency}, then also for `visit`. Compare both with the
        experiment.""",
        '''
        truth_conv = mkt.groupby("email").conversion.mean().diff().iloc[-1]
        for formula in ["conversion ~ email + log_history + recency"]:  # <- add a version with visit
            fit = smf.ols(formula, data=obs).fit()
            print(f"{formula:50s} {fit.params['email']:+.4f} (se {fit.bse['email']:.4f})")
        print(f"{'experiment':50s} {truth_conv:+.4f}")
        ''',
        '''
        truth_conv = mkt.groupby("email").conversion.mean().diff().iloc[-1]
        for formula in ["conversion ~ email + log_history + recency",
                        "conversion ~ email + log_history + recency + visit"]:
            fit = smf.ols(formula, data=obs).fit()
            print(f"{formula:50s} {fit.params['email']:+.4f} (se {fit.bse['email']:.4f})")
        print(f"{'experiment':50s} {truth_conv:+.4f}")

        conv_graph = targeted_graph.with_role("outcomes", ["conversion"], inplace=False)
        conv_graph = conv_graph.with_role("exposures", ["email"], inplace=False)
        valid, ok = Adjustment(variant="all").identify(conv_graph)
        print("valid sets:", [g.get_role("adjustment") for g in valid])
        ''',
        """The valid adjustment gives +0.0036 (standard error 0.0016), consistent
        with the experiment's +0.0050. Adding `visit` gives −0.0003: the email
        appears useless, because the regression now compares customers who all
        visited (or all did not), and an email works mostly by bringing people to
        the website. Conditioning on a mediator changes the question to the effect
        *not* through visits. `Adjustment` never proposes `visit`, since it is a
        descendant of the exposure."""),

    md("""
        ## 4. Income: good and bad controls

        The income graph as revised in notebook 06 (with `Age → Occupation`) and
        notebook 08 (with `Sex → Education`, found by the simulation check). The
        exposure is `Education` (level 1-16), the outcome `Income` (1 = over \\$50K).
        Occupation lies on a causal path from education to income, and it is also a
        collider between age and sex.
    """),
    code('''
        a = load_dataset("adult").data
        income = pd.DataFrame({
            "Age": a["age"], "Sex": (a["sex"] == "Female").astype(int),
            "Race": (a["race"] == "White").astype(int),
            "Native": (a["nat-count"] == "United-States").astype(int),
            "Education": a["educ-num"],
            "Married": (a["mar-stat"] == "Married-civ-spouse").astype(int),
            "Occupation": a["occup"].astype(str), "Hours": a["hrs-wk"],
            "Income": (a["Income"] == ">50K").astype(int)})

        income_graph = DAG([
            ("Age", "Education"), ("Education", "Occupation"), ("Sex", "Occupation"),
            ("Age", "Occupation"), ("Education", "Income"), ("Occupation", "Income"),
            ("Age", "Income"), ("Sex", "Income"), ("Sex", "Education"),
        ], roles={"exposures": "Education", "outcomes": "Income"})
        print("backdoor paths from Education to Income:")
        backdoor_paths(income_graph, "Education", "Income")
        valid, ok = Adjustment(variant="all").identify(income_graph)
        print("valid adjustment sets:", [g.get_role("adjustment") for g in valid])
    '''),
    exercise(
        """*(live, 5 min)* Estimate the effect of one more education level on the
        probability of earning over \\$50K under each adjustment set below (a linear
        probability model). Which sets are valid, and how much do the invalid ones
        change the answer?""",
        '''
        sets = {
            "none": [],
            "Age": ["Age"],
            "Age, Sex": ["Age", "Sex"],
            "Age, Sex, Occupation": ["Age", "Sex", "C(Occupation)"],
            "Age, Sex, Hours": ["Age", "Sex", "Hours"],
            "everything": ["Age", "Sex", "Race", "Native", "Married", "C(Occupation)", "Hours"],
        }
        estimates = {}
        for name, covariates in sets.items():
            fit = smf.ols("Income ~ Education", data=income).fit()  # <- add the covariates
            estimates[name] = fit.params["Education"]
        print(pd.Series(estimates).round(4).to_string())
        ''',
        '''
        sets = {
            "none": [],
            "Age": ["Age"],
            "Age, Sex": ["Age", "Sex"],
            "Age, Sex, Occupation": ["Age", "Sex", "C(Occupation)"],
            "Age, Sex, Hours": ["Age", "Sex", "Hours"],
            "everything": ["Age", "Sex", "Race", "Native", "Married", "C(Occupation)", "Hours"],
        }
        estimates = {}
        for name, covariates in sets.items():
            fit = smf.ols("Income ~ " + " + ".join(["Education", *covariates]), data=income).fit()
            estimates[name] = fit.params["Education"]
        print(pd.Series(estimates).round(4).to_string())

        is_valid = [name == "Age, Sex" for name in estimates]
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ax.scatter(list(estimates.values()), list(estimates), s=60,
                   c=["#148C3C" if v else "#C82828" for v in is_valid])
        ax.invert_yaxis()
        ax.set_xlabel("effect of one education level on P(income > $50K)")
        ax.set_title("green: valid adjustment set, red: invalid")
        ''',
        """Without adjustment the estimate is 0.056; the one valid set, {Age, Sex},
        gives 0.054. {Age} alone also gives 0.054 but is not valid: it leaves the
        backdoor paths through sex open (`Education ← Sex → Income` and
        `Education ← Sex → Occupation → Income`), which happen to be weak
        here. Adding occupation drops it to 0.038, about
        30% less: much of what education does for income works through the job it
        leads to, and conditioning on the job removes that part. Hours worked (0.051)
        and "everything" (0.034, 38% below the valid estimate) do the same. More controls is not more careful:
        a mediator removes part of the effect, a collider adds bias."""),
    exercise(
        """*(take-home)* Occupation is also a collider on the path
        `Education ← Age → Occupation ← Sex → Income`. Which backdoor paths are open
        if we adjust for Occupation alone? Does {Age, Sex, Occupation} block every
        backdoor path, and is it then a valid adjustment set?""",
        '''
        backdoor_paths(income_graph, "Education", "Income", adjust=[])  # <- adjust for Occupation
        ''',
        '''
        print("adjust for Occupation:")
        backdoor_paths(income_graph, "Education", "Income", adjust=["Occupation"])
        print("adjust for Age, Sex, Occupation:")
        backdoor_paths(income_graph, "Education", "Income", adjust=["Age", "Sex", "Occupation"])
        ''',
        """Adjusting for Occupation alone blocks the two paths through it as a
        mediator (from age and from sex), leaves the direct paths from age and sex
        open, and opens the two paths through the collider: age and sex become
        associated among people in the same occupation. {Age, Sex, Occupation}
        blocks all six backdoor paths and is still invalid: the backdoor criterion
        also requires that the set contain no descendant of the exposure, and
        Occupation is one. Blocking backdoor paths is necessary, not sufficient."""),

    md("""
        ## 5. Hidden variables *(take-home)*

        With every variable recorded, the parents of the exposure always form a
        valid adjustment set (Pearl 2009, Theorem 3.2.2), so identification is easy.
        It becomes a real question when some causes were never recorded. Mark them
        as `latents`: pgmpy then looks for adjustment sets among the recorded
        variables only. Two versions of a hidden *ability* (illustrative graphs):
    """),
    code('''
        through_test = DAG([("Ability", "Test score"), ("Test score", "Education"),
                            ("Ability", "Income"), ("Education", "Income")],
                           latents={"Ability"}, roles={"exposures": "Education", "outcomes": "Income"})
        direct = DAG([("Ability", "Education"), ("Ability", "Income"), ("Education", "Income")],
                     latents={"Ability"}, roles={"exposures": "Education", "outcomes": "Income"})
        for name, g in [("ability acts through a test score", through_test),
                        ("ability acts directly", direct)]:
            sets, found = Adjustment(variant="all").identify(g)
            print(f"{name}: found = {found}, sets = {[d.get_role('adjustment') for d in sets]}")
    '''),
    exercise(
        """When no adjustment set exists, the effect may still be identified.
        Fisher's hypothetical genotype causes both smoking and cancer and was never
        measured, and smoking acts on cancer only through tar (Pearl 2009, Sec.
        3.3.2). Check that no adjustment set exists, then find the front-door set
        with `Frontdoor().identify`.""",
        '''
        smoking = DAG([("Genotype", "Smoking"), ("Genotype", "Cancer"),
                       ("Smoking", "Tar"), ("Tar", "Cancer")],
                      latents={"Genotype"}, roles={"exposures": "Smoking", "outcomes": "Cancer"})
        print("adjustment set found:", Adjustment().identify(smoking)[1])
        # Exercise: the front-door set
        ''',
        '''
        smoking = DAG([("Genotype", "Smoking"), ("Genotype", "Cancer"),
                       ("Smoking", "Tar"), ("Tar", "Cancer")],
                      latents={"Genotype"}, roles={"exposures": "Smoking", "outcomes": "Cancer"})
        print("adjustment set found:", Adjustment().identify(smoking)[1])
        graph, found = Frontdoor().identify(smoking)
        print("front-door set found:", found, graph.get_role("frontdoor"))
        ''',
        """No adjustment set exists: every back door runs through the genotype. The
        front door {Tar} works because tar carries the whole effect and nothing
        hidden affects tar. The effect is then the effect of smoking on tar
        (no back door) chained with the effect of tar on cancer (adjusting for
        smoking)."""),
    md("""
        Adjustment and the front door are special cases. The ID algorithm (Shpitser
        and Pearl 2006) is complete: it returns a formula whenever the effect can be
        computed from the observed variables, and `False` when it cannot. Hidden
        common causes are written as bidirected edges (`"<>"`) in an ADMG. The code
        from the slide:
    """),
    slide("9_", "The ID Algorithm: A Formula, or Proof There Is None"),
    md("""
        For smoking, `ID` returns the front-door formula. For education with
        ability acting directly, no formula exists: more data on these variables
        cannot answer the question, only an experiment, an instrument, or a
        sensitivity analysis (notebook 10) can.
    """),

    md("""
        ## Take-home

        * The graph, not the data, decides what to adjust for: block every backdoor
          path, and never adjust for a descendant of the exposure.
        * In an experiment there is nothing to block; once treatment depends on
          customer history, history must be adjusted for.
        * Mediators and colliders are bad controls: "adjust for everything" changed
          the education estimate by 38%.
        * With hidden variables, some effects are identified by adjustment, some
          by the front door, some not at all; the ID algorithm decides which.
    """),
]
