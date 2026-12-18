"""Notebook 06 (sections 9 and 10, Part 2: Inference).

Two hands-on blocks. Identification (sections 1-7): the experiment, the
adjustment formula on the census records, the parents rule and hidden causes, the
back-door criterion, adjustment sets for the randomized and the targeted email
campaign and for education and income, good and bad controls, the front door and
the ID algorithm. Estimation (sections 8-11): querying a fitted network, several
estimators with the same adjustment set against the experiment, and the education
effect and its do-curve.
2026-12-17: paper details, session markers and the take-home removed; plotting code in
plot(...) cells; the notebook ends with a summary.
2026-12-18: the slides "Income: Good and Bad Controls" and "The Fitted Model Gives the
Whole Curve" were cut; sections 6 and 11 stay as at-home material.
2026-12-18 (later): the sensitivity analysis was removed at the user's request, with
its slides: sections 12 (Cornfield's question as an E-value) and 13 (Cinelli-Hazlett
robustness value and benchmarks).
"""
from _cells import code, md, plot, slide, worked

TITLE = "Inference: Identification and Estimation"
ABOUT = """
Part 2 of the workflow **causal model → identification → estimation**. Part 1
built the causal model; here we read off the graph which variables to adjust for
(identification) and turn the resulting formula into a number (estimation). The
targeted email campaign has a known answer, the experiment it was carved from;
education and income do not.
"""
SLIDE_SECTIONS = ["9_", "10_"]

CELLS = [
    code('''
        import matplotlib.pyplot as plt
        import networkx as nx
        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import LogisticRegression

        from pgmpy.base import DAG
        from pgmpy.datasets import load_dataset
        from pgmpy.identification import Adjustment, Frontdoor
        from pgmpy.inference import CausalInference
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.parameter_estimator import DiscreteMLE
        from pgmpy.prediction import DoubleMLRegressor, NaiveAdjustmentRegressor

        RED, BLUE, GREEN = "#DC2626", "#2563EB", "#0F766E"  # red: misleading, blue: estimates, green: truth
    '''),
    md("""
        The two datasets, prepared as in notebook 03: the Hillstrom email experiment
        (`mkt`) and the census extract (`census`, from the raw records `a`).
    """),
    code('''
        mkt = pd.read_csv("../data/hillstrom.csv")
        mkt["email"] = (mkt.segment != "No E-Mail").astype(int)
        mkt["log_history"] = np.log(mkt.history)

        a = load_dataset("adult").data
        census = pd.DataFrame({
            "Age": a["age"], "Sex": (a["sex"] == "Female").astype(int),
            "Race": (a["race"] == "White").astype(int),
            "Native": (a["nat-count"] == "United-States").astype(int),
            "Education": a["educ-num"],
            "Married": (a["mar-stat"] == "Married-civ-spouse").astype(int),
            "Occupation": a["occup"].astype("string").fillna("unknown"), "Hours": a["hrs-wk"],
            "Income": (a["Income"] == ">50K").astype(int)})
        print(f"{len(mkt):,} customers, {len(census):,} people")
    '''),

    # ------------------------------------------------------------------ identification
    md("""
        ## 1. Experiments measure doing directly

        Part 1's fitted model answers any what-if question. Part 2 asks when to
        trust the answer: can the recorded variables answer the question at all
        (**identification**), and how do we turn the answer into a number
        (**estimation**)? The running question: how much would income change if we
        changed someone's education?

        The easy case first. In the Hillstrom data emails were assigned at random
        (three equal arms: men's email, women's email, or none), so nothing about the
        customer points into `email`: there is no back door, and the difference in
        visit rates is the causal effect. It is the truth against which we check
        everything else.
    """),
    code('''
        rates = mkt.groupby("email").visit.agg(["mean", "count"])
        truth = rates["mean"][1] - rates["mean"][0]
        se = np.sqrt((rates["mean"] * (1 - rates["mean"]) / rates["count"]).sum())
        truth_ci = (truth - 1.96 * se, truth + 1.96 * se)
        print(f"visit rate: no email {rates['mean'][0]:.1%}, email {rates['mean'][1]:.1%}")
        print(f"effect of an email: {truth:.4f} (95% CI {truth_ci[0]:.4f} to {truth_ci[1]:.4f})")
    '''),
    md("""
        The marketing graph from notebook 03. Random assignment is the only cause of
        `email`, so `email` has no parent in the graph:
    """),
    code('''
        rct_graph = DAG([
            ("newbie", "recency"), ("newbie", "log_history"), ("recency", "log_history"),
            ("newbie", "visit"), ("recency", "visit"), ("log_history", "visit"),
            ("email", "visit"), ("visit", "conversion"), ("log_history", "conversion"),
        ], roles={"exposures": "email", "outcomes": "visit"})
        print("parents of email:", rct_graph.get_parents("email"))
    '''),

    md("""
        ## 2. Identification: from seeing to doing

        Most questions cannot be randomized. **Identification** asks whether the
        doing question, here $P(\\text{Income} \\mid do(\\text{Education}))$, can be
        rewritten as a formula in probabilities of recorded variables only, using
        the graph and no data. Formally, $P(y \\mid do(x))$ is *identifiable* if it
        is the same in every causal model with the graph that produces the same
        observed distribution.

        In the income graph the back doors from education run through age and sex
        (section 4 finds them). Compare people with the same education within each
        age-sex group, then weight the groups: by the age-sex mix of the people
        with that education (seeing) or by everyone's mix (doing). This is the
        **adjustment formula** $P(i \\mid do(e)) = \\sum_z P(i \\mid e, z)\\, P(z)$,
        computed here from the records alone (the 30,718 people with a recorded
        occupation, age in the four groups of notebook 05):
    """),
    code('''
        people = a.dropna(subset=["occup"]).assign(
            age_group=lambda d: pd.cut(d.age, [16, 29, 44, 59, 90]), high=lambda d: d.Income == ">50K")
        groups = ["age_group", "sex"]
        everyone = people.groupby(groups, observed=True).size() / len(people)          # P(age, sex)
        for e in (9, 13):
            level = people[people["educ-num"] == e]
            rate = level.groupby(groups, observed=True).high.mean()                    # P(I = 1 | e, age, sex)
            mix = level.groupby(groups, observed=True).size() / len(level)             # P(age, sex | e)
            print(f"Education {e:2d}: seeing {(rate * mix).sum():.3f}, doing {(rate * everyone).sum():.3f}; "
                  f"women {(level.sex == 'Female').mean():.0%}, aged 17-29 {(level.age <= 29).mean():.0%}")
        print(f"everyone: women {(people.sex == 'Female').mean():.0%}, aged 17-29 {(people.age <= 29).mean():.0%}")
    '''),
    md("""
        Same rates, different weights. For a high-school education (level 9)
        seeing and doing agree (0.163 and 0.164). For a bachelor's degree (level 13)
        seeing gives 0.420 and doing 0.399: the people with a degree have a
        different age and sex mix from everyone (fewer under 30, slightly fewer
        women), and both go with higher incomes, so seeing overstates the doing
        answer by 2 points. No model was fitted: the
        formula needs only the records, and a graph that says which groups to
        compare within.
    """),

    md("""
        ## 3. Adjust for the parents, if they were recorded

        If every parent of the exposure is recorded, adjusting for the parents is
        always valid: parents come before the exposure (so they cannot be mediators
        or descendants of it), and every back-door path begins
        $X \\leftarrow P_1 - \\dots - Y$ where its first node $P_1 \\in \\mathrm{Pa}_X$
        is a non-collider, so conditioning on *all* parents blocks every back door at
        its first step (even if another parent is a collider further along a path).
        In last year's targeted email campaign the team chose whom to email from
        past spending and recency, so those are the parents of `email` (section 5
        builds that campaign from the experiment). Education's parents, age and sex,
        are the set pgmpy returns in section 4:
    """),
    code('''
        targeted_graph = rct_graph.copy()  # the targeted campaign: the team chose whom to email
        targeted_graph.add_edges_from([("log_history", "email"), ("recency", "email")])
        print("parents of email, targeted campaign:", targeted_graph.get_parents("email"))
    '''),
    md("""
        So with everything recorded there is nothing left to identify; the question
        is which set to use. A cause that was never recorded comes in section 7.
    """),

    md("""
        ## 4. The back-door criterion

        Which recorded variables should we compare like with like on? The three
        patterns of notebook 02 give the answer, for an effect of $X$ on $Y$:

        * a **confounder** (common cause, $X \\leftarrow Z \\rightarrow Y$, like stone
          size for surgery): adjust; it shuts a back door;
        * a **mediator** ($X \\rightarrow Z \\rightarrow Y$, like occupation for
          education): do not adjust; it removes part of the effect;
        * a **collider** on a path (two arrows in, $X \\rightarrow Z \\leftarrow W
          \\rightarrow Y$, like low birth weight between smoking and its other causes):
          do not adjust; it opens a path that was shut.

        **Back-door criterion**: if $Z$ blocks every back-door path from $X$ to $Y$
        (a path that starts with an arrow *into* $X$) and contains no descendant of
        $X$, then
        $P(y \\mid do(x)) = \\sum_z P(y \\mid x, z)\\, P(z)$.

        A helper that lists the back-door paths and says whether each is open or
        blocked given an adjustment set. A path is blocked if it passes through an
        adjusted non-collider, or through a collider that is not adjusted and has no
        adjusted descendant.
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


        print("adjust for nothing:")
        backdoor_paths(targeted_graph, "email", "visit")
        print("adjust for log_history, recency:")
        backdoor_paths(targeted_graph, "email", "visit", adjust=["log_history", "recency"])
    '''),
    md("""
        The rule is mechanical, so pgmpy applies it. The income graph as revised in
        Part 1 (`Age → Occupation` from checking the graph in notebook 03,
        `Sex → Education` from the simulation check in notebook 05), with
        education as the exposure and income as the outcome. The code from the
        slide:
    """),
    slide("9_", "pgmpy Finds Adjustment Sets"),
    md("""
        `Adjustment(variant="all")` lists every valid set. It searches subsets of the
        observed variables, leaving out the exposure, the outcome, and the forbidden
        set (descendants of nodes other than the exposure on proper causal paths; so
        run time grows quickly with graph size). Here there is one set, {Age, Sex};
        occupation never appears, because it is a descendant of education. The
        back-door paths it shuts:
    """),
    code('''
        print("adjust for nothing:")
        backdoor_paths(income, "Education", "Income")
        print("adjust for Age, Sex:")
        backdoor_paths(income, "Education", "Income", adjust=["Age", "Sex"])
    '''),

    md("""
        ## 5. Marketing: with and without randomization

        Back to the experiment. With no arrow into `email`, the minimal adjustment
        set is empty. Any set of pre-treatment variables is also valid; adjusting
        for them is optional (it can make the estimate more precise).
    """),
    code('''
        identified, ok = Adjustment().identify(rct_graph)
        print("minimal adjustment set:", identified.get_role("adjustment"))
        valid, ok = Adjustment(variant="all").identify(rct_graph)
        print("all valid sets:", [g.get_role("adjustment") for g in valid])
    '''),
    md("""
        Most campaigns are not randomized: the marketing team emails its best
        customers. We mimic this by subsampling the experiment. Each customer is kept
        with a probability that depends on the email and on a "best customer" score
        (high past spending, recent purchase): emailed customers are kept when the
        score is high, customers without an email when it is low. The estimation
        sections below use the same subsample.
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
        the graph, history and recency now point into `email`. (Strictly, adjusting
        recovers the effect among the customers kept, which matches the experiment's
        0.061 because the email works about equally well across history and recency.)
    """),
    code('''
        # targeted_graph: section 3's graph, with history and recency pointing into email
        print("back-door paths from email to visit:")
        backdoor_paths(targeted_graph, "email", "visit")
    '''),
    worked(
        """Find the minimal adjustment set with `Adjustment` and check
        that it blocks every back-door path. Then estimate the effect with a linear
        regression that adjusts for it. Does it recover the true effect?""",
        '''
        identified, ok = Adjustment().identify(targeted_graph)
        adjust = identified.get_role("adjustment")
        print("adjust for:", adjust)
        backdoor_paths(targeted_graph, "email", "visit", adjust)
        fit = smf.ols("visit ~ email + " + " + ".join(adjust), data=obs).fit()
        print(f"adjusted estimate: {fit.params['email']:.4f} (truth {truth:.4f})")
        ''',
        """The minimal set is {log_history, recency}. The graph has 13 back-door
        paths from email to visit, 9 of them open; adjusting for the two variables
        blocks all of them, including the paths through `newbie`, which therefore
        need not be adjusted for. The adjusted estimate is 0.060 against the true
        0.061 and the naive 0.106."""),
    md("""
        **A bad control: the mediator.** Now the outcome is a purchase
        (`conversion`). Purchases happen only after a visit, so `visit` lies on the
        causal path `email → visit → conversion`. It predicts purchases very well,
        which tempts us to "control" for it.
    """),
    worked(
        """Estimate the effect of an email on purchases, adjusting
        for {log_history, recency}, then also for `visit`. Compare both with the
        experiment.""",
        '''
        truth_conv = mkt.groupby("email").conversion.mean().diff().iloc[-1]
        for formula in ["conversion ~ email + log_history + recency",
                        "conversion ~ email + log_history + recency + visit"]:
            fit = smf.ols(formula, data=obs).fit()
            print(f"{formula:50s} {fit.params['email']:+.4f} (se {fit.bse['email']:.4f})")
        print(f"{'experiment':50s} {truth_conv:+.4f}")

        conv_graph = targeted_graph.without_role("outcomes").with_role("outcomes", "conversion")
        valid, ok = Adjustment(variant="all").identify(conv_graph)
        print("valid sets:", [g.get_role("adjustment") for g in valid])
        with_visit = conv_graph.with_role("adjustment", ["log_history", "recency", "visit"])
        print("is {log_history, recency, visit} valid?", Adjustment().validate(with_visit))
        ''',
        """The valid adjustment gives +0.0036 (standard error 0.0016), consistent
        with the experiment's +0.0050. Adding `visit` gives −0.0003: the email
        appears useless, because the regression now compares customers who all
        visited (or all did not), and an email works mostly by bringing people to
        the website. Conditioning on a mediator changes the question to the effect
        *not* through visits. `Adjustment` never proposes `visit`, and `validate`
        rejects a set that contains it: it is a descendant of the exposure."""),

    md("""
        ## 6. Income: good and bad controls

        The income graph `income` of section 4. The exposure is `Education` (level
        1-16), the outcome `Income` (1 = over \\$50K). Occupation lies on a causal path
        from education to income, and it is also a collider between age and sex.
        Hours worked is not in the 5-node graph; we treat it as a consequence of
        education, like occupation (the census time tiers of notebook 04 put it after
        education).
    """),
    worked(
        """Estimate the effect of one more education level on the
        probability of earning over \\$50K under each adjustment set below (a linear
        probability model). Which sets are valid, and how much do the invalid ones
        change the answer?""",
        '''
        controls = {
            "none": [],
            "Age": ["Age"],
            "Age, Sex": ["Age", "Sex"],
            "Age, Sex, Occupation": ["Age", "Sex", "C(Occupation)"],
            "Age, Sex, Hours": ["Age", "Sex", "Hours"],
            "everything": ["Age", "Sex", "Race", "Native", "Married", "C(Occupation)", "Hours"],
        }
        by_set = {}
        for name, covariates in controls.items():
            fit = smf.ols("Income ~ " + " + ".join(["Education", *covariates]), data=census).fit()
            by_set[name] = fit.params["Education"]
        print(pd.Series(by_set).round(4).to_string())
        ''',
        """Without adjustment the estimate is 0.056; the one valid set, {Age, Sex},
        gives 0.054. {Age} alone also gives 0.054 but is not valid: it leaves the
        back-door paths through sex open (`Education ← Sex → Income` and
        `Education ← Sex → Occupation → Income`), which happen to be weak
        here. Adding occupation drops it to 0.038, about
        30% less: much of what education does for income works through the job it
        leads to, and conditioning on the job removes that part. Hours worked (0.051)
        and "everything" (0.034, 38% below the valid estimate) do the same. More
        controls is not more careful: a mediator removes part of the effect, a
        collider adds bias."""),
    plot('''
        # Plot: the education estimate under each adjustment set
        colour = {"none": "grey", "Age": "grey", "Age, Sex": GREEN}  # the rest: bad controls
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ax.scatter(list(by_set.values()), list(by_set), s=60, c=[colour.get(n, RED) for n in by_set])
        ax.invert_yaxis()
        ax.set_xlabel("effect of one education level on P(income > $50K)")
        ax.set_title("green: valid, grey: back doors open, red: bad controls")
    '''),
    worked(
        """Occupation is also a collider on the path
        `Education ← Age → Occupation ← Sex → Income`. Which back-door paths are open
        if we adjust for Occupation alone? Does {Age, Sex, Occupation} block every
        back-door path, and is it then a valid adjustment set (`Adjustment().validate`)?""",
        '''
        print("adjust for Occupation:")
        backdoor_paths(income, "Education", "Income", adjust=["Occupation"])
        print("adjust for Age, Sex, Occupation:")
        backdoor_paths(income, "Education", "Income", adjust=["Age", "Sex", "Occupation"])
        print("valid:", Adjustment().validate(income.with_role("adjustment", ["Age", "Sex", "Occupation"])))
        ''',
        """Adjusting for Occupation alone blocks the two paths through it as a
        mediator (from age and from sex), leaves the direct paths from age and sex
        open, and opens the two paths through the collider: age and sex become
        associated among people in the same occupation. {Age, Sex, Occupation}
        blocks all six back-door paths and is still invalid (`validate` returns
        `False`): the back-door criterion also requires that the set contain no
        descendant of the exposure, and Occupation is one. Blocking back-door paths
        is necessary, not sufficient. (`../appendix/04_birth_weight.ipynb` is a
        worked collider example.)"""),

    md("""
        ## 7. When no adjustment set exists

        So far every cause was recorded: the income graph has no node for ability.
        Mark a cause that was never recorded as `latents`, and pgmpy looks for
        adjustment sets among the recorded variables only. Two versions of a hidden
        *ability* (illustrative graphs):
    """),
    code('''
        through_test = DAG([("Ability", "Test score"), ("Test score", "Education"),
                            ("Ability", "Income"), ("Education", "Income")],
                           latents={"Ability"}, roles={"exposures": "Education", "outcomes": "Income"})
        direct = DAG([("Ability", "Education"), ("Ability", "Income"), ("Education", "Income")],
                     latents={"Ability"}, roles={"exposures": "Education", "outcomes": "Income"})
        for name, g in [("ability acts through a test score", through_test),
                        ("ability acts directly", direct)]:
            valid, found = Adjustment(variant="all").identify(g)
            print(f"{name}: parents of Education {g.get_parents('Education')}, "
                  f"found = {found}, sets = {[d.get_role('adjustment') for d in valid]}")
    '''),
    md("""
        Through a test score, education's only parent is recorded, and adjusting for
        it shuts the back door through ability. Acting directly, ability is a hidden
        parent of education: no recorded variable works, and no adjustment set
        exists. Two ways on:

        * **a recorded mediator** that carries the whole effect: the front door, or
          in general the ID algorithm (below);
        * **an instrument**, something that shifts education and affects income in no
          other way; not covered here.
    """),
    worked(
        """Fisher's hypothetical genotype causes both smoking and cancer and was never
        measured, and smoking acts on cancer only through tar. Check that no
        adjustment set exists, then find the front-door set with
        `Frontdoor().identify`.""",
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
        smoking):
        $P(c \\mid do(s)) = \\sum_t P(t \\mid s) \\sum_{s'} P(c \\mid t, s')\\, P(s')$."""),
    md("""
        Adjustment and the front door are special cases. The ID algorithm is
        complete: it returns a formula whenever the effect can be
        computed from the observed variables, and `False` when it cannot. Hidden
        common causes are written as bidirected edges (`"<>"`) in an ADMG:
    """),
    code('''
        from pgmpy.base import ADMG
        from pgmpy.identification import ID

        smoking = ADMG(edge_list=[("Smoking", "Tar", "->"),
                                  ("Tar", "Cancer", "->"),
                                  ("Smoking", "Cancer", "<>")],
                       exposures={"Smoking"}, outcomes={"Cancer"})
        print(ID().identify(smoking).to_latex())

        ability = ADMG(edge_list=[("Education", "Income", "->"),
                                  ("Education", "Income", "<>")],
                       exposures={"Education"}, outcomes={"Income"})
        print(ID().identify(ability))
    '''),
    md("""
        For smoking, `ID` returns the front-door formula (the inner `Smoking` is a
        summation index, $s'$ above). For education with ability acting directly, no
        formula exists: more data on these variables cannot answer the question,
        only an experiment or an instrument can.
    """),

    # ------------------------------------------------------------------ estimation
    md("""
        ## 8. From a formula to a number: two routes

        Identification hands us a formula, such as the adjustment formula
        $\\sum_z P(y \\mid x, z)\\, P(z)$. Estimation fills in its terms from data, in
        one of two ways:

        * **query the fitted model** of Part 1: it computes every term from the
          fitted tables, answers any query, and trusts every arrow and table;
        * **estimate one effect** (regression, double ML, ...): it needs only a valid
          adjustment set and learns the rest from the data, one number per fit.

        Route 1 on the census network of Part 1 (notebook 05): age in four groups,
        sex, education, occupation and income, on the graph `income`, with the
        arrow Sex → Education that the simulation check found. Fit it again here:
    """),
    code('''
        a_complete = a.dropna(subset=["occup"])  # drop missing before .astype(str) (pandas 2 & 3 safe)
        census_cat = pd.DataFrame({
            "Age": pd.cut(a_complete["age"], [16, 29, 44, 59, 90],
                          labels=["17-29", "30-44", "45-59", "60-90"]).astype(str),
            "Sex": a_complete["sex"].astype(str), "Education": a_complete["educ-num"],
            "Occupation": a_complete["occup"].astype(str),
            "Income": (a_complete["Income"] == ">50K").astype(int)})
        states = {"Age": ["17-29", "30-44", "45-59", "60-90"], "Sex": ["Female", "Male"],
                  "Education": list(range(1, 17)),
                  "Occupation": sorted(census_cat.Occupation.unique()), "Income": [0, 1]}
        census_net = DiscreteBayesianNetwork(income.edges())
        census_net.fit(census_cat, estimator=DiscreteMLE(state_names=states))
    '''),
    md("The code from the slide:"),
    slide("10_", "Querying the Fitted Model"),
    md("""
        `query` with `do` computes the adjustment formula of section 2 from the
        fitted tables: 0.161 and 0.394. (Section 2's direct average gave 0.399 for
        level 13: the network uses $P(\\text{Age})\\,P(\\text{Sex})$ where the records
        have $P(\\text{Age}, \\text{Sex})$, since the graph has no arrow between age
        and sex. Route 1 trusts every table, and every missing arrow.) The same call works for any fitted
        discrete network. Fit one on the targeted campaign, on the graph of
        section 5 reduced to the variables we need, and ask it the do-question.
        The network is discrete, so past spending is cut into 8 bins of equal size.
    """),
    code('''
        def fitted_network_effect(bins):
            d = obs.assign(history_bin=pd.qcut(obs.log_history, bins, labels=False, duplicates="drop"))
            network = DiscreteBayesianNetwork([("recency", "history_bin"),
                                               ("history_bin", "email"), ("recency", "email"),
                                               ("history_bin", "visit"), ("recency", "visit"),
                                               ("email", "visit")])
            network.fit(d[["history_bin", "recency", "email", "visit"]], estimator=DiscreteMLE())
            ci = CausalInference(network)
            p = {e: ci.query(["visit"], do={"email": e}, show_progress=False).get_value(visit=1)
                 for e in (0, 1)}
            return p[1] - p[0]


        network_effect = fitted_network_effect(bins=8)
        print(f"fitted network (8 bins): {network_effect:.4f} (truth {truth:.4f})")
    '''),
    worked(
        """The fitted network trusts every table, including how past spending was
        binned. Try 4, 16 and 32 bins, and count the spending-and-recency groups in
        which every customer got the same treatment (all emailed, or none).""",
        '''
        for bins in [4, 16, 32]:
            d = obs.assign(history_bin=pd.qcut(obs.log_history, bins, labels=False, duplicates="drop"))
            arms = d.groupby(["history_bin", "recency"]).email.agg(["min", "max"])
            one_arm = int((arms["min"] == arms["max"]).sum())
            print(f"{bins} bins: {fitted_network_effect(bins):.4f} "
                  f"({d.history_bin.nunique()} used, {one_arm} groups with one arm)")
        ''',
        """Coarse 4-bin discretization (0.051) under-adjusts and falls outside the
        experiment's interval; 8 and 16 bins give 0.057 and 0.056. Finer is not simply
        better: at 32 bins (29 after tied edges merge), 6 groups contain only emailed or
        only non-emailed customers. The data say nothing about the other arm there, so
        pgmpy fills those columns of the visit table with 0.5, and that fill moves the
        estimate to 0.059. Adjustment needs both arms in every group (positivity). The
        flexible estimators of the next section do not need us to choose bins; the
        fitted network does, and every such choice is part of the model it trusts. In
        return it answers any query from one fit."""),

    md("""
        ## 9. Same adjustment set, different estimators

        Route 2. Section 5 found the adjustment set {log_history, recency}; pgmpy's
        estimators read it from the graph's roles. Each estimator below uses the
        same set; they differ in how they model the data:

        * **regression adjustment**: a linear model of visits on email and the set;
        * **g-computation**: a flexible model (gradient boosting), then the average
          difference between predictions with everybody emailed and nobody emailed;
        * **inverse propensity weighting (IPW)**: model who gets an email, then
          reweight customers so that both groups look alike (requires *positivity*:
          every customer type must have a non-zero chance of both treatment arms, or
          weights blow up);
        * **double machine learning (DML)**: flexible models for both, combined so
          that their errors largely cancel.
    """),
    code('''
        email_graph = targeted_graph.with_role("adjustment", ["log_history", "recency"])
        X, y = obs[["email", "log_history", "recency"]], obs.visit
        estimates = {"naive": y[X.email == 1].mean() - y[X.email == 0].mean()}

        linear = NaiveAdjustmentRegressor(causal_graph=email_graph).fit(X, y)
        estimates["regression adjustment"] = linear.estimator_.coef_[0]  # coefficient of email

        boosted = NaiveAdjustmentRegressor(
            causal_graph=email_graph, estimator=HistGradientBoostingRegressor(random_state=0)).fit(X, y)
        estimates["g-computation (boosting)"] = (boosted.predict(X.assign(email=1)).mean()
                                                 - boosted.predict(X.assign(email=0)).mean())

        Z = obs[["log_history", "recency"]]
        p = LogisticRegression().fit(Z, obs.email).predict_proba(Z)[:, 1]  # propensity score
        w1, w0 = obs.email / p, (1 - obs.email) / (1 - p)
        estimates["IPW"] = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()

        for name, value in estimates.items():
            print(f"{name:26s} {value:.4f}")
        print(f"{'experiment':26s} {truth:.4f}")
    '''),
    worked(
        """Add the double machine learning estimate with
        `DoubleMLRegressor`, using gradient boosting
        (`HistGradientBoostingRegressor(random_state=0)`) for the nuisance models.
        The effect is in `.effect_est_.coef_[0]`.""",
        '''
        dml = DoubleMLRegressor(causal_graph=email_graph,
                                nuisance_estimators=HistGradientBoostingRegressor(random_state=0),
                                rng=0).fit(X, y)
        estimates["double ML"] = dml.effect_est_.coef_[0]
        print(pd.Series(estimates).round(4).to_string())
        ''',
        """Double ML gives 0.060, against the true 0.061. All adjusted estimators move
        from the naive 0.106 to the right neighbourhood: regression 0.060, IPW 0.058.
        (The boosted estimates change in the third decimal across scikit-learn
        versions: with scikit-learn 1.10, double ML gives 0.061 and g-computation
        0.051.) G-computation with boosting (0.052) falls just below the experiment's
        interval (0.055 to 0.066) on this subsample; section 10 repeats it on other
        subsamples to see whether that is bias or noise. (Regularized flexible
        models *can* smooth away part of an effect; reducing that bias is what DML's
        cross-fitting and residualization are designed for.)
        The adjustment set did most of the work; the estimator decides the rest."""),

    md("""
        ## 10. Estimates with and without a ground truth

        Every marketing estimate, the fitted network of section 8 included, against
        the experiment (in the figure, the green band is its 95% interval):
    """),
    code('''
        estimates["fitted network"] = network_effect
        print(pd.Series(estimates).round(4).to_string())
        print(f"experiment: {truth:.4f} (95% CI {truth_ci[0]:.4f} to {truth_ci[1]:.4f})")
    '''),
    plot('''
        # Plot: every estimate against the experiment and its 95% interval
        names = list(estimates)
        colours = [RED if n == "naive" else BLUE for n in names]
        fig, ax = plt.subplots(figsize=(6, 0.5 * len(names) + 1))
        ax.axvspan(*truth_ci, color=GREEN, alpha=0.2)
        ax.axvline(truth, color=GREEN, label="experiment")
        ax.scatter([estimates[n] for n in names], names, color=colours, s=60, zorder=3)
        ax.invert_yaxis()
        ax.set_xlabel("effect of an email on the visit rate")
        ax.legend(loc="lower right")
    '''),
    worked(
        """Seed 3 is one draw of the subsample. Repeat the naive, regression,
        g-computation and DML estimates for seeds 0-9. How much do they vary? Is the
        bias of the naive estimate, or the low g-computation estimate, an accident of
        one draw?""",
        '''
        rows = []
        for seed in range(10):
            o = targeted(mkt, seed=seed)
            Xs, ys = o[["email", "log_history", "recency"]], o.visit
            dml_s = DoubleMLRegressor(causal_graph=email_graph,
                                      nuisance_estimators=HistGradientBoostingRegressor(random_state=0),
                                      rng=0).fit(Xs, ys)
            boost_s = NaiveAdjustmentRegressor(
                causal_graph=email_graph, estimator=HistGradientBoostingRegressor(random_state=0)).fit(Xs, ys)
            rows.append({
                "naive": ys[Xs.email == 1].mean() - ys[Xs.email == 0].mean(),
                "regression": NaiveAdjustmentRegressor(causal_graph=email_graph).fit(Xs, ys).estimator_.coef_[0],
                "g-computation": (boost_s.predict(Xs.assign(email=1)).mean()
                                  - boost_s.predict(Xs.assign(email=0)).mean()),
                "double ML": dml_s.effect_est_.coef_[0],
            })
        print(pd.DataFrame(rows).agg(["mean", "std"]).round(4).to_string())
        ''',
        """Over ten subsamples the naive estimate is 0.105 on average with a standard
        deviation of 0.003: the bias is systematic. Regression (0.057) and DML
        (0.058) average close to the true 0.061, and vary by about 0.006 from draw
        to draw. G-computation with boosting averages 0.061 too, but varies twice as
        much (0.013): its 0.052 on seed 3 is a noisy draw, not a systematic bias.
        DML's residualization buys stability here, not a different average."""),
    md("""
        **Income: no ground truth.** No experiment here: the answer rests entirely on
        the 5-node income graph from section 4, whose valid adjustment set is
        `{Age, Sex}`.
    """),
    code('''
        confounders = ["Age", "Sex"]
        income_graph = income.with_role("adjustment", confounders)
        print("valid adjustment set:", Adjustment().validate(income_graph))

        Xi, yi = census[["Education", *confounders]], census.Income
        educ = {
            "naive": smf.ols("Income ~ Education", data=census).fit().params["Education"],
            "regression adjustment": NaiveAdjustmentRegressor(causal_graph=income_graph)
                                     .fit(Xi, yi).estimator_.coef_[0],
            "double ML": DoubleMLRegressor(causal_graph=income_graph,
                                           nuisance_estimators=HistGradientBoostingRegressor(random_state=0),
                                           rng=0).fit(Xi, yi).effect_est_.coef_[0],
        }
        print(pd.Series(educ).round(4).to_string())
    '''),

    md("""
        ## 11. The fitted model gives the whole curve

        Route 1 for income, on the census network of section 8. One fit, sixteen
        queries: $P(\\text{Income} = 1 \\mid do(\\text{Education} = e))$ for every
        level, summarised by a slope weighted by how common each level is.
    """),
    code('''
        ci = CausalInference(census_net)
        curve = pd.Series({e: ci.query(["Income"], do={"Education": e}, show_progress=False)
                           .get_value(Income=1) for e in states["Education"]})
        level = curve.index.to_numpy(float)
        weight = census_cat.Education.value_counts(normalize=True).sort_index().to_numpy()
        e_bar, y_bar = np.average(level, weights=weight), np.average(curve, weights=weight)
        educ["fitted network"] = (np.sum(weight * (level - e_bar) * (curve - y_bar))
                                  / np.sum(weight * (level - e_bar) ** 2))
        print(curve.round(3).to_string())
        print(f"weighted mean point: level {e_bar:.2f}, P(Income = 1) {y_bar:.3f}")
        print(f"average rise per level (end-point difference / 7): levels 1-8 "
              f"{(curve[8] - curve[1]) / 7:.3f}, levels 9-16 {(curve[16] - curve[9]) / 7:.3f}")
        print(pd.Series(educ).round(4).to_string())
    '''),
    plot('''
        # Plot: the do-curve against one slope through its weighted mean point
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(curve.index, curve, "o-", color=BLUE, label="fitted network: do-curve")
        slope = educ["regression adjustment"]
        ax.plot(curve.index, y_bar + slope * (curve.index - e_bar), color="grey",
                label=f"one slope: {slope:.3f} per level")
        ax.set_xlabel("education level")
        ax.set_ylabel("P(Income > 50K | do(education))")
        ax.legend()
    '''),
    md("""
        One more education level raises the probability of earning over \\$50K by
        about 5 points under every estimator: 0.054 from regression, 0.051 from
        double ML, 0.048 from the fitted network. The three are not computed on the
        same footing. Regression and double ML use all 32,561 records with age in
        years; regression's slope is a variance-weighted average of the per-level
        effects, and double ML's residualized slope weights them differently. The
        network uses the 30,718 records with a recorded occupation, cuts age into
        four groups, enforces `Age ⟂ Sex` in its joint distribution, and summarizes a
        nonlinear curve by a frequency-weighted slope. Agreement to about 5 points is
        reassuring; equality is not expected. And one step of `educ-num` is a
        credential level, not a year of schooling or a fixed gain.

        More useful is the curve itself (`educ-num` is an ordinal credential code,
        which explains the flat steps at associate degrees 11–12 and
        professional/doctorate 15–16): on average 0.015 per level from level 1 to 8,
        and 0.061 per level from high school (9) to 16 (end-point differences divided
        by 7). A single linear slope hides that shape (though flexible Route 2 models
        with categorical `C(Education)` can estimate the curve too).

        The estimators agree because they share the same assumption: no common
        cause of education and income outside the adjustment set. Ability and
        family background are obvious candidates; these data cannot rule them out.
    """),

    md("""
        ## Summary

        Every what-if answer takes three steps, **causal model → identification →
        estimation**:

        1. **Identification:** the graph decides what to adjust for: {log_history,
           recency} for the campaign, {Age, Sex} for education. Mediators and colliders
           are bad controls: "adjust for everything" cut the education estimate by 38%.
        2. **Hidden causes:** when no adjustment set exists, the ID algorithm finds a
           formula if there is one (the front door) and says so when there is none.
        3. **Estimation:** with the right adjustment set, regression, IPW and double ML
           (0.058–0.060) move from the naive 0.106 to the experiment's 0.061.
        4. **Education:** one more level raises the chance of earning over \\$50K by
           about 5 points; the do-curve rises on average 0.015 per level from level 1
           to 8 and 0.061 per level from high school (9) to 16. It rests on the graph
           having no hidden common cause, such as ability, of education and income.

        The case studies in `../appendix/` apply the same workflow to more real data.
    """),
]
