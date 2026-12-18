"""Notebook 02 (sections 3_ and 4_, Answering "What If?" with Causal Graphs).

In the order of the slides: the claim of the Berkeley graph (Example 2); the
kidney-stone tables written into pgmpy (from the slide), the model as a simulator with
`simulate` (from the slide), seeing versus doing (from the slide), graph surgery with
pgmpy (answering Example 1);
why adjusting for stone size was right (a fork / back door) and restricting to small
babies wrong (Example 3: a collider, simulated and in 1991 births); one rule
(d-separation) on the three graphs. Sections 9-10 are at-home material since their
slides ("Hidden Cause: Why Eight Recorded Risks Were Not Enough", "What Data Alone
Cannot Settle") and Examples 4-5 were cut on 2026-12-18: why 8 recorded risks could
not shut the back door in hormone therapy (Example 4: NHANES vs. WHI RCT), and the
direction of an arrow (Example 5).
2026-12-17: paper details, session markers and the take-home removed; plotting code in
plot(...) cells; the notebook ends with a summary.
2026-12-18: the simulator slides use pgmpy's `simulate` instead of a numpy program; the
model of section 2 is the code of the slide "In pgmpy, Each Table Is a TabularCPD", and
sections 3-5 (do-queries, the randomized trial) run on it.
"""
from _cells import code, md, plot, slide, worked

TITLE = 'Answering "What If?" with Causal Graphs'
ABOUT = """
A causal graph is a model of how the data were generated. In the order of the slides,
this notebook lists the claim of the Berkeley graph (Example 2), gives each arrow of the
kidney-stone graph its strength with one table per node, runs the model as a simulator,
and intervenes, in the simulation and with pgmpy's do-operator, answering Example 1. Then
it shows why adjusting for stone size was right and restricting to small babies wrong
(a back door and a collider), and applies one rule ($d$-separation) to the three
graphs. Two at-home sections, not on the slides, end with what observational data
cannot settle: a hidden cause that recorded proxies cannot remove (Example 4, hormone
therapy against a randomized trial) and the direction of an arrow (Example 5).
"""
SLIDE_SECTIONS = ["3_", "4_"]

CELLS = [
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        from pgmpy.base import DAG
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork
    '''),

    md("""
        ## 1. Every missing arrow is a claim

        A causal graph is a DAG: one node per variable, and an arrow wherever a
        variable listens to another. In pgmpy a `DAG` is the list of its edges. The
        graph of Example 2 (Berkeley admissions) has 3 pairs of variables and 2
        arrows. An arrow only says an effect *may* exist; the missing arrow Gender
        $\\rightarrow$ Admitted claims an independence: the panels are fair. pgmpy
        lists it (section 8 shows how it reads it off the graph):
    """),
    code('''
        berkeley = DAG([("Gender", "Department"), ("Department", "Admitted")])
        print(berkeley.get_independencies())
    '''),
    md("""
        Within each department, gender and admission should be independent: a claim
        the data can check. A chi-square test of conditional independence on the
        4,526 applicants (one row each):
    """),
    code('''
        from pgmpy.ci_tests import ChiSquare

        u = pd.read_csv("../data/ucb_admissions.csv")
        applicants = u.loc[u.index.repeat(u.n)].rename(
            columns={"female": "Gender", "department": "Department", "admitted": "Admitted"})
        test = ChiSquare(data=applicants)
        test(X="Gender", Y="Admitted", Z=["Department"])
        print(f"chi2 = {test.statistic_:.1f}, df = {test.dof_}, p = {test.p_value_:.3f}")
    '''),
    md("""
        The test rejects exact independence, entirely because department A admitted
        women *more* often than men (82% vs. 62%); without department A, p = 0.85. So
        there is no sign of bias against women (within departments women did 1.8 points
        better on average, notebook 01, section 2), but "no direct effect at all" is not
        exactly true. (The test sums one chi-square per department, each with Yates'
        continuity correction; without the correction, chi2 = 19.9, p = 0.003.)
        Notebook 03 tests every claim of a larger graph at once.
    """),

    md("""
        ## 2. Quantifying the arrows: one table per node

        Section 1 used only the shape of a graph. Each arrow also has a strength:
        one table per node, its distribution given its parents. These are the tables
        of the kidney-stone graph from the slides (Stone size $\\rightarrow$ Treatment,
        Stone size $\\rightarrow$ Success, Treatment $\\rightarrow$ Success), from the
        700 patients of Example 1 (notebook 01, section 1):
        for example 263 of the 343 large-stone patients got open surgery `A`, so
        $P(T{=}A \\mid \\text{large}) = .767$. Here we write them into pgmpy by hand,
        one `TabularCPD` per node (the code of the slide): the variable, its number of
        states, the probabilities, then its parents (`evidence`) and their numbers of
        states. Each column is one state of the parents and sums to 1; for success the
        columns are (small, A), (small, B), (large, A), (large, B). Notebook 05 learns
        tables like these from data (the census network).
    """),
    slide("3_", "In pgmpy, Each Table Is a TabularCPD"),
    md("pgmpy prints each table with its states named:"),
    code('''
        for node in ["size", "treatment", "success"]:
            print(kidney.get_cpds(node).to_dataframe(), end="\\n\\n")
    '''),
    worked(
        """Multiply the three tables to get $P(Z{=}\\text{large}, T{=}A, R{=}1)$
        (a large-stone patient who got open surgery and was stone-free at 3 months) and compare it
        with the share of such patients in the data (192 of 700). Use
        `kidney.get_cpds(node).get_value(**state)`.""",
        '''
        cpd = {node: kidney.get_cpds(node) for node in ["size", "treatment", "success"]}
        print(f"share in the data: {192 / 700:.4f}")
        product = (cpd["size"].get_value(size="large")
                   * cpd["treatment"].get_value(treatment="A", size="large")
                   * cpd["success"].get_value(success=1, size="large", treatment="A"))
        print(f"product of tables: {product:.4f}")
        ''',
        """Both are 0.274: the three tables hold everything in the joint distribution,
        $P(Z, T, R) = P(Z)\\, P(T \\mid Z)\\, P(R \\mid Z, T)$ (the causal Markov
        condition). With all three arrows present on three binary nodes, that saves
        nothing (7 numbers either way); with many variables and few parents each,
        the tables are far smaller than the joint table."""),

    md("""
        ## 3. A causal graph is a simulator

        The graph with its tables is a recipe. `simulate` runs it one node at a time,
        parents first: a stone size from $P(Z)$, a treatment from $P(T \\mid Z)$ for
        that size, a success from $P(R \\mid Z, T)$. A million simulated patients
        (the code of the slide):
    """),
    slide("3_", "A Causal Graph Is a Simulator"),
    md("""
        Simpson's paradox comes back: open surgery (A) succeeds less often overall
        (0.78 vs 0.83), although it beats puncture (B) for both small and large
        stones. Nothing in the model is paradoxical: open surgery got mostly large
        stones.
    """),

    md("""
        ## 4. Seeing filters, doing rewrites

        *Seeing* keeps the rows of patients who actually received open surgery.
        *Doing* replaces the treatment table, so everyone gets open surgery, and
        reruns the rest unchanged: `simulate(do=...)` (the code on the slide):
    """),
    slide("3_", "Seeing Filters, Doing Rewrites"),
    worked(
        """Intervene the other way: everyone gets small puncture (`do={"treatment": "B"}`).
        Which procedure has the higher success rate under intervention, and by how much?""",
        '''
        all_B = kidney.simulate(1_000_000, rng=0, do={"treatment": "B"},
                                show_progress=False)
        print(f"doing:  {(all_B.success == 1).mean():.2f}")
        ''',
        """$P(R \\mid do(B)) \\approx 0.78$ against $P(R \\mid do(A)) \\approx 0.83$:
        open surgery beats puncture by about 5 points, roughly a mirror flip of seeing
        (A 0.78, B 0.83), because under the intervention both procedures face the
        same population mix of stone sizes."""),

    md("""
        ## 5. An intervention is graph surgery

        Assigning treatment ourselves cuts every arrow into it; stone sizes and
        clinical response stay as they were. `DAG.do` performs the surgery on the
        graph, and `CausalInference` answers do-queries from the tables of section 2
        (run section 2 first):
    """),
    code('''
        print("observed:     ", sorted(kidney.edges()))
        print("do(treatment):", sorted(kidney.do(["treatment"]).edges()))
        doing = CausalInference(kidney).query(
            ["success"], do={"treatment": "A"}, show_progress=False)
        print(f"P(success = 1 | do(treatment = A)) = {doing.get_value(success=1):.3f}")
    '''),
    worked(
        """Example 1's what-if: how much better is open surgery (A) than puncture (B)?
        Ask pgmpy what happens under `do(treatment = "B")`, and take the difference.""",
        '''
        inference = CausalInference(kidney)
        all_A = inference.query(["success"], do={"treatment": "A"}, show_progress=False).get_value(success=1)
        all_B = inference.query(["success"], do={"treatment": "B"}, show_progress=False).get_value(success=1)
        print(f"everyone A: {all_A:.3f}, everyone B: {all_B:.3f}, difference (A - B) {all_A - all_B:+.3f}")
        ''',
        """0.833 against 0.779: open surgery beats puncture by +5.3 points from the
        3-decimal rounded tables (+5.4 points from the exact counts in notebook 01). The
        naive model of notebook 01 said puncture was 4.6 points better. The graph said
        which table to cut (how patients came to each procedure, $P(T \\mid Z)$) and
        which to keep."""),
    worked(
        """Compute the same numbers by hand with the truncated
        factorization: drop the table for treatment and average
        $P(R{=}1 \\mid Z, T{=}t)$ over $P(Z)$ for `t = "A"` and `t = "B"`.""",
        '''
        p_size, p_succ = kidney.get_cpds("size"), kidney.get_cpds("success")
        for t in ["A", "B"]:
            by_hand = sum(p_size.get_value(size=z) * p_succ.get_value(success=1, size=z, treatment=t)
                          for z in ["small", "large"])
            print(f"do(treatment = {t}), by hand: {by_hand:.3f}")
        ''',
        """$0.510 \\times 0.931 + 0.490 \\times 0.730 = 0.833$ and
        $0.510 \\times 0.867 + 0.490 \\times 0.688 = 0.779$: the simulator's 0.83 and
        0.78 of section 4, without Monte Carlo noise."""),
    md("""
        A randomized trial does the same surgery with a coin: the coin becomes the
        only parent of treatment. In `simulate`, `virtual_intervention` replaces a
        node's table with a given one.
    """),
    worked(
        """Make treatment ignore stone size (a fair coin assigns A vs B)
        and rerun the simulator. Does open surgery still look worse overall?""",
        '''
        coin = TabularCPD("treatment", 2, [[0.5], [0.5]],  # whatever the stone size
                          state_names={"treatment": ["A", "B"]})
        rct = kidney.simulate(1_000_000, rng=0, virtual_intervention=[coin],
                              show_progress=False)
        ok_rct, got_A_rct = rct.success == 1, rct.treatment == "A"
        print(f"open (A):     {ok_rct[got_A_rct].mean():.2f}")
        print(f"puncture (B): {ok_rct[~got_A_rct].mean():.2f}")
        ''',
        """Now open surgery wins (0.83 vs 0.78), matching the do-queries above.
        Randomization cuts the arrow from stone size to treatment so both arms receive
        the same case mix."""),

    md("""
        ## 6. Fork: why adjusting for stone size was right

        Two paths connect treatment and success: the causal path Treatment
        $\\rightarrow$ Success, and Treatment $\\leftarrow$ Stone size $\\rightarrow$
        Success, a *fork* (open back-door path). `VariableElimination` conditions
        (seeing), `CausalInference` intervenes (doing):
    """),
    code('''
        seeing, doing = VariableElimination(kidney), CausalInference(kidney)
        see = {t: seeing.query(["success"], evidence={"treatment": t},
                               show_progress=False).get_value(success=1) for t in ["A", "B"]}
        do = {t: doing.query(["success"], do={"treatment": t},
                             show_progress=False).get_value(success=1) for t in ["A", "B"]}
        for label, p in [("seeing:", see), ("doing:", do)]:
            print(f"{label:<8} A {p['A']:.3f}, B {p['B']:.3f}, difference (A - B) {p['A'] - p['B']:+.3f}")
    '''),
    md("""
        Seeing makes open surgery look 4.6 points worse; doing says it is 5.3 points
        better (5.4 from the exact counts). Conditioning on stone size (the middle of the fork) shuts the back
        door, so observational data recover the doing answer.
    """),

    md("""
        ## 7. Collider: why restricting to small babies was wrong

        Example 3 (notebook 01, section 3): among the low-weight babies of 1991,
        smokers' infants died less often (RR 0.80); across all 3.0 million babies,
        more often (RR 1.54). Conditioning on low birth weight made smoking look
        protective.
    """),
    md("""
        Why? A collider valve works the opposite way to a fork: shut on its own, opened
        by conditioning. Build one from scratch: smoking and birth defects are
        independent here, and both make a low birth weight more likely.
    """),
    worked(
        """Compare the defect rate of smokers' and non-smokers' babies, first among
        all babies, then among low-weight babies only.""",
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
        have half the defect rate (about 6% vs 13%): a small baby needs a reason, and
        if the mother smoked, smoking already explains it. Selecting on the collider
        created the association."""),
    md("""
        The same pattern in the real births of 1991: the 2.87 million births with
        birth defects recorded, as counts by smoking, low weight and defect. Defects
        per 1000 babies, non-smokers first. Full analysis:
        `../appendix/04_birth_weight.ipynb`.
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
        ## 8. One rule, three graphs

        The three valves give one rule, *$d$-separation*. A path is blocked by a set
        $Z$ if it has a chain or fork whose middle is in $Z$, or a collider with
        neither it nor its descendants in $Z$. $X$ and $Y$ are $d$-separated by $Z$ if
        every path between them is blocked; then $X \\perp Y \\mid Z$ in every
        distribution that factorizes over the graph. Reading it needs no data and no
        numbers. `graph.is_dconnected(a, b, observed=z)` asks the opposite: is some
        path still open? The three motifs of Examples 1-3, each as two arrows (for
        kidney stones, only the back-door path Treatment $\\leftarrow$ Stone size
        $\\rightarrow$ Success):
    """),
    worked(
        """For each graph: can association flow between the two ends, with and
        without conditioning on the middle node? Predict it from the three valves,
        then check with `graph.is_dconnected(a, b, observed=z)`.""",
        '''
        motifs = {"fork (Example 1)": (DAG([("size", "treatment"), ("size", "success")]),
                                       "treatment", "success", "size"),
                  "chain (Example 2)": (berkeley, "Gender", "Admitted", "Department"),
                  "collider (Example 3)": (DAG([("smoker", "low_weight"), ("defect", "low_weight")]),
                                           "smoker", "defect", "low_weight")}
        for name, (graph, a, b, middle) in motifs.items():
            print(f"{name:21s} {a} - {b}: d-connected {graph.is_dconnected(a, b)}, "
                  f"given {middle}: {graph.is_dconnected(a, b, observed=[middle])}")
        ''',
        """The fork and the chain are open until you condition on the middle node;
        the collider is shut until you do. Comparing within stone size shut the back
        door (right for Example 1); comparing within department shut the path through
        department (the direct effect, for Example 2); comparing within low weight
        opened a path that was shut (wrong for Example 3). Part 2 applies the same
        rule to every path of the income graph (notebook 06)."""),

    md("""
        ## 9. Hidden cause: why eight recorded risks were not enough

        *At home: not covered on the slides.* Example 4 (notebook 01, section 4).
        Observational studies that adjusted for confounders found less heart disease
        among hormone users; when a randomized trial assigned the hormones, it found
        more heart disease and no fewer deaths (hazard ratio 0.98, 95% CI 0.82–1.18).
        (For the trial details and the estrogen-alone arm, see
        `../appendix/05_hormone_therapy.ipynb`.)

        Here are 1,017 women aged 50–79 from NHANES 1999–2002, followed for 15 years
        (`../data/hormone_therapy.csv`; full analysis in
        `../appendix/05_hormone_therapy.ipynb`). The recorded risks were measured at
        the NHANES interview, years after most users had started (median 9 years on
        hormones): they describe women who stayed on hormones, not women before they
        began. A Poisson regression with robust standard errors estimates the risk
        ratio (RR) of death within 15 years:
    """),
    code('''
        h = pd.read_csv("../data/hormone_therapy.csv")
        h["death"] = ((h.months <= 180) & (h.cause != "alive")).astype(int)
        RISK = ["smoker", "obese", "diabetes", "high_bp", "fair_poor_health"]
        SOCIAL = ["college", "low_income", "white"]


        def rr_ci(adjust=()):
            formula = "death ~ hormones" + "".join(f" + {c}" for c in adjust)
            fit = smf.glm(formula, data=h, family=sm.families.Poisson()).fit(cov_type="HC0")
            return np.exp([fit.params["hormones"], *fit.conf_int().loc["hormones"]])


        r0, lo0, hi0 = rr_ci()
        print(f"crude (no proxies): RR = {r0:.2f} (95% CI {lo0:.2f}-{hi0:.2f})")
    '''),
    worked(
        """Now adjust for `age` + `RISK` (5 clinical risk factors), and then add
        `SOCIAL` (3 social proxies: `college` (some college or more), `low_income`,
        `white`). Does
        conditioning on all 8 recorded proxies reach the randomized trial's 0.98?""",
        '''
        rows = []
        for label, cols in [("crude", []),
                            ("+ age & 5 health risks", ["age"] + RISK),
                            ("+ 3 social proxies (8 total)", ["age"] + RISK + SOCIAL)]:
            rr, lo, hi = rr_ci(cols)
            rows.append((label, rr, lo, hi))
            print(f"{label:26s} RR = {rr:.2f} (95% CI {lo:.2f}-{hi:.2f})")
        rows.append(("randomized trial", 0.98, 0.82, 1.18))  # a hazard ratio, for comparison (plot below)
        ''',
        """Adjusting for age and 5 health risk factors moves the RR from 0.55 to 0.73;
        adding 3 social proxies leaves it at 0.69 (95% CI 0.54–0.89), a 31% lower
        estimated death risk where the randomized trial found none (0.98).
        (The trial reports a hazard ratio, NHANES here a 15-year risk ratio: close
        enough to compare directions, not decimals.) Conditioning on noisy proxies
        of unmeasured health-seeking behavior weakens
        the back door, but cannot shut it. Notebook 06, section 7, draws such a
        hidden common cause as a bidirected edge $\\leftrightarrow$."""),
    plot('''
        # Plot: the four estimates with their 95% CIs, against no effect (1.0)
        fig, ax = plt.subplots(figsize=(6.2, 2.5))
        ax.axvline(1.0, color="#334155", ls="--", lw=1)
        for i, (lbl, rr, lo, hi) in enumerate(rows):
            col = "#0F766E" if "trial" in lbl else "#DC2626" if "8 total" in lbl else "#64748B"
            ax.plot([lo, hi], [i, i], color=col, lw=2.2)
            ax.scatter([rr], [i], color=col, s=48, zorder=3)
        ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows],
               xlabel="All-cause mortality ratio (95% CI)", xlim=(0.35, 1.35))
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
    '''),

    md("""
        ## 10. What data alone cannot settle

        *At home: not covered on the slides.* Two limits of observational data,
        on the common examples. A hidden common
        cause (section 9) leaves a back door that no recorded column shuts. And the
        data may not say which way an arrow points. Example 5 (notebook 01, section
        5): in the T cells without a drug, fit Erk → Akt and Akt → Erk as linear
        Gaussian models and compare how well each explains the cells:
    """),
    code('''
        from pgmpy.datasets import load_dataset

        sachs = load_dataset("sachs_mixed")
        no_drug = sachs.interventions.drop(columns="cd3_cd28").astype(int).sum(axis=1) == 0
        cells = sachs.data[no_drug]
        for cause, effect in [("erk", "akt"), ("akt", "erk")]:
            loglik = (smf.ols(f"{cause} ~ 1", data=cells).fit().llf
                      + smf.ols(f"{effect} ~ {cause}", data=cells).fit().llf)
            print(f"{cause} -> {effect}: log-likelihood {loglik:.1f}")
        print(f"{len(cells)} cells; correlation {cells.erk.corr(cells.akt):.2f}, the same either way")
    '''),
    md("""
        The same fit, to the last digit: for two variables, both directions describe
        every joint distribution equally well. With more variables, some directions
        can be read off colliders (notebook 04), but not all of them. An experiment
        settles it: the Akt inhibitor did not lower Erk (it rose slightly, +0.13;
        notebook 01, section 5), so the data give no support for Akt → Erk, just as
        the randomized trial settled section 9. (The drug blocks Akt's activity, not
        its measured level: in the inhibitor cells measured Akt still tracks Erk,
        correlation 0.879.)
    """),

    md("""
        ## Summary

        A causal graph is a program that generates the data, one table per node:

        1. **Missing arrows are claims:** the Berkeley graph claims gender and
           admission are independent within departments; the test rejects it
           (p = 0.005), only because department A admitted women more often.
        2. **An intervention is graph surgery:** cutting the arrow into treatment gives
           open surgery 0.833 against puncture 0.779 (+5.3 points), where seeing gave
           -4.6.
        3. **Fork:** comparing within stone size shuts the back door, so the
           observational data give the doing answer.
        4. **Collider:** selecting low-weight babies creates an association: defects
           equal overall (0.020), but 0.061 vs 0.126 among simulated low-weight babies;
           in the 1991 births the ratio falls from 1.13 to 0.93.
        5. *(at home)* **Hidden cause:** age and 8 recorded risks leave a risk ratio
           of 0.69 where the randomized trial found 0.98: proxies cannot shut the
           back door.
        6. *(at home)* **Direction:** Erk → Akt and Akt → Erk fit the 853 cells equally
           well as linear Gaussian models (log-likelihood -634.2 both ways); an
           experiment decides.

        Comparing within a group is right for a fork, changes the question for a chain,
        and creates bias for a collider: the arrows decide. Notebook 03 meets the three
        datasets of Part 1 and builds and tests their graphs.
    """),
]
