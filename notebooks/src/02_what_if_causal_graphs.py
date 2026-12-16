"""Notebook 02 (sections 3_ and 4_, Answering "What If?" with Causal Graphs).

In the order of the slides: the claim of the Berkeley graph (Example 2); the
kidney-stone tables written into pgmpy, the tables as a simulator (from the slide),
seeing versus doing (from the slide), graph surgery with pgmpy (answering Example 1);
why adjusting for stone size was right (a fork / back door) and restricting to small
babies wrong (Example 3: a collider, simulated and in 1991 births); one rule
(d-separation) on the three graphs; and why 8 recorded risks could not shut the back
door in hormone therapy (Example 4: NHANES vs. WHI RCT).
"""
from _cells import code, exercise, md, slide

TITLE = 'Answering "What If?" with Causal Graphs'
ABOUT = """
A causal graph is a model of how the data were generated. In the order of the slides,
this notebook lists the claim of the Berkeley graph (Example 2), gives each arrow of the
kidney-stone graph (data: Charig et al., *BMJ* 1986) its strength with one table per node, runs
the tables as a program, and intervenes—in the program and with pgmpy's do-operator—
answering Example 1. Then it shows why adjusting for stone size was right and restricting
to small babies wrong (a back door and a collider), applies one rule ($d$-separation) to
the three graphs, and ends with a hidden cause that recorded proxies cannot remove
(Example 4: NHANES hormone therapy vs. the WHI randomized trial). Live in the session
(about 8 minutes): sections 1, 5 and 8; section 5 needs sections 2-3 run first. The rest
is take-home (about 20 minutes).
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
        ## 1. Every missing arrow is a claim *(live, 1 min)*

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
        from pgmpy.estimators.CITests import chi_square

        u = pd.read_csv("../data/ucb_admissions.csv")
        applicants = u.loc[u.index.repeat(u.n)].rename(
            columns={"female": "Gender", "department": "Department", "admitted": "Admitted"})
        chi2, p, dof = chi_square(X="Gender", Y="Admitted", Z=["Department"],
                                  data=applicants, boolean=False)
        print(f"chi2 = {chi2:.1f}, df = {dof}, p = {p:.3f}")
    '''),
    md("""
        The test rejects exact independence, entirely because department A admitted
        women *more* often than men (82% vs. 62%); without department A, p = 0.85. So
        there is no sign of bias against women (within departments women did 1.8 points
        better on average, notebook 01, section 2), but "no direct effect at all" is not
        exactly true. Notebook 03 tests every claim of a larger graph at once.
    """),

    md("""
        ## 2. Quantifying the arrows: one table per node *(take-home; run sections 2-3 before section 5)*

        Section 1 used only the shape of a graph. Each arrow also has a strength:
        one table per node, its distribution given its parents. These are the tables
        of the kidney-stone graph from the slides (Stone size $\\rightarrow$ Treatment,
        Stone size $\\rightarrow$ Success, Treatment $\\rightarrow$ Success), from the
        700 patients of Charig et al. (*BMJ* 1986, Tables I–II; reused by Julious and
        Mullee, *BMJ* 1994):
        for example 263 of the 343 large-stone patients got open surgery `A`, so
        $P(T{=}A \\mid \\text{large}) = .767$. Here we write them into pgmpy by hand;
        notebook 05 learns tables like these from data (the census network).
    """),
    code('''
        sizes = {"size": ["small", "large"]}
        p_size = TabularCPD("size", 2, [[0.510], [0.490]], state_names=sizes)
        p_treat = TabularCPD("treatment", 2, [[0.244, 0.767],    # A (open surgery)
                                              [0.756, 0.233]],   # B (small puncture)
                             evidence=["size"], evidence_card=[2],
                             state_names={"treatment": ["A", "B"], **sizes})
        p_succ = TabularCPD("success", 2, [[0.069, 0.133, 0.270, 0.312],   # success = 0
                                           [0.931, 0.867, 0.730, 0.688]],  # success = 1
                            evidence=["size", "treatment"], evidence_card=[2, 2],
                            state_names={"success": [0, 1], "treatment": ["A", "B"], **sizes})

        kidney = DiscreteBayesianNetwork(
            [("size", "treatment"), ("size", "success"), ("treatment", "success")])
        kidney.add_cpds(p_size, p_treat, p_succ)
        for node in ["size", "treatment", "success"]:
            print(kidney.get_cpds(node).to_dataframe(), end="\\n\\n")
    '''),
    exercise(
        """Multiply the three tables to get $P(Z{=}\\text{large}, T{=}A, R{=}1)$
        (a large-stone patient who got open surgery and was stone-free at 3 months) and compare it
        with the share of such patients in the data (192 of 700). Use
        `kidney.get_cpds(node).get_value(**state)`.""",
        '''
        cpd = {node: kidney.get_cpds(node) for node in ["size", "treatment", "success"]}
        print(f"share in the data: {192 / 700:.4f}")
        # Exercise: P(large) * P(A | large) * P(success = 1 | large, A)
        ''',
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
        ## 3. A causal graph is a simulator *(take-home; run before section 5)*

        The graph with its tables is a recipe: one line per node, parents first, with
        the probabilities of the tables above. The formula for `ok` reproduces the
        four success rates of the last table. The code is the slide's:
    """),
    slide("3_", "A Causal Graph Is a Simulator"),
    md("""
        Simpson's paradox comes back: open surgery (A) succeeds less often overall
        (0.78 vs 0.83), although it beats puncture (B) for both small and large
        stones. Nothing in the code is paradoxical: open surgery got mostly large
        stones.
    """),

    md("""
        ## 4. Seeing filters, doing rewrites *(take-home)*

        *Seeing* keeps the rows of patients who actually received open surgery.
        *Doing* replaces the treatment line, so everyone gets open surgery, and
        reruns the rest unchanged (the code on the slide):
    """),
    slide("3_", "Seeing Filters, Doing Rewrites"),
    exercise(
        """Intervene the other way: everyone gets small puncture (`open_do = False`).
        Which procedure has the higher success rate under intervention, and by how much?""",
        '''
        open_do = np.full(n, True)  # <- everyone gets puncture B (False) instead
        ok_do = coin(p_ok[large*1, open_do*1])
        print(f"doing:  {ok_do.mean():.2f}")
        ''',
        '''
        open_do = np.full(n, False)  # do(T = B)
        ok_do = coin(p_ok[large*1, open_do*1])
        print(f"doing:  {ok_do.mean():.2f}")
        ''',
        """$P(R \\mid do(B)) \\approx 0.78$ against $P(R \\mid do(A)) \\approx 0.83$:
        open surgery beats puncture by 5.4 points—roughly a mirror flip of seeing
        (A 0.78, B 0.83), because under the intervention both procedures face the
        same population mix of stone sizes."""),

    md("""
        ## 5. An intervention is graph surgery *(live, 3 min)*

        Assigning treatment ourselves cuts every arrow into it; stone sizes and
        clinical response stay as they were. `DAG.do` performs the surgery on the
        graph, and `CausalInference` answers do-queries from the tables of section 2
        (run sections 2-3 first):
    """),
    code('''
        print("observed:     ", sorted(kidney.edges()))
        print("do(treatment):", sorted(kidney.do(["treatment"]).edges()))
        doing = CausalInference(kidney).query(
            ["success"], do={"treatment": "A"}, show_progress=False)
        print(f"P(success = 1 | do(treatment = A)) = {doing.get_value(success=1):.3f}")
    '''),
    exercise(
        """Example 1's what-if: how much better is open surgery (A) than puncture (B)?
        Ask pgmpy what happens under `do(treatment = "B")`, and take the difference.""",
        '''
        inference = CausalInference(kidney)
        all_A = inference.query(["success"], do={"treatment": "A"}, show_progress=False).get_value(success=1)
        all_B = 0  # <- the same query with treatment = "B"
        print(f"everyone A: {all_A:.3f}, everyone B: {all_B:.3f}, difference (A - B) {all_A - all_B:+.3f}")
        ''',
        '''
        inference = CausalInference(kidney)
        all_A = inference.query(["success"], do={"treatment": "A"}, show_progress=False).get_value(success=1)
        all_B = inference.query(["success"], do={"treatment": "B"}, show_progress=False).get_value(success=1)
        print(f"everyone A: {all_A:.3f}, everyone B: {all_B:.3f}, difference (A - B) {all_A - all_B:+.3f}")
        ''',
        """0.833 against 0.779: open surgery beats puncture by +5.3 pp from the
        3-decimal rounded tables (+5.4 pp from the exact counts in notebook 01). The
        naive model of notebook 01 said puncture was 4.6 points better. The graph said
        which table to cut (how patients came to each procedure, $P(T \\mid Z)$) and
        which to keep."""),
    exercise(
        """*(take-home)* Compute the same numbers by hand with the truncated
        factorization: drop the table for treatment and average
        $P(R{=}1 \\mid Z, T{=}t)$ over $P(Z)$ for `t = "A"` and `t = "B"`.""",
        '''
        for t in ["A", "B"]:
            by_hand = 0  # <- sum over z of P(z) * P(success = 1 | z, treatment = t); use p_size, p_succ
            print(f"do(treatment = {t}), by hand: {by_hand:.3f}")
        ''',
        '''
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
        only parent of treatment.
    """),
    exercise(
        """*(take-home)* Make treatment ignore stone size (a fair coin assigns A vs B)
        and rerun the simulator. Does open surgery still look worse overall?""",
        '''
        open_rct = coin(np.where(large, 0.767, 0.244))  # <- make treatment ignore stone size
        ok_rct = coin(p_ok[large*1, open_rct*1])
        print(f"open (A):     {ok_rct[open_rct].mean():.2f}")
        print(f"puncture (B): {ok_rct[~open_rct].mean():.2f}")
        ''',
        '''
        open_rct = coin(0.5)  # a fair coin decides, whatever the stone size
        ok_rct = coin(p_ok[large*1, open_rct*1])
        print(f"open (A):     {ok_rct[open_rct].mean():.2f}")
        print(f"puncture (B): {ok_rct[~open_rct].mean():.2f}")
        ''',
        """Now open surgery wins (0.83 vs 0.78), matching the do-queries above.
        Randomization cuts the arrow from stone size to treatment so both arms receive
        the same case mix."""),

    md("""
        ## 6. Fork: why adjusting for stone size was right *(take-home)*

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
        ## 7. Collider: why restricting to small babies was wrong *(take-home)*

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
        have half the defect rate (about 6% vs 13%): a small baby needs a reason, and
        if the mother smoked, smoking already explains it. Selecting on the collider
        created the association."""),
    md("""
        The same pattern in the real births of 1991 (NCHS; 2.87 million births with
        all 22 anomaly boxes recorded; non-smokers first). Full case study:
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
        ## 8. One rule, three graphs *(live, 4 min)*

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
    exercise(
        """For each graph, first write down whether association can flow between
        the two ends, with and without conditioning on the middle node; then check
        with `graph.is_dconnected(a, b, observed=z)`.""",
        '''
        motifs = {"fork (Example 1)": (DAG([("size", "treatment"), ("size", "success")]),
                                       "treatment", "success", "size"),
                  "chain (Example 2)": (berkeley, "Gender", "Admitted", "Department"),
                  "collider (Example 3)": (DAG([("smoker", "low_weight"), ("defect", "low_weight")]),
                                           "smoker", "defect", "low_weight")}
        # Exercise: your guess first, then check each graph without and with its middle node
        ''',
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
        ## 9. Hidden cause: why eight recorded risks were not enough *(take-home)*

        Example 4 (notebook 01, section 4). In the 1990s, large observational cohorts
        adjusted for confounders and reported about half as much major coronary heart
        disease among hormone users (Nurses' Health Study, *NEJM* 1996: RR 0.60 with
        estrogen alone, 0.39 with estrogen plus progestin). Then the
        Women's Health Initiative randomized 16,608 women to estrogen plus progestin
        or placebo (Rossouw et al., *JAMA* 2002) and found *higher* coronary heart disease (HR 1.29, 95% CI 1.02–1.63)
        and no mortality benefit (all-cause HR 0.98, 95% CI 0.82–1.18); its
        estrogen-alone trial found none either (HR 1.04; Anderson et al., *JAMA* 2004).
        (For the Nurses' Health Study itself, Hernán et al., *Epidemiology* 2008,
        traced most of the gap to timing: analysed as a trial of new users, it agrees
        with the WHI.)

        Here are 1,017 women aged 50–79 from NHANES 1999–2002 linked to 15-year
        mortality (`../data/hormone_therapy.csv`; full study in
        `../appendix/05_hormone_therapy.ipynb`). Poisson regression with robust SEs
        estimates the risk ratio (RR) of 15-year all-cause death:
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
    exercise(
        """Now adjust for `age` + `RISK` (5 clinical risk factors), and then add
        `SOCIAL` (3 social proxies: `college` (some college or more), `low_income`,
        `white`). Does
        conditioning on all 8 recorded proxies reach the WHI trial's null (HR 0.98)?""",
        '''
        for label, cols in [("crude", []), ("+ age & 5 health risks", ["age"] + RISK)]:
            # <- also add ("+ 3 social proxies (8 total)", ["age"] + RISK + SOCIAL)
            rr, lo, hi = rr_ci(cols)
            print(f"{label:26s} RR = {rr:.2f} (95% CI {lo:.2f}-{hi:.2f})")
        ''',
        '''
        rows = []
        for label, cols in [("crude", []),
                            ("+ age & 5 health risks", ["age"] + RISK),
                            ("+ 3 social proxies (8 total)", ["age"] + RISK + SOCIAL)]:
            rr, lo, hi = rr_ci(cols)
            rows.append((label, rr, lo, hi))
            print(f"{label:26s} RR = {rr:.2f} (95% CI {lo:.2f}-{hi:.2f})")
        rows.append(("WHI randomized trial", 0.98, 0.82, 1.18))

        fig, ax = plt.subplots(figsize=(6.2, 2.5))
        ax.axvline(1.0, color="#334155", ls="--", lw=1)
        for i, (lbl, rr, lo, hi) in enumerate(rows):
            col = "#0F766E" if "WHI" in lbl else "#DC2626" if "8 total" in lbl else "#64748B"
            ax.plot([lo, hi], [i, i], color=col, lw=2.2)
            ax.scatter([rr], [i], color=col, s=48, zorder=3)
        ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows],
               xlabel="All-cause mortality: NHANES 15-y RR, WHI HR (mean 5.2 y), 95% CI", xlim=(0.35, 1.35))
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        ''',
        """Adjusting for age and 5 health risk factors moves the RR from 0.55 to 0.73;
        adding 3 social proxies leaves it at 0.69 (95% CI 0.54–0.89)—still
        showing an illusory 31% survival benefit when the WHI randomized trial found
        none (HR 0.98). Conditioning on noisy proxies of unmeasured health-seeking
        behavior weakens the back door, but cannot shut it. From here on, such a
        hidden common cause is drawn as a dashed bidirected edge $\\leftrightarrow$;
        how strong one would have to be to overturn an estimate is the sensitivity
        analysis of notebook 06."""),

    md("""
        ## 10. What data alone cannot settle *(take-home)*

        Two limits of observational data, on the common examples. A hidden common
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
        the WHI trial settled section 9.
    """),

    md("""
        ## Take-home

        A causal graph is a program that generates the data, one table per node. Its
        missing arrows are claims, read off with $d$-separation: chains and forks are
        blocked by conditioning, colliders are opened by it. An intervention replaces
        one mechanism and keeps the rest. Seeing and doing differ when a back door is
        open; comparing within levels of the common cause shuts it, but only if that
        cause was measured accurately—proxies alone leave the back door partly open.
        Where the data cannot decide (a hidden cause, the direction of an arrow), an
        experiment or domain knowledge must.
        The same move, comparing within a group, is right for a fork, changes the
        question for a chain, and creates bias for a collider: the arrows decide.
    """),
]
