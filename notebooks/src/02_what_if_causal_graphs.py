"""Notebook 02 (sections 3_ and 4_, Answering "What If?" with Causal Graphs).

In the order of the slides: the claims of the income graph; the kidney-stone tables
written into pgmpy, the tables as a simulator (from the slide), seeing versus doing
(from the slide), graph surgery with pgmpy (answering Example 1); why adjusting for
stone size was right (a fork / back door) and restricting to small babies wrong (a
collider, simulated and in 1991 births); d-separation on the income graph; why 8
recorded proxies could not shut the back door in hormone therapy (NHANES vs. WHI
RCT); and Fisher's hidden-gene simulation.
"""
from _cells import code, exercise, md, slide

TITLE = 'Answering "What If?" with Causal Graphs'
ABOUT = """
A causal graph is a model of how the data were generated. In the order of the slides,
this notebook lists the claims of the income graph, gives each arrow of the kidney-stone
graph (Charig et al., *BMJ* 1986) its strength with one table per node, runs the tables
as a program, and intervenes—in the program and with pgmpy's do-operator—answering
Example 1. Then it shows why adjusting for stone size was right and restricting to small
babies wrong (a back door and a collider), reads paths with $d$-separation, and ends
with real-world proxy failure (NHANES hormone therapy vs. the WHI randomized trial) and
Fisher's hidden gene. Live in the session (about 8 minutes): sections 1, 5 and 8;
section 5 needs sections 2-3 run first. The rest is take-home (about 25 minutes).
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

        Section 1 used only the shape of a graph. Each arrow also has a strength:
        one table per node, its distribution given its parents. These are the tables
        of the kidney-stone graph from the slides (Stone size $\\rightarrow$ Treatment,
        Stone size $\\rightarrow$ Success, Treatment $\\rightarrow$ Success), from the
        700 patients of Charig et al. (*BMJ* 1986; Julious and Mullee, *BMJ* 1994):
        for example 263 of the 343 large-stone patients got open surgery `A`, so
        $P(T{=}A \\mid \\text{large}) = .767$. Here we write them into pgmpy by hand;
        notebook 05 learns them from the data.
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
        (a large-stone patient who got open surgery and recovered) and compare it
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
        four recovery rates of the last table. The code is the slide's:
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
        ok_do = coin(0.867 - 0.179*large + 0.064*open_do - 0.022*large*open_do)
        print(f"doing:  {ok_do.mean():.2f}")
        ''',
        '''
        open_do = np.full(n, False)  # do(T = B)
        ok_do = coin(0.867 - 0.179*large + 0.064*open_do - 0.022*large*open_do)
        print(f"doing:  {ok_do.mean():.2f}")
        ''',
        """$P(R \\mid do(B)) \\approx 0.78$ against $P(R \\mid do(A)) \\approx 0.83$:
        open surgery beats puncture by 5.4 points—an exact mirror flip of seeing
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
        which table to cut (hospital triage $P(T \\mid Z)$) and which to keep."""),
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
        ok_rct = coin(0.867 - 0.179*large + 0.064*open_rct - 0.022*large*open_rct)
        print(f"open (A):     {ok_rct[open_rct].mean():.2f}")
        print(f"puncture (B): {ok_rct[~open_rct].mean():.2f}")
        ''',
        '''
        open_rct = coin(0.5)  # a fair coin decides, whatever the stone size
        ok_rct = coin(0.867 - 0.179*large + 0.064*open_rct - 0.022*large*open_rct)
        print(f"open (A):     {ok_rct[open_rct].mean():.2f}")
        print(f"puncture (B): {ok_rct[~open_rct].mean():.2f}")
        ''',
        """Now open surgery wins (0.83 vs 0.78), matching the do-queries above.
        Randomization cuts the arrow from stone size to treatment so both arms receive
        the same case mix."""),

    md("""
        ## 6. Example 1 (fork): why adjusting for stone size was right *(take-home)*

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
        Seeing makes open surgery look 4.6 points worse; doing says it is 5.4 points
        better. Conditioning on stone size (the middle of the fork) shuts the back
        door, so observational data recover the doing answer.
    """),

    md("""
        ## 7. Collider: why restricting to small babies was wrong *(take-home)*

        First, the 3.0 million US births of 1991 with the mother's smoking recorded
        (NCHS linked birth/infant death file), as counts by smoking, low birth weight
        (< 2500 g) and death in the first year (Hernández-Díaz, Schisterman and
        Hernán, *AJE* 2006). Conditioning on low birth weight makes smoking look
        protective:
    """),
    slide("4_", "When Adjusting Breaks It: Low Birth Weight"),
    exercise(
        """Fit the same regression on *all* babies, without conditioning on birth
        weight. Does smoking still look protective?""",
        '''
        fit_bw = smf.wls("died ~ smoker", data=low, weights=low.n).fit()  # <- use all babies: b, b.n
        base, diff = fit_bw.params
        print(f"per 1000: {1000 * base:.1f} vs {1000 * (base + diff):.1f}, "
              f"RR = {(base + diff) / base:.2f}")
        ''',
        '''
        fit_bw = smf.wls("died ~ smoker", data=b,
                         weights=b.n).fit()
        base, diff = fit_bw.params
        print(f"per 1000: {1000 * base:.1f} vs {1000 * (base + diff):.1f}, "
              f"RR = {(base + diff) / base:.2f}")
        ''',
        """Across all babies, smokers' infants die more often: 11.9 vs 7.7 per 1000,
        relative risk 1.54 (among low-weight babies it was 0.80). Kidney stones needed
        stone size in the comparison; here conditioning on birth weight *creates* the
        bias (though unadjusted RR 1.54 still does not adjust for maternal confounders
        such as age or income)."""),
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
        have half the defect rate (about 6% vs 12%): a small baby needs a reason, and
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
        chain from Age to Occupation."""),

    md("""
        ## 9. When proxies cannot shut the back door: hormone therapy vs. WHI *(take-home)*

        In the 1990s, large observational cohorts adjusted for age and cardiovascular
        risk factors and reported that post-menopausal hormone therapy cut heart
        disease by 40–60% (Nurses' Health Study, *NEJM* 1996: RR 0.39). Then the
        Women's Health Initiative randomized 16,608 women (Rossouw et al., *JAMA*
        2002) and found *higher* coronary heart disease (HR 1.29, 95% CI 1.02–1.63)
        and no mortality benefit (all-cause HR 0.98, 95% CI 0.82–1.18).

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
        `SOCIAL` (3 socioeconomic proxies: `college`, `low_income`, `white`). Does
        conditioning on all 8 recorded proxies reach the WHI trial's null (HR 0.98)?""",
        '''
        for label, cols in [("crude", []), ("+ age & 5 health risks", ["age"] + RISK)]:
            # <- also add ("+ 3 SES proxies (8 total)", ["age"] + RISK + SOCIAL)
            rr, lo, hi = rr_ci(cols)
            print(f"{label:26s} RR = {rr:.2f} (95% CI {lo:.2f}-{hi:.2f})")
        ''',
        '''
        rows = []
        for label, cols in [("crude", []),
                            ("+ age & 5 health risks", ["age"] + RISK),
                            ("+ 3 SES proxies (8 total)", ["age"] + RISK + SOCIAL)]:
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
               xlabel="15-year all-cause mortality RR / HR (95% CI)", xlim=(0.35, 1.35))
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        ''',
        """Adjusting for age and 5 health risk factors moves the RR from 0.55 to 0.73;
        adding 3 socioeconomic proxies leaves it at 0.69 (95% CI 0.54–0.89)—still
        showing an illusory 31% survival benefit when the WHI randomized trial found
        none (HR 0.98). Conditioning on noisy proxies of unmeasured health-seeking
        behavior weakens the back door, but cannot shut it."""),

    md("""
        ## 10. Hidden common causes *(take-home)*

        Fisher's objection (1958), as a simulation. Add an unrecorded common cause
        (e.g., an unmeasured severity factor or Fisher's gene) that raises both
        exposure and outcome while the true causal effect of treatment is **zero**.
    """),
    code('''
        rng = np.random.default_rng(3)
        n = 1_000_000
        coin = lambda p: rng.random(n) < p
        obs_c = coin(0.49)                                                # recorded confounder
        hidden = coin(0.30)                                               # never recorded
        treat = coin(np.where(obs_c, 0.75, 0.25) * np.where(hidden, 1.25, 0.85))
        outcome = coin(0.85 - 0.18*obs_c + 0.12*hidden)                   # zero causal effect of treat


        def outcome_if(t_val):
            """Outcome rate if we set treatment to `t_val` for everyone."""
            return coin(0.85 - 0.18*obs_c + 0.12*hidden + 0*t_val).mean()


        print(f"seeing (treat=1 - treat=0): {outcome[treat].mean() - outcome[~treat].mean():+.3f}")
        print(f"doing  (treat=1 - treat=0): "
              f"{outcome_if(np.full(n, True)) - outcome_if(np.full(n, False)):+.3f}")
    '''),
    exercise(
        """Adjust for the recorded confounder `obs_c`: average the stratum-specific
        differences weighted by `obs_c`'s population share. Does it recover the true
        doing effect (0)?""",
        '''
        strata = {"0": ~obs_c, "1": obs_c}
        # Exercise: sum over strata of P(stratum) * (outcome|treat,stratum - outcome|~treat,stratum)
        ''',
        '''
        strata = {"0": ~obs_c, "1": obs_c}
        adjusted = sum(g.mean() * (outcome[treat & g].mean() - outcome[~treat & g].mean())
                       for g in strata.values())
        print(f"adjusted for recorded confounder: {adjusted:+.3f}")
        ''',
        """Adjusting for the recorded confounder still leaves a spurious positive
        difference (~+0.025) even though the true causal effect is zero! Because
        `hidden` was never recorded, the back door `treat ← hidden → outcome` stays
        open. How strong such a hidden cause would have to be to overturn a real
        estimate is the sensitivity analysis of notebook 06."""),

    md("""
        ## Take-home

        A causal graph is a program that generates the data, one table per node. Its
        missing arrows are claims, read off with $d$-separation: chains and forks are
        blocked by conditioning, colliders are opened by it. An intervention replaces
        one mechanism and keeps the rest. Seeing and doing differ when a back door is
        open; comparing within levels of the common cause shuts it, but only if that
        cause was measured accurately—proxies alone leave the back door partly open.
    """),
]
