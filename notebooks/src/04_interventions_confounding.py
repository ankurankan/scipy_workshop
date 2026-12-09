"""Notebook 04 (section 4, Interventions and Confounding): seeing vs doing.

Interventions in the simulator (from the slides), graph surgery and do-queries
with pgmpy, back-door adjustment sets, a hidden common cause that defeats
adjustment, and (take-home) Cornfield's question as an E-value.
"""
from _cells import code, exercise, md, slide

TITLE = "Interventions and Confounding"
ABOUT = """
*Seeing* filters the data; *doing* changes the mechanism that sets a variable.
This notebook intervenes in the smoking simulator, does the same with
pgmpy's do-operator, finds the back door that makes the two differ, and shows
what happens when the back door runs through a variable nobody recorded. About
20 minutes, take-home.
"""
SLIDE_SECTIONS = ["3_", "4_"]

CELLS = [
    code('''
        import numpy as np
        import pandas as pd
        from pgmpy.base import DAG
        from pgmpy.identification import Adjustment
        from pgmpy.inference import CausalInference
        from pgmpy.models import DiscreteBayesianNetwork
    '''),

    md("""
        ## 1. Seeing filters, doing rewrites

        The smoking simulator from the previous notebook (one line per node):
    """),
    slide("3_", "A Causal Graph Is a Simulator"),
    md("""
        *Seeing* keeps the rows of the smokers. *Doing* replaces the smoking line, so
        everyone smokes, and reruns the rest unchanged (the code on the slide):
    """),
    slide("4_", "Seeing Filters, Doing Rewrites"),
    exercise(
        """Intervene the other way: nobody smokes. Does smoking raise or lower the
        death rate under intervention, and by how much?""",
        '''
        smoke = np.full(n, True)  # <- nobody smokes instead
        died = coin(0.121 + 0.734*old + 0.061*smoke - 0.059*old*smoke)
        print(f"doing:  {died.mean():.2f}")
        ''',
        '''
        smoke = np.full(n, False)  # do(S = no)
        died = coin(0.121 + 0.734*old + 0.061*smoke - 0.059*old*smoke)
        print(f"doing:  {died.mean():.2f}")
        ''',
        """$P(D \\mid do(\\text{no})) \\approx 0.26$ against $P(D \\mid do(\\text{yes}))
        \\approx 0.31$ (0.256 and 0.306 from the tables): smoking adds about 5 points.
        Seeing said the opposite (smokers 7.5 points less likely to die), because the
        women who *did* smoke were mostly under 65."""),

    md("""
        ## 2. Graph surgery with pgmpy

        An intervention cuts every arrow into the treated variable. `DAG.do` performs
        the surgery; `CausalInference` answers do-queries from the fitted tables.
    """),
    code('''
        w = pd.read_csv("../data/whickham.csv")
        women = w.loc[w.index.repeat(w.n)].drop(columns="n").reset_index(drop=True)
        whickham = DiscreteBayesianNetwork(
            [("age", "smoker"), ("age", "died"), ("smoker", "died")])
        whickham.fit(women)

        print("observed:  ", sorted(whickham.edges()))
        print("do(smoker):", sorted(whickham.do(["smoker"]).edges()))
        doing = CausalInference(whickham).query(
            ["died"], do={"smoker": 1}, show_progress=False)
        print(f"P(died = 1 | do(smoker = 1)) = {doing.get_value(died=1):.3f}")
    '''),
    exercise(
        """Compute the same number by hand with the truncated factorization: drop the
        table for smoking and average $P(D \\mid A, S{=}1)$ over $P(A)$.""",
        '''
        p_age = whickham.get_cpds("age")
        p_died = whickham.get_cpds("died")
        # Exercise: sum over a of P(a) * P(died = 1 | a, smoker = 1)
        ''',
        '''
        p_age = whickham.get_cpds("age")
        p_died = whickham.get_cpds("died")
        by_hand = sum(p_age.get_value(age=a)
                      * p_died.get_value(died=1, age=a, smoker=1)
                      for a in ["18-64", "65+"])
        print(f"by hand: {by_hand:.3f}")  # .816 x .182 + .184 x .857
        ''',
        """$0.816 \\times 0.182 + 0.184 \\times 0.857 = 0.306$. The intervention keeps the
        population's mix of ages and the body's response; only the habits of each
        generation, $P(S \\mid A)$, are gone."""),

    md("""
        ## 3. Finding the back door

        Seeing and doing differ because association also flows along the back-door
        path Smoking $\\leftarrow$ Age $\\rightarrow$ Death. An
        *adjustment set* blocks every back-door path without touching the causal
        paths. pgmpy finds them from the graph alone, using the variables' roles.
    """),
    code('''
        smoking_graph = DAG(whickham.edges(), roles={"exposures": "smoker", "outcomes": "died"})
        sets, found = Adjustment(variant="all").identify(smoking_graph)
        print("adjustment sets:", [d.get_role_dict()["adjustment"] for d in sets])
    '''),
    exercise(
        """The (illustrative) income graph from the slides: which sets of variables
        must we adjust for to estimate the effect of Education on Income?""",
        '''
        income = DAG([("Age", "Education"), ("Age", "Income"),
                      ("Education", "Occupation"), ("Education", "Income"),
                      ("Sex", "Occupation"), ("Sex", "Income"),
                      ("Occupation", "Income")],
                     roles={"exposures": "Education", "outcomes": "Income"})
        # Exercise: all adjustment sets for Education -> Income
        ''',
        '''
        income = DAG([("Age", "Education"), ("Age", "Income"),
                      ("Education", "Occupation"), ("Education", "Income"),
                      ("Sex", "Occupation"), ("Sex", "Income"),
                      ("Occupation", "Income")],
                     roles={"exposures": "Education", "outcomes": "Income"})
        sets, found = Adjustment(variant="all").identify(income)
        print("adjustment sets:", [d.get_role_dict()["adjustment"] for d in sets])
        ''',
        """{Age} or {Age, Sex}. Age shuts the only back door (Education
        $\\leftarrow$ Age $\\rightarrow$ Income). Occupation is in neither set: it
        lies on a causal path, and it is a collider between Education and Sex, so
        adjusting for it removes part of the effect *and* opens a non-causal path.
        Which variables to adjust for is the topic of the Identification block."""),

    md("""
        ## 4. When the back door is hidden

        Fisher's objection (1958), as a simulation. Add a variable nobody recorded: a
        gene that makes smoking more likely and death more likely. In this world
        smoking itself does **nothing**: there is no arrow Smoking $\\rightarrow$
        Death. Ages and smoking rates are those of the Whickham women.
    """),
    code('''
        rng = np.random.default_rng(3)
        old = coin(0.18)
        gene = coin(0.30)                                                # never recorded
        smoke = coin(np.where(old, 0.21, 0.50) * np.where(gene, 1.6, 0.74))
        died = coin(0.10 + 0.73*old + 0.15*gene)                         # no smoking term


        def death_rate_if(s):
            """Death rate if we set smoking to `s` for everyone."""
            return coin(0.10 + 0.73*old + 0.15*gene + 0*s).mean()


        print(f"smoking: {smoke[~old].mean():.2f} under 65, {smoke[old].mean():.2f} at 65+")
        print(f"seeing (smoker - non-smoker): {died[smoke].mean() - died[~smoke].mean():+.3f}")
        print(f"doing  (smoker - non-smoker): "
              f"{death_rate_if(np.full(n, True)) - death_rate_if(np.full(n, False)):+.3f}")
    '''),
    exercise(
        """Adjust for age, the variable we do have: compare smokers with non-smokers
        within each age group, and average the two differences weighted by how common
        each group is. Does it recover the doing effect?""",
        '''
        strata = {"under 65": ~old, "65+": old}
        # Exercise: sum over groups of P(group) * (death | smoker, group - death | non-smoker, group)
        ''',
        '''
        strata = {"under 65": ~old, "65+": old}
        adjusted = sum(g.mean() * (died[smoke & g].mean() - died[~smoke & g].mean())
                       for g in strata.values())
        print(f"adjusted for age (smoker - non-smoker): {adjusted:+.3f}")
        ''',
        """Adjusting for age gives about $+0.05$, the same as in the real Whickham
        data, although here smoking does nothing (the doing difference is zero up to
        simulation noise). Within each age group the smokers carry the gene more
        often. The back door Smoking $\\leftarrow$ Gene $\\rightarrow$ Death stays
        open, and no analysis of the recorded variables can shut it: the recorded
        data cannot tell this world from one where smoking kills. That was Fisher's
        point, and why randomization, or a sensitivity analysis, matters."""),

    md("""
        ## 5. Take-home: how strong would a hidden cause have to be?

        Cornfield (1959) answered Fisher's gene without measuring it. A modern version
        is the *E-value* (VanderWeele and Ding, *Annals of Internal Medicine* 2017):
        the minimum strength, as a risk ratio with both treatment and outcome, that a
        hidden common cause needs to fully explain an observed risk ratio $RR$:
        $E = RR + \\sqrt{RR\\,(RR - 1)}$.
    """),
    exercise(
        """Compute the E-value for smoking and lung cancer ($RR \\approx 9$) and for
        smoking and infant death in all 1991 births ($RR = 1.54$).""",
        '''
        def e_value(rr):
            """Minimum confounder strength (risk-ratio scale) that explains rr away."""
            # Exercise: implement the formula above
            return float("nan")


        for label, rr in [("lung cancer", 9), ("infant death", 1.54)]:
            print(f"{label}: RR = {rr}, E-value = {e_value(rr):.1f}")
        ''',
        '''
        def e_value(rr):
            """Minimum confounder strength (risk-ratio scale) that explains rr away."""
            return rr + np.sqrt(rr * (rr - 1))


        for label, rr in [("lung cancer", 9), ("infant death", 1.54)]:
            print(f"{label}: RR = {rr}, E-value = {e_value(rr):.1f}")
        ''',
        """Fisher's gene would need risk ratios of 17.5 with both smoking and lung
        cancer: no known factor comes close, so the conclusion is robust. For infant
        death a hidden cause with risk ratios of 2.5 would suffice, a far weaker
        requirement. Part 2 of the workshop (estimation and sensitivity) does this for our own
        estimates."""),

    md("""
        ## Take-home

        An intervention replaces one mechanism and keeps the rest. Seeing and doing
        differ when a back door is open; adjusting for the right variables shuts it,
        but only for variables that were recorded.
    """),
]
