"""Notebook 04 (section 4, Interventions and Confounding): seeing vs doing.

Interventions in the simulator (from the slides), graph surgery and do-queries
with pgmpy, back-door adjustment sets, a hidden common cause that defeats
adjustment, and (take-home) Cornfield's question as an E-value.
"""
from _cells import code, exercise, md, slide

TITLE = "Interventions and Confounding"
ABOUT = """
*Seeing* filters the data; *doing* changes the mechanism that sets a variable.
This notebook intervenes in the kidney-stone simulator, does the same with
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

        The kidney-stone simulator from the previous notebook (one line per node):
    """),
    slide("3_", "A Causal Graph Is a Simulator"),
    md("""
        *Seeing* keeps the rows where the treatment was A. *Doing* replaces the
        treatment line, so everyone gets A, and reruns the rest unchanged (the code
        on the slide):
    """),
    slide("4_", "Seeing Filters, Doing Rewrites"),
    exercise(
        """Intervene the other way: give everyone treatment B. Which treatment is
        better under intervention, and by how much?""",
        '''
        A = np.full(n, True)  # <- give everyone B instead
        rec = coin(0.69 + 0.18*small + 0.04*A + 0.02*small*A)
        print(f"doing:  {rec.mean():.2f}")
        ''',
        '''
        A = np.full(n, False)  # do(T = B)
        rec = coin(0.69 + 0.18*small + 0.04*A + 0.02*small*A)
        print(f"doing:  {rec.mean():.2f}")
        ''',
        """$P(R \\mid do(B)) = 0.78$ against $P(R \\mid do(A)) = 0.83$: A is better by
        5 points. Seeing said the opposite (B better by 5 points), because the
        patients who *got* A were mostly large-stone cases."""),

    md("""
        ## 2. Graph surgery with pgmpy

        An intervention cuts every arrow into the treated variable. `DAG.do` performs
        the surgery; `CausalInference` answers do-queries from the fitted tables.
    """),
    code('''
        k = pd.read_csv("../data/kidney_stones.csv")
        patients = k.loc[k.index.repeat(k.n)].drop(columns="n").reset_index(drop=True)
        kidney = DiscreteBayesianNetwork(
            [("size", "treatment"), ("size", "success"), ("treatment", "success")])
        kidney.fit(patients)

        print("observed:      ", sorted(kidney.edges()))
        print("do(treatment): ", sorted(kidney.do(["treatment"]).edges()))
        doing = CausalInference(kidney).query(
            ["success"], do={"treatment": "A"}, show_progress=False)
        print(f"P(success = 1 | do(treatment = A)) = {doing.get_value(success=1):.2f}")
    '''),
    exercise(
        """Compute the same number by hand with the truncated factorization: drop the
        table for treatment and average $P(R \\mid S, T{=}A)$ over $P(S)$.""",
        '''
        p_size = kidney.get_cpds("size")
        p_success = kidney.get_cpds("success")
        # Exercise: sum over s of P(s) * P(success = 1 | s, A)
        ''',
        '''
        p_size = kidney.get_cpds("size")
        p_success = kidney.get_cpds("success")
        by_hand = sum(p_size.get_value(size=s)
                      * p_success.get_value(success=1, size=s, treatment="A")
                      for s in ["small", "large"])
        print(f"by hand: {by_hand:.2f}")  # .51 x .93 + .49 x .73
        ''',
        """$0.51 \\times 0.93 + 0.49 \\times 0.73 = 0.83$. The intervention keeps
        nature's mix of stone sizes and the body's response; only the doctor's rule,
        $P(T \\mid S)$, is gone."""),

    md("""
        ## 3. Finding the back door

        Seeing and doing differ because association also flows along the back-door
        path Treatment $\\leftarrow$ Stone size $\\rightarrow$ Recovery. An
        *adjustment set* blocks every back-door path without touching the causal
        paths. pgmpy finds them from the graph alone, using the variables' roles.
    """),
    code('''
        kidney_graph = DAG(kidney.edges(), roles={"exposures": "treatment", "outcomes": "success"})
        sets, found = Adjustment(variant="all").identify(kidney_graph)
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

        Add a variable nobody recorded: frailty. Frail patients are more likely to
        get A (doctors judge them too weak for B) and recover less often, whatever
        the treatment. The treatment effect itself is unchanged: A adds 4 points for
        large and 6 points for small stones.
    """),
    code('''
        rng = np.random.default_rng(3)
        small = coin(0.51)
        frail = coin(0.30)                                              # never recorded
        A = coin(np.where(small, 0.24, 0.77) * np.where(frail, 1.2, 0.9))
        rec = coin(0.69 + 0.18*small + 0.04*A + 0.02*small*A - 0.25*frail)


        def recovery_if(a):
            """Recovery rate if we set the treatment to `a` for everyone."""
            return coin(0.69 + 0.18*small + 0.04*a + 0.02*small*a - 0.25*frail).mean()


        print(f"seeing (A - B): {rec[A].mean() - rec[~A].mean():+.3f}")
        print(f"doing  (A - B): {recovery_if(np.full(n, True)) - recovery_if(np.full(n, False)):+.3f}")
    '''),
    exercise(
        """Adjust for stone size, the variable we do have: compare A with B within
        small and within large stones, and average the two differences weighted by
        how common each size is. Does it recover the doing effect?""",
        '''
        strata = {"small": small, "large": ~small}
        # Exercise: sum over sizes of P(size) * (recovery | A, size - recovery | B, size)
        ''',
        '''
        strata = {"small": small, "large": ~small}
        adjusted = sum(s.mean() * (rec[A & s].mean() - rec[~A & s].mean())
                       for s in strata.values())
        print(f"adjusted for size (A - B): {adjusted:+.3f}")
        ''',
        """Adjusting for size gives $+0.007$: A looks useless, although it truly adds
        5 points. Within each stone size, the A patients are frailer. The back door
        Treatment $\\leftarrow$ Frailty $\\rightarrow$ Recovery stays open, and no
        analysis of the recorded variables can shut it. That is why randomization,
        or a sensitivity analysis, matters."""),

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
        requirement. The Estimation and Sensitivity block does this for our own
        estimates."""),

    md("""
        ## Take-home

        An intervention replaces one mechanism and keeps the rest. Seeing and doing
        differ when a back door is open; adjusting for the right variables shuts it,
        but only for variables that were recorded.
    """),
]
