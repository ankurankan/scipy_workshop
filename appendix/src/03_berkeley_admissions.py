"""Appendix notebook 03: was Berkeley biased against women? (Berkeley admissions, fall 1973)

The same reversal as the Whickham survey, but the department is a mediator, not a
confounder: the graph decides which table answers which question. Total effect
(no back door) vs controlled direct effect (within departments), identified and
estimated with pgmpy; then a hidden common cause of department and admission
turns the department into a collider and the direct effect is lost.
"""
from _cells import code, md

TITLE = "Was Berkeley Biased Against Women?"
ABOUT = """
In fall 1973, Berkeley's six largest graduate departments admitted 44.5% of the men
who applied and 30.4% of the women, yet within most departments women did as well
as men or better. This notebook draws the causal graph, in which the department is a
*mediator*, and uses it to decide which comparison answers which question: the
overall gap is the total effect of gender, the within-department gap its direct
effect. pgmpy identifies and estimates both, and shows why the direct effect is lost
if something unrecorded, such as the applicants' qualifications, drives both the
choice of department and the decision.
"""

CELLS = [
    md(r"""
        ## 1. The problem

        In the fall of 1973, the six largest graduate departments of the University of
        California, Berkeley admitted 44.5% of the men who applied and 30.4% of the
        women. A gap of this kind across the graduate division prompted the study by
        Bickel, Hammel and O'Connell (*Science* 1975).

        **The question.** Did the admissions committees treat women less favourably
        than men?

        **Why it matters.** If they did, the remedy is to change how the committees
        decide. If they did not, changing the committees fixes nothing, and the cause
        of the gap lies elsewhere.

        **The naive answer.** A predictive model of admission finds gender a strong,
        highly significant predictor: women are 14.2 points less likely to be
        admitted. Read as a statement about causes, it says the committees penalise
        women, and it suggests acting on them: audit the departments, or set targets
        for admitting women. This notebook asks which comparison actually answers the
        question.
    """),
    code('''
        import matplotlib.pyplot as plt
        import networkx as nx
        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf
        from scipy.stats import chi2_contingency

        from pgmpy.base import DAG
        from pgmpy.identification import ID, Adjustment
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.parameter_estimator import DiscreteMLE
    '''),

    md(r"""
        ## 2. The data

        Bickel, Hammel and O'Connell analysed the applications for graduate study at
        Berkeley for the fall 1973 term: for each applicant, the sex recorded on the
        application, the department applied to, and whether the applicant was
        admitted. The file `../data/ucb_admissions.csv` holds the six largest
        departments, as tabulated by Freedman, Pisani and Purves in their textbook
        *Statistics* and shipped with R as `datasets::UCBAdmissions` (copied from
        Rdatasets; see `../data/README.md`). The department names are withheld (A–F).

        The data are counts: one row per gender × department × decision, with `n`
        applicants. Nothing about the applicants' qualifications (grades, test
        scores, letters) is recorded; that matters in Step 8.
    """),
    code('''
        u = pd.read_csv("../data/ucb_admissions.csv")  # one row per female x department x admitted
        u["gender"] = u.female.map({0: "male", 1: "female"})
        print(u.head(4).to_string(index=False))
        print(f"{len(u)} rows; {u.n.sum():,} applicants: "
              f"{u.n[u.female == 0].sum():,} men, {u.n[u.female == 1].sum():,} women")

        counts = u.pivot_table(index=["department", "gender"], columns="admitted",
                               values="n", aggfunc="sum")
        table = pd.DataFrame({"applied": counts.sum(axis=1), "admitted": counts[1]})
        table["rate"] = table.admitted / table.applied
        print(table.unstack("gender").round(3).to_string())
    '''),

    md(r"""
        ## 3. The naive analysis

        The predictive view: how does admission depend on gender? Compare the
        admission rates, test whether the difference could be chance, and fit a linear
        probability model (weighted least squares on the counts, so the coefficient is
        the difference in admission rates).
    """),
    code('''
        overall = u.groupby(["gender", "admitted"]).n.sum().unstack()  # the 2 x 2 table
        for gender in ["male", "female"]:
            admitted, applied = overall.loc[gender, 1], overall.loc[gender].sum()
            print(f"{gender:6s}: {admitted:,} of {applied:,} admitted ({admitted / applied:.1%})")
        print(f"chi-square test of no association: p = {chi2_contingency(overall).pvalue:.0e}")

        naive = smf.wls("admitted ~ female", data=u, weights=u.n).fit()  # each row counts n times
        print(f"admitted ~ female: female coefficient {naive.params['female']:+.3f}")
    '''),
    md(r"""
        1,198 of 2,691 men (44.5%) and 557 of 1,835 women (30.4%) were admitted: a gap
        of 14.2 points that chance cannot explain ($p \approx 10^{-21}$). So far the
        predictive story holds. But admission decisions are made by departments, not
        by the university as a whole. The same comparison within each department:
    """),
    code('''
        rates = table.rate.unstack("gender")[["male", "female"]]
        rates["women - men"] = rates.female - rates.male
        print(rates.round(3).to_string())
        print(f"women admitted more often in {(rates['women - men'] > 0).sum()} of 6 departments")

        within = smf.wls("admitted ~ female + department", data=u, weights=u.n).fit()
        print(f"admitted ~ female + department: female coefficient {within.params['female']:+.3f}")
    '''),
    code('''
        applied = table.applied.unstack("gender")[["male", "female"]]
        p_all = overall[1] / overall.sum(axis=1)  # admission rate, all six departments
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        for dept in rates.index:
            y = rates.loc[dept, ["male", "female"]]
            ax.plot([0, 1], y, color="0.75", zorder=1)
            ax.scatter([0, 1], y, s=applied.loc[dept] / 3, color="0.75", zorder=1)
            nudge = {"C": -0.015, "D": 0.015}.get(dept, 0)  # keep the labels of C and D apart
            ax.annotate(dept, (1.1, y["female"] + nudge), va="center", color="0.35")
        ax.plot([0, 1], p_all[["male", "female"]], color="black", lw=2.5, marker="o")
        ax.annotate("all six", (-0.1, p_all["male"]), va="center", ha="right")
        ax.set(xticks=[0, 1], xticklabels=["men", "women"], xlim=(-0.55, 1.3), ylim=(0, 1),
               ylabel="share admitted", title="grey: one department (area ~ applicants)")
        ax.spines[["top", "right"]].set_visible(False)
    '''),
    md(r"""
        Within departments the gap disappears. Women were admitted more often than
        men in 4 of the 6 departments (by 20.3 points in A, by 1.1 to 5.0 points in B,
        D and F) and less often in C and E (by 2.9 and 3.8 points). With department
        in the regression, the coefficient for women turns from −0.142 to +0.018. In
        the plot, the black line falls while most grey lines are flat or rise.

        This reversal is Simpson's paradox, the same pattern as in the Whickham smoking
        survey of the workshop notebooks. Both numbers describe the same data
        correctly. Which one answers the question? Look first at where men and women
        applied.
    """),
    code('''
        share = applied / applied.sum()  # where each gender applied: P(Department | Gender)
        dept_rate = counts[1].groupby("department").sum() / applied.sum(axis=1)
        print(pd.DataFrame({"men applying": share.male, "women applying": share.female,
                            "admission rate": dept_rate}).round(3).to_string())
        print(f"women applying to C-F: {share.female['C':'F'].sum():.0%}; "
              f"men applying to A or B: {share.male[['A', 'B']].sum():.0%}")
    '''),
    code('''
        women_share = applied.female / applied.sum(axis=1)
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ax.scatter(women_share, dept_rate, s=applied.sum(axis=1) / 3, color="0.6")
        for dept in dept_rate.index:
            above = dept == "B"  # B's label above its dot, clear of A
            ax.annotate(dept, (women_share[dept], dept_rate[dept]), xytext=(0, 9) if above else (9, 0),
                        textcoords="offset points", va="bottom" if above else "center",
                        ha="center" if above else "left")
        ax.set(xlabel="share of the department's applicants who were women",
               ylabel="share admitted", xlim=(0, 0.8), ylim=(0, 0.8))
        ax.spines[["top", "right"]].set_visible(False)
    '''),

    md(r"""
        93% of the women applied to departments C–F, which admitted 6–35% of their
        applicants; 51% of the men applied to A or B, which admitted 63–64%. The more
        of a department's applicants were women, the lower its admission rate. The
        overall gap mixes two things: how each department decided, and which
        departments people applied to. Which of the two the question is about is a
        causal matter, and the data alone cannot settle it.

        ## 4. The causal analysis

        **Step 1: draw the causal graph.** What we know about how these data arose:

        * Gender comes first: nothing in the data causes it.
        * Applicants choose a department, and the choice depends on gender (women
          applied mostly to C–F): Gender → Department.
        * Departments differ in how many of their applicants they can admit:
          Department → Admitted.
        * If committees treat men and women differently, gender also acts on the
          decision directly: Gender → Admitted. This arrow is the question.

        The department sits in the middle of a *chain*, Gender → Department →
        Admitted: it is a **mediator**, a variable through which gender affects
        admission. In the Whickham survey, age sits in a *fork* instead, Smoking ←
        Age → Death: a common cause that opens a back-door path. Same reversal in the
        numbers, different graph.
    """),
    code('''
        edges = [("Gender", "Department"), ("Department", "Admitted"), ("Gender", "Admitted")]
        berkeley = DAG(edges)
        print("parents of Gender:", berkeley.get_parents("Gender"))
        for path in nx.all_simple_paths(berkeley, "Gender", "Admitted"):
            print("causal path:", " -> ".join(path))
    '''),
    md(r"""
        Two causal paths from gender to admission, and no arrow into Gender, so no
        back-door path.

        **Step 2: say which effect the question is about.** The graph splits "the
        effect of gender" in two:

        * The **total effect** runs along both paths, the choice of department
          included: $P(\text{Admitted} \mid do(\text{Gender}))$. It answers *are women
          admitted less often, by whatever route?*
        * The **controlled direct effect** holds the department fixed:
          $P(\text{Admitted} \mid do(\text{Gender}=g, \text{Department}=d))$, one value per
          department. It answers *does a committee treat a man and a woman applying to
          the same department differently?* That is the discrimination question.

        Gender cannot be assigned, so the do-operator describes a thought experiment.
        For the direct effect it is close to what an audit study does: the same
        application, to the same department, with the gender on it changed.

        **Step 3: identify the total effect.** Seeing and doing differ only if a
        back-door path is open. Ask pgmpy for every valid adjustment set, for the
        formula of the ID algorithm, and whether adjusting for the department would be
        valid:
    """),
    code('''
        total = DAG(edges, roles={"exposures": "Gender", "outcomes": "Admitted"})
        total_sets, found = Adjustment(variant="all").identify(total)
        print("adjustment sets:", [g.get_role("adjustment") for g in total_sets])
        print("ID:", ID().identify(total).to_latex())

        with_dept = total.with_role("adjustment", ["Department"], inplace=False)
        print("is {Department} a valid adjustment set?", Adjustment().validate(with_dept))
    '''),
    md(r"""
        The only adjustment set is the empty one: with no back door, seeing is doing,
        $P(\text{Admitted} \mid do(\text{Gender})) = P(\text{Admitted} \mid \text{Gender})$.
        The ID formula, $\sum_d P(d \mid \text{Gender})\, P(\text{Admitted} \mid d,
        \text{Gender})$, is that conditional probability written out over departments.
        Adjusting for the department is not valid: it is a mediator, a descendant of
        Gender on a causal path, and adjusting for it would remove the part of the
        effect that runs through it. For the total effect, the overall table is the
        right one.

        **Step 4: identify the direct effect.** The controlled direct effect
        intervenes on two variables, Gender and Department. pgmpy accepts several
        exposures:
    """),
    code('''
        direct = DAG(edges, roles={"exposures": ["Gender", "Department"], "outcomes": "Admitted"})
        direct_sets, found = Adjustment(variant="all").identify(direct)
        print("adjustment sets:", [g.get_role("adjustment") for g in direct_sets])
        print("ID:", ID().identify(direct).to_latex())
    '''),
    md(r"""
        Again nothing needs adjusting, and ID gives $P(\text{Admitted} \mid
        \text{Department}, \text{Gender})$: in this graph, the within-department
        admission rates give the controlled direct effects. This conclusion leans on
        the graph being complete: no unrecorded variable may affect both the choice of
        department and the decision (Step 8 drops that assumption).

        **Step 5: fit the network and ask do-queries.** One probability table per node,
        estimated by maximum likelihood; `sample_weight` makes each row stand for its
        `n` applicants. The fitted $P(\text{Department} \mid \text{Gender})$ is the
        "where they applied" table above. Then the total effect, *doing* next to
        *seeing*:
    """),
    code('''
        apps = pd.DataFrame({"Gender": u.gender, "Department": u.department,
                             "Admitted": u.admitted.map({0: "no", 1: "yes"})})
        model = DiscreteBayesianNetwork(edges)
        model.fit(apps, estimator=DiscreteMLE(), sample_weight=u.n)
        print(model.get_cpds("Department").to_dataframe().round(3).to_string())

        doing, seeing = CausalInference(model), VariableElimination(model)
        p_do = {}
        for g in ["male", "female"]:
            p_do[g] = doing.query(["Admitted"], do={"Gender": g}, show_progress=False).get_value(Admitted="yes")
            p_see = seeing.query(["Admitted"], evidence={"Gender": g}, show_progress=False).get_value(Admitted="yes")
            print(f"{g:6s}: P(admitted | do(Gender)) = {p_do[g]:.3f}, P(admitted | Gender) = {p_see:.3f}")
        print(f"total effect of being a woman: {p_do['female'] - p_do['male']:+.3f}")
    '''),
    md(r"""
        Doing equals seeing (0.445 for men, 0.304 for women), as Step 3 promised: the
        total effect of gender on admission is −0.142.

        **Step 6: the direct effect, department by department.** Intervene on both
        variables, then summarise the six differences. The direct effect varies across
        departments, so any single average depends on which department mix it is
        weighted by. (We pass the adjustment set found in Step 4. In pgmpy's
        development version at the time of writing, `query` otherwise adjusts for the
        parents of the do-variables, which include Gender itself as the parent of
        Department; that overrides `do(Gender)` and returns the same value for men and
        women.)
    """),
    code('''
        adjust = direct_sets[0].get_role("adjustment")  # the empty set found in Step 4


        def p_admit(**do):
            return doing.query(["Admitted"], do=do, adjustment_set=adjust,
                               show_progress=False).get_value(Admitted="yes")


        cde = pd.Series({d: p_admit(Gender="female", Department=d) - p_admit(Gender="male", Department=d)
                         for d in "ABCDEF"})
        print(cde.round(3).to_string())
        n_dept = applied.sum(axis=1)
        for label, weight in [("all applicants", n_dept), ("women's applications", applied.female),
                              ("least squares", applied.male * applied.female / n_dept)]:
            print(f"average weighted by {label}: {(cde * weight).sum() / weight.sum():+.3f}")
    '''),
    md(r"""
        The direct effects are the within-department differences: +0.203 in A, between
        −0.038 and +0.050 elsewhere. Averaged over all applicants' departments they give
        +0.043; over the departments the women applied to, +0.001. The regression's
        +0.018 is a weighted average too, with weights $n_\text{men}\, n_\text{women} /
        n$ per department, chosen by least squares rather than by the question. Every
        version is zero or positive: in these six departments, nothing suggests that
        committees admitted women less often than men applying to the same department.

        **Step 7: where does the 14-point gap come from?** With no hidden variables in
        the graph, the fitted tables also answer a mediation question (Pearl's
        mediation formula; Pearl 2001; *The Book of Why*, ch. 9): what would the men's
        admission rate have been had they applied to departments the way women did,
        with each department deciding as it did for men?
    """),
    code('''
        p_dept, p_adm = model.get_cpds("Department"), model.get_cpds("Admitted")


        def admission_rate(rates_of, choices_of):
            """Admission rate with one gender's within-department rates and another's department choices."""
            return sum(p_dept.get_value(Department=d, Gender=choices_of)
                       * p_adm.get_value(Admitted="yes", Gender=rates_of, Department=d) for d in "ABCDEF")


        men, women = admission_rate("male", "male"), admission_rate("female", "female")
        men_like_women, women_like_men = admission_rate("male", "female"), admission_rate("female", "male")
        print(f"men {men:.3f}, women {women:.3f}, men applying like women {men_like_women:.3f}")
        print(f"gap {women - men:+.3f} = through department {men_like_women - men:+.3f} "
              f"+ within departments {women - men_like_women:+.3f}")
        print(f"other way round: within departments {women_like_men - men:+.3f}, "
              f"through department {women - women_like_men:+.3f}")
    '''),
    md(r"""
        Men applying like women would have been admitted at 0.302, practically the
        women's 0.304. The gap of −0.142 splits into −0.143 through the choice of
        department and +0.001 within departments. The split depends on whose
        within-department rates are held fixed: the other way round it is +0.071 within
        departments and −0.213 through department, because department A, where women
        did best, received few of their applications. Either way, in this graph the
        choice of department accounts for the whole gap.

        **Step 8: the caveat, a hidden variable.** The data record no qualifications.
        Suppose an unrecorded *ability* (preparation, grades, ambition) affects both
        which department an applicant aims for and whether they are admitted: Ability →
        Department and Ability → Admitted. The department is then also a **collider**,
        on the path Gender → Department ← Ability → Admitted. Comparing within
        departments conditions on the collider and opens this path: men and women in
        the same department can differ in ability even if the two applicant pools do
        not. Bickel et al.'s within-department reading assumes that men and women
        applying to the same department were equally qualified; Kruskal questioned that
        assumption (Pearl and Mackenzie, *The Book of Why*, ch. 9). First with no
        discrimination at all (no arrow Gender → Admitted): are gender and admission
        still connected within departments? Then the identification, with Ability
        marked latent:
    """),
    code('''
        hidden = [("Ability", "Department"), ("Ability", "Admitted")]
        no_bias = [("Gender", "Department"), ("Department", "Admitted")]  # no Gender -> Admitted
        for name, g in [("without Ability", DAG(no_bias)),
                        ("with Ability", DAG(no_bias + hidden, latents={"Ability"}))]:
            print(f"no bias, {name}: Gender and Admitted d-connected given Department?",
                  g.is_dconnected("Gender", "Admitted", observed=["Department"]))

        for name, exposures in [("total effect", ["Gender"]), ("direct effect", ["Gender", "Department"])]:
            g = DAG(edges + hidden, latents={"Ability"}, roles={"exposures": exposures, "outcomes": "Admitted"})
            sets, found = Adjustment(variant="all").identify(g)
            formula = ID().identify(g)
            print(f"{name}: adjustment sets {[s.get_role('adjustment') for s in sets]}, "
                  f"ID: {formula.to_latex() if formula else formula}")
    '''),
    md(r"""
        Without Ability, a world with no discrimination makes gender and admission
        independent within departments, so a within-department gap would reveal a
        direct effect. With Ability, they are connected even with no discrimination.
        The total effect is still identified (nothing points into Gender, and ID
        returns the same formula as before), but the direct effect is not: no
        adjustment set exists among the recorded variables, and ID returns `False`.
        No amount of these data separates a direct effect from a difference in
        ability.

        A simulation makes the collider concrete: a world with **no** discrimination
        (no gender term in the admission line), ability independent of gender, and two
        departments. Abler applicants aim for the hard department more often, and women
        apply to it more often whatever their ability.
    """),
    code('''
        rng = np.random.default_rng(0)
        n = 1_000_000
        female = rng.random(n) < 0.4
        able = rng.random(n) < 0.5                                # independent of gender
        hard = rng.random(n) < 0.2 + 0.5 * female + 0.2 * able    # department choice
        admitted = rng.random(n) < 0.6 - 0.4 * hard + 0.3 * able  # no gender term: no discrimination

        for in_hard, name in [(False, "easy"), (True, "hard")]:
            m, w = (admitted[(female == f) & (hard == in_hard)].mean() for f in (False, True))
            able_m, able_w = (able[(female == f) & (hard == in_hard)].mean() for f in (False, True))
            print(f"{name} department: admitted men {m:.3f}, women {w:.3f}, women - men {w - m:+.3f}; "
                  f"share able: men {able_m:.2f}, women {able_w:.2f}")
    '''),
    md(r"""
        Within both departments women are admitted less often (by 5.4 points in the
        easy one, 3.3 in the hard one), although nobody discriminates. Half of each
        gender is able, but within each department the men are abler than the women
        (0.43 vs 0.25 in the easy department, 0.67 vs 0.56 in the hard one), so the
        within-department comparison mixes gender with ability. With other numbers the
        bias points the other way and could hide real discrimination. Comparing within
        departments answers the direct-effect question only if the choice of department
        and the decision share no hidden causes.

        ## 5. What each number tells us

        * **−0.142 overall (the total effect).** Women were admitted less often, and in the
          graph nothing confounds gender, so this is the effect of gender through every route.
          It does not say *where* along the way the gap arose.
        * **Within departments (the controlled direct effects, −0.038 to +0.203; +0.018
          by regression).** The committees did not admit women less often than men
          applying to the same department, *if* nothing unrecorded, such as ability,
          affects both the choice of department and the decision. These data cannot
          check that assumption.
        * **The split (−0.143 through department, +0.001 within).** Under the same
          assumption, the gap came from where women applied.

        Bickel et al. reached this conclusion from all departments, not only these six:
        pooled properly, the data show "a small but statistically significant bias in
        favor of women", and the gap comes "not from any pattern of discrimination on
        the part of admissions committees" but "apparently from prior screening at
        earlier levels of the educational system": women applied to the crowded
        departments with low admission rates. Why they did is a question about the arrow
        Gender → Department, which these data do not explain.

        ## Take-home

        * The same reversal as in the Whickham survey calls for a different reading.
          There, age is a confounder and the within-age table answers the causal
          question. Here, the department is a mediator: the overall table gives the
          total effect, the within-department table the direct effect. The graph, not
          the data, decides which table answers which question (Pearl, *Am. Stat.* 2014).
        * A mediator that shares a hidden cause with the outcome is also a collider:
          the direct effect is then no longer identified, while the total effect is.
        * Decide first which effect the question is about; then let the graph say which
          comparison estimates it.

        **Sources.** P. J. Bickel, E. A. Hammel and J. W. O'Connell, *Sex bias in
        graduate admissions: data from Berkeley*, Science 187 (1975); D. Freedman,
        R. Pisani and R. Purves, *Statistics* (Norton); J. Pearl, *Direct and indirect
        effects*, UAI 2001; J. Pearl, *Comment: Understanding Simpson's paradox*, The
        American Statistician 68 (2014); J. Pearl and D. Mackenzie, *The Book of Why*
        (2018), chs. 6 and 9.
    """),
]
