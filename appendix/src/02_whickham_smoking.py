"""Appendix notebook 02: Whickham, does smoking help you live longer? (Simpson's paradox).

Whickham was Example 1 of an earlier draft; the slides now open with the kidney
stones, the same fork (one common cause decides both treatment and outcome). The
naive comparison, the causal graph, the adjustment set from pgmpy, standardization by
hand and with a fitted network, seeing vs doing, and what the answer assumes.
"""
from _cells import code, md

TITLE = "Does Smoking Help You Live Longer? Age, Smoking and Simpson's Paradox"
ABOUT = """
In a 20-year follow-up of 1,314 women in Whickham, England, the smokers were
*less* likely to have died than the non-smokers. This notebook shows why that
comparison answers the wrong question: age decided both who smoked and who died.
We draw the causal graph, let pgmpy find what to adjust for, and estimate what
smoking does, by hand and with a fitted Bayesian network.
"""

CELLS = [
    md("""
        ## 1. The question

        Does smoking shorten life? For a woman deciding whether to keep smoking, or a
        health service deciding whether to pay for programmes that help people stop,
        this is a question about an *action*: if a woman smoked rather than not, would
        her chance of dying change?

        A natural first analysis uses a cohort study: follow a group of people for
        some years, then compare how many smokers and non-smokers died, or regress
        death on smoking. In the cohort used here, that comparison finds that the
        smokers were *less* likely to die within 20 years, by 7.5 percentage points.
        Read as a guide to action, the model says there is no need to quit.

        This notebook shows why that reading is wrong, and what it takes to answer the
        action question from the same data. In the workshop's terms, the comparison is
        **seeing** (how did the women who smoked fare?), while the question is about
        **doing** (what would happen if they smoked, or did not?).
    """),

    md("""
        ## 2. The data

        **The Whickham survey.** In 1972-74 a one-in-six sample of the electoral roll
        of Whickham, near Newcastle upon Tyne in north-east England, was surveyed for a
        study of thyroid and heart disease; among other things, the survey recorded
        age and smoking habits. Twenty years later the participants were traced to
        find out who had died. Appleton, French and Vanderpump (*Ignoring a covariate:
        an example of Simpson's paradox*, *The American Statistician* 1996) published
        the outcome for the 1,314 women who, at the survey, smoked or had never
        smoked, by smoking status, age band and 20-year survival.

        `../data/whickham.csv` is their table, as transcribed in the R packages
        faraway (`femsmoke`) and SMPracticals (`smoking`), with the seven age bands
        merged into two groups, 18-64 and 65+ (`../data/whickham.py` builds it; the
        split falls on a band boundary, so the counts are exact). Each row is one
        combination of

        - `smoker`: 1 if she smoked at the survey, 0 if she had never smoked;
        - `age`: her age group at the survey;
        - `died`: 1 if she died within the 20 years;
        - `n`: the number of women with that combination.

        So the file is a 2 × 2 × 2 table of counts. Everything below works with the
        counts directly: a death rate is a ratio of sums of `n`, and statsmodels and
        pgmpy both accept `n` as a weight.
    """),
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf

        from pgmpy.base import DAG
        from pgmpy.identification import ID, Adjustment
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork

        w = pd.read_csv("../data/whickham.csv")
        print(w.to_string(index=False))
        print(f"{w.n.sum():,} women, {w.n[w.smoker == 1].sum()} of them smokers")
    '''),

    md("""
        ## 3. The naive analysis

        The predictive comparison: the share of smokers and of non-smokers who died
        within 20 years, then the same comparison as a regression. As for the
        kidney stones of the workshop's Example 1 (workshop notebook 01), the
        regression is a linear probability model fitted by weighted least squares on
        the counts, so the coefficient of `smoker` is the difference between the two
        death rates. (Only the coefficients are meaningful here: with counts as
        weights, the standard errors that statsmodels reports are not. Step 8 below
        gets the uncertainty by bootstrap.)
    """),
    code('''
        def death_rate(t, by):
            """Share of women who died within 20 years, by the columns in `by`."""
            return t[t.died == 1].groupby(by).n.sum() / t.groupby(by).n.sum()


        seeing = death_rate(w, "smoker")  # P(died | smoker)
        print(f"died within 20 years: smokers {seeing[1]:.1%}, non-smokers {seeing[0]:.1%}")

        fit = smf.wls("died ~ smoker", data=w, weights=w.n).fit()
        print(fit.params.round(3).to_string())
    '''),
    md("""
        As a description of this cohort, the model is right: 23.9% of the smokers
        died within 20 years, against 31.4% of the non-smokers, 7.5 points fewer. As
        an answer to the action question it says that smoking protects, and that a
        smoker who quits raises her risk. Before acting on it, ask who the smokers
        were.
    """),

    md("""
        ## 4. The causal analysis

        ### Step 1: Compare within age groups

        Age is the first suspect. Older women are more likely to die within any
        20-year window, and smoking habits differ between generations. Split the
        comparison by age group at the survey:
    """),
    code('''
        by_age = death_rate(w, ["age", "smoker"]).unstack()  # P(died | age, smoker)
        print("died within 20 years (%):")
        print(by_age.mul(100).round(1).rename(columns={0: "non-smokers", 1: "smokers"}).to_string())
        print()

        share_smoking = w[w.smoker == 1].groupby("age").n.sum() / w.groupby("age").n.sum()
        share_old = w[w.age == "65+"].groupby("smoker").n.sum() / w.groupby("smoker").n.sum()
        print(f"smoking: {share_smoking['18-64']:.1%} of the women under 65, "
              f"{share_smoking['65+']:.1%} of those 65+")
        print(f"aged 65+: {share_old[1]:.1%} of the smokers, {share_old[0]:.1%} of the non-smokers")
    '''),
    code('''
        n = w.groupby(["age", "smoker"]).n.sum()
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for age, dy in [("18-64", -6), ("65+", 0)]:  # one grey line per age group
            ax.plot([0, 1], by_age.loc[age], color="grey", zorder=1)
            ax.scatter([0, 1], by_age.loc[age], s=n[age], color="grey", zorder=2)  # area ~ women
            ax.annotate(f"aged {age}", (1, by_age.loc[age, 1]), xytext=(18, dy),
                        textcoords="offset points", va="center", color="dimgrey")
        ax.plot([0, 1], seeing, "o-", color="black", lw=2.5, zorder=3)
        ax.annotate("all women", (1, seeing[1]), xytext=(18, 6), textcoords="offset points", va="center")
        ax.set(xticks=[0, 1], xticklabels=["non-smokers", "smokers"], xlim=(-0.3, 1.6),
               ylim=(0, 1), ylabel="died within 20 years")
        ax.yaxis.set_major_formatter("{x:.0%}")
        ax.spines[["top", "right"]].set_visible(False)
    '''),
    md("""
        Within each age group (grey lines; dot area is the number of women) the
        smokers did *not* die less often: under 65, 18.2% of the smokers died against
        12.1% of the non-smokers; at 65 and over, 85.7% against 85.5%. Yet overall the smokers died less often. The smokers were
        younger: 49.7% of the women under 65 smoked, but only 20.2% of those 65 and
        over (they grew up when few women smoked), so 8.4% of the smokers were 65 or
        older against 26.4% of the non-smokers. The overall comparison pits mostly
        young smokers against older non-smokers.

        A comparison that reverses when the data are split by a third variable is
        known as **Simpson's paradox** (Simpson, *JRSS-B* 1951). Which table should
        we believe, the combined one or the split one? The data cannot say. In other
        examples the split table is the misleading one: in the workshop's
        low-birth-weight example, splitting by birth weight (a collider) creates an
        association that is not causal. As Pearl (*Understanding Simpson's paradox*,
        *The American Statistician* 2014) argues, the answer depends on how the
        variables cause one another, which is what a causal graph writes down.
    """),

    md("""
        ### Step 2: Draw the causal graph

        A causal graph states our assumptions about how the data were generated: an
        arrow $A \\rightarrow B$ says that $A$ is a direct cause of $B$. For these three
        variables:

        - **Age → Smoking.** Age at the survey marks a woman's generation, and
          smoking was much less common among women of the older generation.
        - **Age → Death.** Older women are more likely to die within 20 years.
        - **Smoking → Death.** The effect we want to measure.

        No arrow points into age: neither smoking nor death can change how old a woman
        was at the survey. In pgmpy the graph is a `DAG`; its *roles* mark the
        exposure (the variable we would act on) and the outcome.
    """),
    code('''
        graph = DAG([("age", "smoker"), ("age", "died"), ("smoker", "died")],
                    roles={"exposures": "smoker", "outcomes": "died"})
        print("edges:", sorted(graph.edges()))
        print("roles:", graph.get_role_dict())
    '''),

    md("""
        ### Step 3: Find the back door

        Two paths connect smoking and death:

        - Smoking → Death, the **causal path**: the effect we want.
        - Smoking ← Age → Death, a **fork** through age. It starts with an arrow *into*
          smoking, so it is a **back-door path**. It carries association, but not
          because smoking does anything: age moves both.

        Seeing, the comparison of smokers with non-smokers, picks up everything that
        flows along both paths. To look at the back door alone, delete the causal
        arrow and ask pgmpy whether smoking and death are still connected
        ($d$-connected), first without conditioning, then given age:
    """),
    code('''
        backdoor_graph = graph.copy()
        backdoor_graph.remove_edge("smoker", "died")  # keep only the non-causal paths
        for given in [[], ["age"]]:
            connected = backdoor_graph.is_dconnected("smoker", "died", observed=given)
            print(f"smoker and died d-connected given {given}: {connected}")
    '''),

    md("""
        ### Step 4: Ask pgmpy what to adjust for

        Without the causal arrow, smoking and death are still connected, through age.
        That open back door is **confounding**, and age is the **confounder**: it is
        why seeing differs from doing. Given age the path is blocked, because
        conditioning on the middle of a fork shuts it.

        A set of variables that blocks every back-door path and contains nothing
        caused by the exposure is a valid **adjustment set** (Pearl's back-door
        criterion). With three variables we can see the answer, but in larger graphs
        it is easy to get wrong, so let pgmpy find it from the graph alone.
        `Adjustment()` returns a minimal set, `Adjustment(variant="all")` every valid
        one, and `ID` (the general identification algorithm) a formula for
        $P(\\text{died} \\mid do(\\text{smoker}))$ in terms of observed probabilities.
    """),
    code('''
        identified, found = Adjustment().identify(graph)
        print("minimal adjustment set:", identified.get_role("adjustment"))
        valid, found = Adjustment(variant="all").identify(graph)
        print("all adjustment sets:   ", [g.get_role("adjustment") for g in valid])
        print("formula from ID:       ", ID().identify(graph).to_latex())
    '''),

    md("""
        ### Step 5: Estimate the effect by standardization

        Age is the only valid adjustment set; the empty set is not valid, because it
        leaves the back door open. The formula from `ID` is the **back-door
        adjustment formula**, with $A$ for age, $S$ for smoking and $D$ for death:

        $$P(D{=}1 \\mid do(S{=}s)) = \\sum_{a} P(A{=}a)\\, P(D{=}1 \\mid A{=}a, S{=}s)$$

        Read it as *standardization*: take the death rate of the women with smoking
        status $s$ in each age group, and average the groups using the age mix of the
        whole population, not the age mix of the women who happened to have status
        $s$. By hand, with the tables from step 1:
    """),
    code('''
        p_age = w.groupby("age").n.sum() / w.n.sum()  # P(age)
        doing = by_age.mul(p_age, axis=0).sum()       # sum over age of P(age) P(died | age, smoker)
        print("P(age):", p_age.round(3).to_dict())
        for s, label in [(1, "everyone smoked"), (0, "nobody smoked")]:
            terms = " + ".join(f"{p_age[a]:.3f} x {by_age.loc[a, s]:.3f}" for a in p_age.index)
            print(f"if {label}: {terms} = {doing[s]:.3f}")
        print(f"effect of smoking: {doing[1] - doing[0]:+.3f}")
        print("within age groups:", (by_age[1] - by_age[0]).round(3).to_dict())
    '''),
    md("""
        If every woman had smoked, 30.6% would have died within 20 years; if none had,
        25.6%. Smoking *adds* 5.0 percentage points: the sign of the naive −7.5 points
        flips. The same number is the average of the two within-age differences
        (+6.1 points under 65, +0.2 at 65 and over), weighted by the share of each
        age group in the population (0.816 and 0.184).

        The usual regression fix, adding age to the model, gives a similar but not
        identical number (+5.4 points; workshop notebook 01 makes the same fix for the
        kidney stones, adding stone size). Least squares also
        compares smokers with non-smokers within age groups, but it weights each group
        by how much smoking varies in it (group size × share smoking × share not
        smoking), not by its share of the population, and its additive model assumes
        the effect is the same in both groups:
    """),
    code('''
        fit_age = smf.wls("died ~ smoker + age", data=w, weights=w.n).fit()
        print(f"regression with age, smoker: {fit_age.params['smoker']:+.3f}")

        ls_weights = w.groupby("age").n.sum() * share_smoking * (1 - share_smoking)
        ls_weights /= ls_weights.sum()
        print("least-squares weights:", ls_weights.round(3).to_dict())
        print(f"weighted within-age difference: {(ls_weights * (by_age[1] - by_age[0])).sum():+.3f}")
    '''),

    md("""
        ### Step 6: The same answer from a fitted Bayesian network

        The regression puts 0.873 of the weight on the under-65 group, where the
        effect is larger, instead of the population's 0.816; when the effect differs
        between groups, the standardized number is the one that answers "what if
        everyone smoked?" for this population.

        The causal graph with one probability table per node, $P(\\text{age})$,
        $P(\\text{smoker} \\mid \\text{age})$ and $P(\\text{died} \\mid \\text{age},
        \\text{smoker})$, is a **Bayesian network**. pgmpy estimates the tables from
        the counts (maximum likelihood, with `n` as the sample weight).
        `VariableElimination` answers seeing queries from them,
        $P(\\text{died} \\mid \\text{smoker})$, and `CausalInference` doing queries,
        $P(\\text{died} \\mid do(\\text{smoker}))$. A do-query is **graph surgery**:
        setting smoking from outside cuts every arrow into it, so the table
        $P(\\text{smoker} \\mid \\text{age})$, the smoking habits of each generation,
        is dropped and every other table is kept.
    """),
    code('''
        model = DiscreteBayesianNetwork(graph.edges())
        model.fit(w[["age", "smoker", "died"]], sample_weight=w.n)
        print(model.get_cpds("smoker").to_dataframe().round(3))  # P(smoker | age)
        print("graph:           ", sorted(model.edges()))
        print("after do(smoker):", sorted(model.do(["smoker"]).edges()))
        print()

        seeing_q, doing_q = VariableElimination(model), CausalInference(model)
        for s in (1, 0):
            see = seeing_q.query(["died"], evidence={"smoker": s}, show_progress=False).get_value(died=1)
            do = doing_q.query(["died"], do={"smoker": s}, show_progress=False).get_value(died=1)
            print(f"smoker = {s}: seeing {see:.3f}, doing {do:.3f}   "
                  f"(by hand: {seeing[s]:.3f}, {doing[s]:.3f})")
    '''),

    md("""
        ### Step 7: Seeing versus doing

        The network reproduces both hand computations: its seeing answers are the raw
        death rates of section 3, its doing answers the standardized rates of step 5.
        (By default `CausalInference.query` adjusts for the parents of the variable
        it intervenes on, here age, which step 4 confirmed is a valid adjustment
        set.) Side by side:
    """),
    code('''
        summary = pd.DataFrame({"seeing": seeing, "doing": doing})
        summary.loc["difference"] = summary.loc[1] - summary.loc[0]
        print(summary.round(3).to_string())

        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        for col, colour in [("seeing", "#C82828"), ("doing", "#234BC8")]:
            ax.plot([0, 1], summary.loc[[0, 1], col], "o-", color=colour, lw=2)
            ax.annotate(f"{col}: {100 * summary.loc['difference', col]:+.1f} points",
                        (1.1, summary.loc[1, col]), va="center")
        ax.set(xticks=[0, 1], xticklabels=["smoker = 0", "smoker = 1"], xlim=(-0.3, 1.8),
               ylim=(0.2, 0.35), ylabel="P(died within 20 years)")
        ax.spines[["top", "right"]].set_visible(False)
    '''),

    md("""
        ### Step 8: How precise are the two numbers?

        Seeing says smoking lowers the 20-year risk of death by 7.5 points; doing says
        it raises it by 5.0. With 1,314 women, how sure can we be of each? A
        bootstrap: draw 1,314 women from the table with replacement (a multinomial
        draw over the eight cells), recompute both differences, and repeat 2,000
        times.
    """),
    code('''
        def effects(t):
            """Smokers minus non-smokers: (seeing, doing) difference in death rates."""
            see = death_rate(t, "smoker")
            do = death_rate(t, ["age", "smoker"]).unstack().mul(
                t.groupby("age").n.sum() / t.n.sum(), axis=0).sum()
            return see[1] - see[0], do[1] - do[0]


        rng = np.random.default_rng(0)
        draws = rng.multinomial(w.n.sum(), w.n / w.n.sum(), size=2000)
        boot = np.array([effects(w.assign(n=d)) for d in draws])
        for name, column in zip(["seeing", "doing"], boot.T):
            lo, hi = np.percentile(column, [2.5, 97.5])
            print(f"{name}: 95% interval {lo:+.3f} to {hi:+.3f}")
    '''),

    md("""
        ### Step 9: What the analysis still assumes

        Neither interval contains zero, but the doing interval is wide, from +1.3 to
        +9.2 points: the data pin down the sign of the effect better than its size.

        Sampling error is the smaller worry. The +5.0 points answers "what if every
        woman had smoked, versus none?" only if the causal graph is right and the data
        measure what we take them to measure:

        - **No other common causes.** The graph says age is the only variable that
          affects both smoking and survival. Anything else that does, such as social
          class, alcohol or health at the time of the survey (none is in this table),
          leaves a back door open that no analysis of these three columns can shut,
          and its bias could go either way. Appendix notebook 05 (hormone therapy)
          works through such a hidden cause, and a negative control that detects it.
        - **Age in two broad groups.** A woman of 25 and one of 60 are both "18-64".
          If smokers and non-smokers differ in age within a group, part of the back
          door through age stays open. The paper's seven age bands allow a check
          (next cell).
        - **Current versus never smokers.** Women who had stopped smoking before the
          survey are not in the table, and nothing is known about smoking after it.
          The contrast is "smoked in 1972-74" against "never smoked", not the effect
          of quitting, which is the decision most smokers face.
        - **One cohort, one 20-year window.** The older women were the ones who died:
          85.7% of the smokers and 85.5% of the non-smokers aged 65 and over died
          within 20 years, which leaves little room for any effect in that group. The
          +5.0 points averages over Whickham's age mix; a population with more older
          women, or a different follow-up time, would give a different number. And
          the older smokers had survived smoking until the survey, which may make
          smoking look less harmful among them.
    """),
    code('''
        # The paper's table by age band (Appleton et al. 1996; also in ../data/whickham.py)
        bands = pd.DataFrame(
            {"18-24": (2, 53, 1, 61), "25-34": (3, 121, 5, 152), "35-44": (14, 95, 7, 114),
             "45-54": (27, 103, 12, 66), "55-64": (51, 64, 40, 81), "65-74": (29, 7, 101, 28),
             "75+": (13, 0, 64, 0)},
            index=["smoker_died", "smoker_alive", "never_died", "never_alive"]).T
        smokers, never = bands.smoker_died + bands.smoker_alive, bands.never_died + bands.never_alive
        check = pd.DataFrame({"share_smoking": smokers / (smokers + never),
                              "difference": bands.smoker_died / smokers - bands.never_died / never})
        print(check.round(3).to_string())
        p_band = (smokers + never) / (smokers + never).sum()
        print(f"standardized over 7 bands: {(p_band * check.difference).sum():+.3f} "
              f"(2 groups: {doing[1] - doing[0]:+.3f}; {(smokers + never).sum():,} women)")
    '''),

    md("""
        With seven bands the standardized effect is +4.4 points instead of +5.0: part
        of the two-group estimate came from age differences within the broad groups
        (under 65, smoking was most common at 45-54, a share of 0.625). The sign
        holds: smokers died more often in five of the seven bands, less often in one
        (25-34), and in the oldest band everyone died.

        How strong would a hidden common cause have to be to explain the effect away?
        Its strength is two risk ratios (over and above age): $RR_{EU}$ with smoking
        and $RR_{UD}$ with death. A confounder can move the observed risk ratio by at
        most the bias factor $B = RR_{EU}\\,RR_{UD} / (RR_{EU} + RR_{UD} - 1)$ (Ding
        and VanderWeele, *Epidemiology* 2016), so it can explain $RR$ away only if
        $B \\geq RR$. The **E-value** (VanderWeele and Ding, *Annals of Internal
        Medicine* 2017) is the point on that boundary where the two strengths are
        equal: $E = RR + \\sqrt{RR\\,(RR - 1)}$. With unequal strengths, one can be
        smaller than $E$ if the other is larger.
    """),
    code('''
        rr = doing[1] / doing[0]
        print(f"risk ratio, everyone vs nobody smoking: {rr:.2f}")
        print(f"E-value (equal strengths): {rr + np.sqrt(rr * (rr - 1)):.2f}")
        for rr_eu in [1.4, 2.0, 3.0]:  # unequal strengths: solve B = rr for RR_UD
            print(f"RR_EU = {rr_eu:.1f} needs RR_UD = {rr * (rr_eu - 1) / (rr_eu - rr):.2f}")
    '''),
    md("""
        A confounder with risk ratios of 1.68 with both smoking and death could
        explain the 5 points away; so could one with 1.4 and 2.36, or with 3.0 and
        1.33. The E-value is a benchmark for one shape of confounder, the
        equal-strength one, not a threshold that each association must pass on its
        own.
    """),

    md("""
        ## 5. Take-home

        - **The naive comparison answered a different question.** The smokers did die
          less often (23.9% against 31.4%), because they were younger. That is seeing;
          the decision needs doing.
        - **The causal graph says what to adjust for.** Age is a common cause of
          smoking and death, a back door; pgmpy's `Adjustment` finds {age} from the
          graph alone.
        - **Adjusting reverses the answer.** Standardizing by age, by hand or with
          `CausalInference.query(do=...)`, gives 30.6% if everyone smoked against
          25.6% if nobody did: smoking adds about 5 points.
        - **The answer is only as good as the graph.** A hidden common cause with risk
          ratios of 1.68 with both smoking and death (or weaker with one and stronger
          with the other) could explain the 5 points away, so these 1,314 women show
          how to correct the comparison more convincingly than how large the harm
          is. The evidence that smoking kills comes from far larger studies (for example Doll et al., *BMJ* 2004, fifty
          years of British doctors).

        **Sources.** D. R. Appleton, J. M. French and M. P. J. Vanderpump, *Ignoring a
        covariate: an example of Simpson's paradox*, The American Statistician 50(4),
        1996 (the data); E. H. Simpson, *The interpretation of interaction in
        contingency tables*, JRSS-B 13, 1951; J. Pearl, *Understanding Simpson's
        paradox*, The American Statistician 68(1), 2014; T. J. VanderWeele and P. Ding,
        *Sensitivity analysis in observational research: introducing the E-value*,
        Annals of Internal Medicine 167, 2017. The counts were transcribed from the
        paper in the R packages faraway (`femsmoke`) and SMPracticals (`smoking`).
    """),
]
