"""Appendix 06: should the toss winner field first? (IPL cricket, Cricsheet data).

The randomization angle: the toss is a coin flip, so its effect needs no
adjustment; the choice to bat or field is made by the captain, so its effect is
confounded by conditions nobody recorded. Naive gap, causal graph with a latent,
identification, a balance check, adjustment for season, an E-value, what the
toss itself can say, and what would settle the question.
"""
from _cells import code, md

TITLE = "Should the Toss Winner Field First?"
ABOUT = """
In IPL cricket, captains who win the toss and choose to field first win 9.3
points more often than those who choose to bat. Is that the effect of the
choice? This notebook contrasts a randomized "treatment" (winning the toss, a
coin flip) with a chosen one (the decision to field), uses pgmpy to show which
of the two effects these data can identify, and asks how strong an unrecorded
condition would have to be to explain the gap.
"""

CELLS = [
    md("""
        ## 1. The question

        A cricket match starts with a coin toss. The captain who wins it chooses
        whether their team **bats first** (and sets a target) or **fields first**
        (bowls, then chases the target). In the Indian Premier League (IPL), a
        Twenty20 league where each side bats for at most 20 overs, captains have
        chosen to field more and more often. The choice is made before every match,
        and it is one of the few things a captain controls before a ball is bowled.

        A predictive analysis of every IPL match from 2008 to 2026 finds that toss
        winners who fielded first won **54.7%** of their matches, against **45.3%**
        for those who batted first: a gap of **9.3 percentage points**, with
        p = 0.002. Read as a recipe for action, the model says: *always field
        first*.

        That reading treats an association (**seeing**: toss winners who fielded won
        more) as the effect of an action (**doing**: had they fielded, they would have
        won more). This notebook asks when the two coincide. The toss itself gives a
        clean contrast: it is decided by a coin, while the choice after it is not.
    """),

    md("""
        ## 2. The data

        [Cricsheet](https://cricsheet.org/downloads/) publishes ball-by-ball data and
        match information for professional cricket, under the Open Data Commons
        Attribution licence (ODC-By). `../data/ipl_toss.py` reads the match
        information files of the IPL archive (`ipl_csv2.zip`, downloaded on
        2026-12-06) and keeps one row per match **with an outright winner**: 16 ties
        decided by a super over and 9 matches without a result are left out
        (`../data/README.md`); rain-shortened matches decided by the
        Duckworth-Lewis method are kept.

        Each row is written from the toss winner's side and has three columns:

        * `season`: Cricsheet's label, e.g. `2007/08` for IPL 2008 and `2020/21` for
          IPL 2020 (there is one IPL season per calendar year, so we number them in
          order as `year`);
        * `decision`: what the toss winner chose, `bat` or `field` (first);
        * `won`: 1 if the toss winner won the match.

        The file does *not* record the teams, the venue, the date or whether the
        match was played at night. Keep that in mind: it decides what we can adjust
        for later.
    """),
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        from scipy.stats import binomtest, norm

        from pgmpy.base import DAG
        from pgmpy.ci_tests import ChiSquare
        from pgmpy.identification import ID, Adjustment

        COLOURS = {"naive": "#C82828", "adjusted": "#234BC8"}

        t = pd.read_csv("../data/ipl_matches.csv")
        year = {label: 2008 + i for i, label in enumerate(sorted(t.season.unique()))}
        t["year"] = t.season.map(year)
        t["field"] = (t.decision == "field").astype(int)
        print(t.sample(4, random_state=1).to_string())
    '''),
    code('''
        per_season = t.groupby("year").size()
        print(f"{len(t):,} matches, IPL {t.year.min()}-{t.year.max()} "
              f"({len(per_season)} seasons, {per_season.min()}-{per_season.max()} matches each)")
        print(f"toss winner chose to field: {t.field.sum()} ({t.field.mean():.1%})")
        print(f"toss winner won the match:  {t.won.sum()} ({t.won.mean():.1%})")
        for first, last in [(2008, 2012), (2022, 2026)]:
            print(f"chose to field in {first}-{last}: {t.field[t.year.between(first, last)].mean():.0%}")
    '''),
    md("""
        Two thirds of toss winners chose to field, and the share changed a lot over
        time: from 50% in the first five seasons to 78% in the last five.
    """),
    code('''
        share = 100 * t.groupby("year").field.mean()
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ax.plot(share.index, share, "o-", color="grey")
        ax.axhline(50, color="grey", linewidth=0.8, linestyle=":")
        ax.set_ylim(0, 100)
        ax.set_xticks(range(2008, 2027, 2))
        ax.set_xlabel("IPL season")
        ax.set_ylabel("% of toss winners\\nwho chose to field")
        print("figure: share of toss winners who chose to field, by season")
    '''),

    md("""
        ## 3. The naive analysis

        Regress the result on the decision. With a 0/1 outcome, the coefficient of
        `field` is the difference in win rates (a linear probability model), the
        same model as in the workshop's opening examples (workshop notebook 01).
    """),
    code('''
        naive = smf.ols("won ~ field", data=t).fit()
        lo, hi = naive.conf_int().loc["field"]
        print(naive.params.round(3).to_string())
        print(f"gap: {100 * naive.params['field']:.1f} points "
              f"(95% CI {100 * lo:.1f} to {100 * hi:.1f}), p = {naive.pvalues['field']:.3f}")
        table = t.groupby("decision").won.agg(won="sum", matches="count")
        table["win rate (%)"] = (100 * table.won / table.matches).round(1)
        print(table.to_string())
    '''),
    md("""
        Toss winners who fielded won 443 of 810 matches (54.7%); those who batted won
        185 of 408 (45.3%). The gap of 9.3 points (95% CI 3.4 to 15.3) is far too
        large to be chance. As a *prediction* this is fine: if you see that a
        captain chose to field, bet a little more on their team.

        As advice ("you should field") it is a causal claim, and nothing in the
        regression supports it. Captains do not choose at random. They field when
        they expect chasing to be easier, and whatever makes them expect that (the
        pitch, dew in the evening, the strengths of the two sides) may also decide
        who wins. To see which comparisons are fair, we draw the causal graph.

        ## 4. The causal analysis

        ### 4.1 The causal graph

        Think of one team in one match. The variables:

        * **Toss**: the team won the toss (a coin flip);
        * **Field first**: the team fielded first;
        * **Win**: the team won;
        * **Season**: recorded. Squads, venues and playing styles change from season
          to season (the 2009 season was played in South Africa, 2020 in the UAE);
        * **Conditions**: *not recorded*. Pitch, dew, venue, and the relative
          strength and style of the two teams.

        The arrows. The toss only decides who chooses, so its one arrow goes into
        Field first. The captain's choice depends on Season and Conditions, and
        Season shapes Conditions. The result depends on the choice, on Season and on
        Conditions. Some conditions, such as dew, change how much the choice
        matters; others, such as a stronger team or a home ground, help one side
        whatever it chooses. Both are arrows from Conditions into Win. Conditions is
        a **latent** (unrecorded) variable; pgmpy's `DAG` takes it in `latents`.
    """),
    code('''
        graph = DAG([("Toss", "Field first"), ("Field first", "Win"),
                     ("Season", "Field first"), ("Season", "Win"), ("Season", "Conditions"),
                     ("Conditions", "Field first"), ("Conditions", "Win")],
                    latents={"Conditions"})

        pos = {"Toss": (0, 0), "Field first": (1.4, 0), "Win": (3.6, 0),
               "Conditions": (2.5, 1.0), "Season": (2.5, 2.2)}
        fig, ax = plt.subplots(figsize=(6.5, 3))
        box = {node: ax.text(*xy, node, ha="center", va="center", bbox=dict(
                   boxstyle="round", fc="white", ec="grey", ls="--" if node in graph.latents else "-"))
               for node, xy in pos.items()}
        for u, v in graph.edges():  # arrows clipped at the label boxes
            ax.annotate("", xy=pos[v], xytext=pos[u], arrowprops=dict(
                arrowstyle="-|>", color="grey", shrinkA=3, shrinkB=3,
                patchA=box[u].get_bbox_patch(), patchB=box[v].get_bbox_patch(),
                linestyle="--" if u in graph.latents else "-"))
        ax.set_xlim(-0.4, 4.0); ax.set_ylim(-0.4, 2.5); ax.axis("off")
        print("figure: the causal graph (dashed: not recorded)")
    '''),

    md("""
        ### 4.2 Identification: which effects can these data answer?

        An effect is **identified** if it can be computed from the distribution of
        the recorded variables. The graph decides this, before we look at the data.

        * **Toss → Win.** No arrow points into Toss, so there is no **backdoor
          path** (a path that starts with an arrow into the exposure) from Toss to
          Win. The empty set is a valid **adjustment set**: the plain comparison of
          toss winners and losers is causal. That is what randomization buys.
        * **Field first → Win.** Field first has three causes. Toss has no other
          arrows, so no path runs through it. `Field first ← Season → Win` is a
          **fork** through a recorded variable and is blocked by adjusting for
          Season. `Field first ← Conditions → Win` is a fork through an unrecorded
          variable, and no set of recorded variables blocks it.

        pgmpy's `Adjustment` searches for a valid adjustment set among the recorded
        variables. The ID algorithm (Shpitser and Pearl 2006) is more general: it
        returns a formula whenever the effect can be computed from the recorded
        variables in *any* way (adjustment, front door, or otherwise), and `False`
        when it cannot.
    """),
    code('''
        def question(g, exposure):
            return g.with_role("exposures", exposure).with_role("outcomes", "Win")


        for exposure in ["Toss", "Field first"]:
            identified, found = Adjustment().identify(question(graph, exposure))
            formula = ID().identify(question(graph, exposure))
            print(f"{exposure:11s}: adjustment set "
                  f"{identified.get_role('adjustment') if found else 'none exists'}; "
                  f"ID: {'identified' if formula else 'not identified'}")

        recorded = DAG(graph.edges())  # the same graph if Conditions had been recorded
        identified, found = Adjustment().identify(question(recorded, "Field first"))
        print("if Conditions were recorded, adjust for:", identified.get_role("adjustment"))
    '''),
    md("""
        The toss effect is identified with the empty adjustment set. The effect of
        fielding first is not identified, by adjustment or by any other formula:
        more matches of the same kind cannot answer it. It would need the conditions
        recorded (then {Season, Conditions} would do), or a different design.

        ### 4.3 The effect of winning the toss

        Because the toss is randomized, we just compare. Each row is a toss winner;
        the toss loser of the same match won exactly when the toss winner lost. If
        the toss did not matter, toss winners would win 50% of matches.
    """),
    code('''
        wins, n = int(t.won.sum()), len(t)
        toss = binomtest(wins, n)
        ci = toss.proportion_ci()
        se = np.sqrt(wins / n * (1 - wins / n) / n)
        print(f"toss winners won {wins} of {n:,}: {wins / n:.1%} "
              f"(SE {100 * se:.1f} points, 95% CI {ci.low:.1%} to {ci.high:.1%})")
        print(f"p = {toss.pvalue:.2f} against 50%")
        print(f"won the toss vs lost it: {100 * (2 * wins / n - 1):.1f} points "
              f"(95% CI {100 * (2 * ci.low - 1):.1f} to {100 * (2 * ci.high - 1):.1f})")
    '''),
    md("""
        Toss winners won 628 of 1,218 matches, 51.6% (standard error 1.4 points;
        95% CI 48.7% to 54.4%; p = 0.29). Winning the toss changes a team's chance
        of winning by 3.1 points compared with losing it, with a 95% confidence
        interval from −2.6 to 8.8 points: compatible with no effect and with an
        advantage of several points. Whatever its size, this estimate is causal
        without adjusting for anything. It covers matches with an outright result:
        the 16 ties and 9 no-results are not in the file (section 2), so it is the
        effect of the toss on winning a match that produced a winner. In the
        workshop this pattern returns with the marketing emails: they were assigned
        at random, like the toss, so the plain comparison of emailed and other
        customers is causal.

        ### 4.4 Is the choice as good as random? A balance check

        In a randomized experiment the treatment is independent of everything that
        happened before it. That is testable: any **pre-treatment** variable should
        be independent of the treatment. Checking this for the toss needs a variable
        that differs between the two teams (team strength, home ground); this file
        has none, and season is the same for both teams of a match.

        For the *choice*, season is a pre-treatment variable. A chi-square test
        from `pgmpy.ci_tests` asks whether `field ⊥ year`. A second test asks
        whether season predicts the result once the choice is known,
        `won ⊥ year | field`: season can only confound the gap if it is related to
        both.
    """),
    code('''
        test = ChiSquare(data=t[["year", "field", "won"]])
        for x, y, z in [("field", "year", []), ("won", "year", ["field"])]:
            independent = test(X=x, Y=y, Z=z, significance_level=0.05)
            given = f" | {', '.join(z)}" if z else ""
            print(f"{x} ⊥ {y}{given}: independent = {independent}, chi2 = {test.statistic_:.1f} "
                  f"(df {test.dof_}), p = {test.p_value_:.2g}")
    '''),
    md("""
        The choice fails the balance check badly (chi-square 147.6 on 18 degrees of
        freedom, p = 2.1e-22): it is not as good as random, as the trend in section 2
        showed. Season, however, shows no detectable association with the result
        given the choice (p = 0.4). So season is related to the treatment but not
        detectably to the outcome, and adjusting for it should change little. Let
        us check.

        ### 4.5 Adjusting for season

        First by **stratification**: compare fielders and batters within eras of
        about five seasons.
    """),
    code('''
        t["era"] = pd.cut(t.year, [2007, 2012, 2017, 2021, 2026],
                          labels=["2008-12", "2013-17", "2018-21", "2022-26"])
        by_era = t.pivot_table(index="era", columns="decision", values="won",
                               aggfunc="mean", observed=True)
        by_era["gap"] = by_era.field - by_era.bat
        by_era = (100 * by_era).round(1)
        by_era["matches"] = t.groupby("era", observed=True).size()
        by_era["% field"] = (100 * t.groupby("era", observed=True).field.mean()).round().astype(int)
        print(by_era.to_string())
    '''),
    md("""
        The gap is there in every era (between 6.0 and 14.2 points), while the
        share of toss winners who field rose from 50% to 78%. Now by **regression**
        with one indicator per season (season fixed effects): the coefficient of
        `field` is then a weighted average of the within-season gaps.
    """),
    code('''
        adjusted = smf.ols("won ~ field + C(year)", data=t).fit()
        gaps = {"naive": naive, "adjusted for season": adjusted}
        fig, ax = plt.subplots(figsize=(6, 1.6))
        for i, (name, model) in enumerate(gaps.items()):
            gap = 100 * model.params["field"]
            lo, hi = 100 * model.conf_int().loc["field"]
            print(f"{name:20s} {gap:4.1f} points (95% CI {lo:.1f} to {hi:.1f}), "
                  f"p = {model.pvalues['field']:.3f}")
            ax.errorbar(gap, i, xerr=[[gap - lo], [hi - gap]], fmt="o", capsize=4,
                        color=COLOURS["naive" if name == "naive" else "adjusted"])
        ax.axvline(0, color="grey", linewidth=0.8)
        ax.set_yticks([0, 1], list(gaps)); ax.set_ylim(1.6, -0.6)
        ax.set_xlabel("win-rate gap, field first minus bat first (points)")
    '''),
    md("""
        Adjusting for season moves the gap from 9.3 to 9.0 points (95% CI 2.7 to
        15.4). As the tests predicted, the only recorded pre-match variable explains
        almost none of it. That does not make the 9.0 points causal: the backdoor
        path through the unrecorded Conditions is still open. The bias it causes
        could go either way. If stronger sides tend to field when they win the
        toss, the gap overstates the value of fielding; if captains field mostly in
        conditions where fielding first helps little, it could understate it.

        ### 4.6 How strong would a hidden condition have to be?

        We cannot block the backdoor path through Conditions, but we can ask how
        strong it would have to be to explain the gap away. Express the effect as a
        risk ratio $RR$ (win rate when fielding first divided by win rate when
        batting first). An unrecorded condition $U$ has two strengths, beyond
        season: its risk ratio with the choice, $RR_{EU}$ (how much more common it
        is in one decision than in the other), and with the result, $RR_{UD}$ (how
        much it changes the win rate). Such a condition can move the risk ratio by
        at most the **bias factor** $B = RR_{EU} RR_{UD} / (RR_{EU} + RR_{UD} - 1)$
        (Ding and VanderWeele, *Epidemiology* 2016), so it can explain the gap away
        only if $B$ reaches $RR$. The **E-value** (VanderWeele and Ding, *Annals of
        Internal Medicine* 2017) is the strength at which it can, when the two
        strengths are equal:

        $$E = RR + \\sqrt{RR\\,(RR - 1)}.$$

        With unequal strengths, one can be below $E$ if the other is above it. The
        same formula applied to the lower confidence limit gives the strength that
        could make the gap no longer significant. We get the season-adjusted risk
        ratio from a Poisson regression with robust standard errors (Zou, *Am. J.
        Epidemiol.* 2004).
    """),
    code('''
        def e_value(rr):
            rr = max(rr, 1 / rr)
            return rr + np.sqrt(rr * (rr - 1))


        def moves(p_field, p_bat, rr_ud):
            """How much a binary condition moves the risk ratio: present in shares p_field and
            p_bat of the fielding and batting decisions, multiplying the win rate by rr_ud."""
            return (1 + (rr_ud - 1) * p_field) / (1 + (rr_ud - 1) * p_bat)


        poisson = smf.glm("won ~ field + C(year)", data=t,
                          family=sm.families.Poisson()).fit(cov_type="HC0")
        rr = np.exp(poisson.params["field"])
        rr_lo, rr_hi = np.exp(poisson.conf_int().loc["field"])
        e, e_lo = e_value(rr), e_value(rr_lo)
        print(f"risk ratio adjusted for season: {rr:.2f} (95% CI {rr_lo:.2f} to {rr_hi:.2f})")
        print(f"E-value: {e:.2f} for the estimate, {e_lo:.2f} for the lower confidence limit")
        print(f"present in 100% and {1 / e:.0%} of the decisions, win rate x {e:.2f}: "
              f"moves the risk ratio by {moves(1, 1 / e, e):.2f}")
        print(f"present in {0.35 * e:.0%} and 35% of the decisions, win rate x {e:.2f}: "
              f"moves the risk ratio by {moves(0.35 * e, 0.35, e):.2f}")
    '''),
    md("""
        The season-adjusted risk ratio is 1.20 (95% CI 1.05 to 1.37). With equal
        strengths, an unrecorded condition would need a risk ratio of 1.69 with both
        the choice and the result to explain it away; with unequal strengths, a
        weaker tie on one side needs a stronger one on the other. And the bias
        factor is a bound, reached only in an extreme case: a condition present in
        every match where the toss winner fielded and in 59% of those where they
        batted, multiplying the win rate by 1.69 (say from 40% to 68%), moves the
        risk ratio by the full 1.20. The same two strengths with more ordinary
        prevalences, 59% of the fielding and 35% of the batting decisions, move it
        by only 1.13. To make the gap no longer significant, 1.29 on both sides
        could be enough.

        **Benchmark against what we recorded.** How strong is season, measured the
        same way? Take "the match is from 2022-26" as a binary condition $U$. Its
        risk ratio with the choice is $RR_{EU}$ (how much more common it is among
        fielding decisions), with the result $RR_{UD}$ (the larger ratio of win
        rates between eras, among fielders or among batters), and its bias factor
        $B$ is the most a confounder of that strength could move the risk ratio.
    """),
    code('''
        late = t.year >= 2022
        rr_choice = late[t.field == 1].mean() / late[t.field == 0].mean()
        win = t.groupby(["decision", np.where(late, "2022-26", "2008-21")]).won.mean().unstack()
        ratio = win["2022-26"] / win["2008-21"]
        rr_result = np.maximum(ratio, 1 / ratio).max()
        bias = rr_choice * rr_result / (rr_choice + rr_result - 1)
        print(f"2022-26 matches: {late[t.field == 1].mean():.0%} of fielding decisions, "
              f"{late[t.field == 0].mean():.0%} of batting decisions (RR_EU = {rr_choice:.2f})")
        print("toss winner's win rate (%) by decision and era:")
        print((100 * win).round(1).to_string())
        print(f"RR_UD = {rr_result:.2f}; bias factor B = {bias:.2f}")
    '''),
    md("""
        Era is strongly tied to the choice ($RR_{EU}$ = 1.79, above the E-value) but
        only weakly to the result ($RR_{UD}$ = 1.09), so a confounder like it could
        move the risk ratio by at most a factor of 1.04, far less than the observed
        1.20. A hidden condition must be tied to *both*. The obvious candidate is the
        relative strength of the two teams: it surely affects the result, and it
        would affect the choice if strong sides prefer to chase. Whether its ties
        are strong enough, a bias factor of 1.20 (1.69 on each side, if equal), or
        1.05 to remove significance (1.29 on each side), is a question for cricket
        experts, not for these data; the bias factor and the E-value turn "there may
        be confounding" into numbers they can argue about.

        ### 4.7 Can the randomized toss answer the question?

        The toss is randomized and affects the result only through who fields first.
        That makes it an **instrumental variable** for the choice, and it gives an
        estimate of the effect of fielding first without adjusting for Conditions,
        at the price of one strong assumption: fielding first is worth the same
        $\\delta$ points in every match.

        Under that assumption, a toss winner is a random one of the two teams (50%),
        gains $\\delta/2$ when fielding first and loses $\\delta/2$ when batting first.
        With a share $f$ of toss winners fielding, they win
        $P = 0.5 + \\delta\\,(f - 0.5)$ of matches, so $\\delta = (P - 0.5)/(f - 0.5)$
        (the Wald estimator). A bootstrap over matches gives its uncertainty.
    """),
    code('''
        f, p = t.field.mean(), t.won.mean()
        delta = (p - 0.5) / (f - 0.5)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, size=(2000, n))  # 2000 bootstrap samples of matches
        boot = (t.won.to_numpy()[idx].mean(axis=1) - 0.5) / (t.field.to_numpy()[idx].mean(axis=1) - 0.5)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"effect of fielding first from the toss: {100 * delta:.1f} points "
              f"(95% CI {100 * lo:.1f} to {100 * hi:.1f})")
        for d in [0, naive.params["field"]]:
            print(f"if fielding first were worth {100 * d:.1f} points, "
                  f"toss winners would win {0.5 + d * (f - 0.5):.1%} (observed {p:.1%})")
    '''),
    md("""
        The toss gives 9.5 points, close to the naive 9.3, but with a 95% interval
        from −7.0 to 26.8 points. With no effect, toss winners would win 50.0%; with
        a 9.3-point effect, 51.5%. The observed 51.6% fits both, so the toss cannot
        tell them apart. And the assumption of the same effect in every match is
        doubtful: dew, for one, makes fielding first worth more in some matches than
        in others.

        **What would settle it.** A randomized choice: if the toss winner's decision
        were itself made by a second coin flip, the comparison of fielders and
        batters would be causal, just as the toss comparison is. How many matches
        would it take to detect a 9.3-point effect?
    """),
    code('''
        z = norm.ppf(0.975) + norm.ppf(0.80)  # 5% two-sided test, 80% power
        effect = naive.params["field"]
        per_arm = 2 * z**2 * 0.5 * 0.5 / effect**2
        print(f"{per_arm:.0f} matches per arm, {2 * per_arm:.0f} in all "
              f"(about {2 * per_arm / per_season.mean():.0f} IPL seasons)")
        power = norm.cdf(effect / np.sqrt(0.5 / (n / 2)) - norm.ppf(0.975))
        print(f"power with our {n:,} matches split evenly: {power:.0%}")
    '''),
    md("""
        About 900 matches (898), fewer than the 1,218 we have. If fielding first
        were worth 9.3 points, a coin-flip choice over these 1,218 matches would
        have detected it with 90% probability. The data are not too few; they come
        from the wrong design.

        ## 5. Take-home

        * **The toss is randomized**, so its effect is identified with an empty
          adjustment set: toss winners won 51.6% of the matches with an outright
          result, +3.1 points against toss losers (95% CI −2.6 to 8.8), compatible
          with no effect and with a small advantage.
        * **The choice is not.** The 9.3-point gap is seeing, not doing. Season, the
          only recorded pre-match variable, predicts the choice but not detectably
          the result, and adjusting for it leaves 9.0 points. The backdoor path
          through unrecorded conditions stays open: a hidden condition with risk
          ratios of 1.29 on both sides could make the gap non-significant.
        * **These data cannot settle bat versus field**, and neither can the toss
          (95% CI −7.0 to 26.8 points). A randomized choice could, with about 900
          matches. The workshop's randomized marketing emails play the role of the
          toss.

        *Data:* Cricsheet IPL match data (cricsheet.org, ODC-By), 1,218 matches with
        an outright winner, 2008-2026.
    """),
]
