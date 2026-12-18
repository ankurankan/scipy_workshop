"""Appendix notebook 01: Nicolas Cage films vs. swimming-pool drownings.

The one motivating example in which the association is a coincidence. The causal
analysis asks which graphs could produce it, tests the independence the "no
edge" graph implies, and measures how often chance, drift and selection produce
a correlation this strong, how fragile it is, and why causal tools do not
rescue it. Cut slides: sections/cut_for_length.tex ("Example 1: Nicolas Cage
and Swimming Pool Drownings", "A Regression Says: Stop Nicolas Cage").
"""
from _cells import code, md

TITLE = "Nicolas Cage Films and Swimming-Pool Drownings: A Correlation by Chance"
ABOUT = """
From 1999 to 2009, the number of films Nicolas Cage appeared in and the number of
people in the US who drowned after falling into a swimming pool rose and fell
together (r = 0.67). This notebook asks what a causal analysis can say about a
correlation that is almost certainly a coincidence: which causal graphs could
produce it, how often chance alone does, how fragile it is, and why neither a
regression nor causal tools can turn it into a reason to act.
"""

CELLS = [
    md("""
        ## 1. The problem

        Each year from 1999 to 2009, the number of films Nicolas Cage appeared in and
        the number of people in the US who drowned after falling into a swimming pool
        went up and down together. The question a decision-maker would ask: **if Cage
        made fewer films, would fewer people drown?**

        The example is a joke, but the template is common: two yearly series move
        together, a regression fits them well, and the fit is read as a lever
        (advertising and sales, a policy and a crime rate). The predictive analysis
        below concludes that each Cage film goes with about six more drownings, and
        suggests a decision: pay Nicolas Cage not to act.

        In the workshop's other examples the association is real but not causal. Here
        it is almost certainly a coincidence, which makes it a clean test of what a
        causal analysis can and cannot do with a correlation.
    """),
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf
        from scipy import stats

        from pgmpy.base import ADMG
        from pgmpy.causal_discovery import PC
        from pgmpy.ci_tests import Pearsonr, PearsonrEquivalence
        from pgmpy.identification import ID

        RED, BLUE = "#C82828", "#234BC8"  # the workshop's colours: red = the thing to notice
    '''),

    md("""
        ## 2. The data

        The pair comes from Tyler Vigen's *Spurious Correlations* (website, and the
        book from Hachette, 2015). Vigen compared thousands of yearly series and
        published the pairs that matched best; this is one of the best known. Two
        series, one value per year, 1999-2009:

        - `films`: the number of films Nicolas Cage appeared in that year, counted
          from IMDb.
        - `drownings`: deaths in the US by drowning after a fall into a swimming pool,
          from CDC WONDER, the CDC's interface to the national death-certificate data
          (deaths counted by underlying cause).

        The values are read from the chart data of Vigen's archived page (see
        `../data/README.md`). That is all we have: 11 rows, no other variables, no
        later years.
    """),
    code('''
        d = pd.read_csv("../data/cage_drownings.dat", sep=" ")
        print(d.to_string(index=False))
        print()
        print(d[["films", "drownings"]].describe().round(1).loc[["count", "mean", "min", "max"]].to_string())
    '''),
    code('''
        fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6, 4))
        top.plot(d.year, d.films, "o-", color="0.35")
        bottom.plot(d.year, d.drownings, "s-", color=BLUE)
        peak = d[d.year == 2007]
        for ax, col in [(top, "films"), (bottom, "drownings")]:
            ax.plot(peak.year, peak[col], "o", ms=13, mfc="none", mec=RED, mew=2, clip_on=False)
            ax.spines[["top", "right"]].set_visible(False)
        top.set_ylabel("Cage films")
        bottom.set_ylabel("pool drownings (US)")
        bottom.set_xticks(d.year[::2])
        top.set_title("Two series, one value per year; circled: 2007", loc="left", fontsize=10)
    '''),
    md("""
        Drownings range from 85 to 123 a year (mean 100.4), films from 1 to 4 (mean
        2.3). One year stands out in both: 2007, Cage's busiest year (4 films, tied
        with 2009) is also the year with the most drownings (123).

        ## 3. The naive analysis

        Regress drownings on films by ordinary least squares and read the slope.
    """),
    code('''
        fit = smf.ols("drownings ~ films", data=d).fit()
        print(fit.params.round(2).to_string())
        print(f"R2 = {fit.rsquared:.2f}, p (slope) = {fit.pvalues['films']:.3f}, "
              f"r = {d.films.corr(d.drownings):.3f}")

        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(d.films, d.drownings, "o", color="0.35", alpha=0.7)
        grid = np.array([1, 4])
        ax.plot(grid, fit.params["Intercept"] + fit.params["films"] * grid, "--", color=RED)
        ax.annotate("2007", (4, 123), xytext=(-30, -4), textcoords="offset points")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Cage films that year")
        ax.set_ylabel("pool drownings (US)")
        ax.set_title("dashed: least-squares fit", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    '''),
    md("""
        Drownings = 87.13 + 5.82 × films, with $R^2 = 0.44$ and $p = 0.025$ for the
        slope ($r = 0.666$). Read as a recipe for action: each film Cage skips saves
        about six lives.

        Nothing is wrong with the fit as a description of these 11 years. The question
        is wrong. The regression answers *in years when Cage made more films, how many
        drownings did we see?* (**seeing**). The decision needs *if Cage made fewer
        films, how many people would drown?* (**doing**).

        ## 4. The causal analysis

        ### Step 1: Which causal graphs could produce the correlation?

        Seeing equals doing only under particular causal graphs. With two variables
        there are four candidates:

        1. Films → Drownings: the films cause the drownings.
        2. Drownings → Films: the drownings cause the films.
        3. Films ↔ Drownings: a hidden common cause $U$ drives both (a fork,
           Films ← $U$ → Drownings). An ADMG (acyclic directed mixed graph) writes it
           as a bidirected edge `<>` instead of drawing $U$.
        4. No edge: the two are unrelated, and the correlation is chance.

        For each graph, pgmpy's `ID` algorithm returns the formula for
        $P(\\text{Drownings} \\mid do(\\text{Films}))$, the distribution of drownings
        if we set the number of films ourselves.
    """),
    code('''
        def candidate(edges):
            return ADMG(edge_list=edges, exposures=["Films"], outcomes=["Drownings"])

        graphs = {"1. Films -> Drownings": [("Films", "Drownings", "->")],
                  "2. Drownings -> Films": [("Drownings", "Films", "->")],
                  "3. Films <> Drownings": [("Films", "Drownings", "<>")],
                  "4. no edge": []}
        for name, edges in graphs.items():
            formula = ID().identify(candidate(edges)).to_latex().replace(r" \\mid ", " | ")
            print(f"{name:24s} P(Drownings | do(Films)) = {formula}")
    '''),
    md("""
        Only under graph 1 is doing the same as seeing: then the regression slope, 5.8
        drownings per film, would be the effect (if the relation is linear). Under the other three,
        $P(\\text{Drownings} \\mid do(\\text{Films})) = P(\\text{Drownings})$: Cage's
        schedule changes nothing. In graph 3 the association flows along the back-door
        path Films ← $U$ → Drownings, which carries association but no effect.

        Graphs 1, 2 and 3 all permit an association, so the data cannot choose among
        them. (An open path permits one but does not guarantee it: two paths can
        cancel, and a dependence that is not linear can have a Pearson correlation of
        zero.) What decides is whether each graph is plausible:

        1. Films → Drownings needs a mechanism from a film's release to a fall into a
           pool. The only story one can tell (people watching a film are not at the
           pool) predicts *fewer* drownings, and a Cage film is one of hundreds of
           films released each year.
        2. Drownings → Films: films are cast and shot a year or more before release;
           no plausible path runs from pool deaths to casting decisions.
        3. A common cause would have to push both up in the same years, 2007 above
           all. Weather may drive pool drownings, but not Cage's release schedule. A
           shared trend over the years (population, the economy) is the first common
           cause to suspect for two yearly series; Step 4 checks for one.
        4. No edge makes a testable claim: Films ⟂ Drownings. We test it next.

        ### Step 2: Test the independence that graph 4 implies

        `pgmpy.ci_tests.Pearsonr` tests $X \\perp Y \\mid Z$ with the (partial)
        correlation; with $Z$ empty it is the ordinary Pearson test. Its null
        hypothesis is zero correlation (independence, if the data are jointly
        normal), and calling the test returns `True` when it does *not* reject.
    """),
    code('''
        test = Pearsonr(data=d)
        for alpha in [0.05, 0.01]:
            independent = test(X="films", Y="drownings", Z=[], significance_level=alpha)
            print(f"alpha = {alpha}: independent = {independent} "
                  f"(r = {test.statistic_:.3f}, p = {test.p_value_:.3f})")
    '''),
    md("""
        At the 5% level the test rejects independence ($r = 0.666$, $p = 0.025$); at 1%
        it does not. What *reject* means here: *if* the two series were independent, a
        correlation at least this strong would turn up in about 2.5% of 11-year
        samples. It does not say which of graphs 1-3 holds, since all three permit a
        correlation. And the p-value assumes the pair was chosen before anyone looked
        at the data; Vigen chose it *because* it correlated (Step 5). The next steps
        check how much weight "$p = 0.025$ with $n = 11$" can bear.

        ### Step 3: How often does chance alone produce r = 0.666?

        Draw 10,000 pairs of unrelated 11-year series (independent normal values) and
        count the pairs that correlate at least this strongly, in either direction.
        The film counts are small integers, not normal values, so as a check that uses
        the actual data we also shuffle the film counts across the years 10,000 times
        (a permutation test).
    """),
    code('''
        def corr_rows(a, b):
            """Pearson r of each row of a with the same row of b."""
            a = a - a.mean(axis=1, keepdims=True)
            b = b - b.mean(axis=1, keepdims=True)
            return (a * b).sum(axis=1) / np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))

        rng = np.random.default_rng(0)
        x = rng.normal(size=(10_000, 11))  # 10,000 made-up "film" series
        y = rng.normal(size=(10_000, 11))  # 10,000 unrelated "drowning" series
        r_obs = d.films.corr(d.drownings)
        strong = np.abs(corr_rows(x, y)) >= r_obs - 1e-12
        print(f"unrelated series: {strong.sum()} of 10,000 pairs ({strong.mean():.1%})")
        shuffled = np.array([rng.permutation(d.films) for _ in range(10_000)])
        r_perm = corr_rows(shuffled, np.tile(d.drownings, (10_000, 1)))
        print(f"shuffled film counts: {(np.abs(r_perm) >= r_obs - 1e-12).mean():.1%}")
    '''),
    code('''
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ax.hist(corr_rows(x, y), bins=60, color="0.7")
        for side in [-r_obs, r_obs]:
            ax.axvline(side, color=RED, ls="--")
        ax.set_xlabel("r between two unrelated 11-year series (10,000 simulated pairs)")
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(f"dashed: |r| = {r_obs:.3f}, Cage and drownings", loc="left", fontsize=10)
    '''),
    md("""
        About 2.7% of unrelated pairs (273 of 10,000) correlate this strongly, and 2.1%
        of the shuffles do, in line with $p = 0.025$. With only 11 points, the
        correlation between two unrelated series is spread out widely (the histogram).
        Rare for one pair chosen in advance; not rare at all when many pairs are
        compared.

        ### Step 4: Short, trending series make chance correlations common

        Yearly series often drift: each year's value is last year's plus a change. Two
        independent drifting series often correlate strongly by chance; Yule (1926)
        called these "nonsense correlations", and Granger and Newbold (1974) showed
        that regressions of one on the other look significant far too often. Turn the
        same 10,000 pairs into drifting series (random walks: cumulative sums of the
        same draws). Then check whether *our* two series drift: a shared trend over
        the years would be a common cause (graph 3), and conditioning on the year
        would remove it.
    """),
    code('''
        walks = corr_rows(x.cumsum(axis=1), y.cumsum(axis=1))
        print(f"unrelated random walks: {(np.abs(walks) >= r_obs).mean():.1%} of pairs reach |r| >= {r_obs:.3f}")
        for col in ["films", "drownings"]:
            r, p = stats.pearsonr(d.year, d[col])
            print(f"{col}: r with year = {r:.2f} (p = {p:.2f}), lag-1 autocorrelation = {d[col].autocorr():.2f}")
        test(X="films", Y="drownings", Z=["year"])
        print(f"films and drownings given the year: partial r = {test.statistic_:.2f}, p = {test.p_value_:.3f}")
        changes = d.diff().dropna()
        print(f"year-to-year changes: r = {changes.films.corr(changes.drownings):.2f}")
    '''),
    md("""
        Drift raises the chance rate from 2.7% to 23.3%: between trending series a
        correlation of 0.67 means very little, and a shared trend is a common source
        of spurious correlations between yearly series. Not in this pair, though.
        Neither series has a significant trend (r with the year 0.36 and 0.02, $p =
        0.28$ and $0.95$) or positive autocorrelation, conditioning on the year leaves
        the partial correlation at 0.70 ($p = 0.023$), and the year-to-year changes
        correlate as well ($r = 0.74$). No trend explains it, which leaves graph 3
        without a plausible candidate. What remains is coincidence, and the next step shows how
        coincidences of this size are produced.

        ### Step 5: The pair was selected from many

        Vigen did not pick these two series in advance: he compared thousands of
        yearly series and published the pairs that matched best. A test at the 5%
        level passes about one unrelated pair in 20; screen many pairs and many pass.
        Simulate a smaller screen: 1,000 unrelated 11-year series, all pairs.
    """),
    code('''
        rng = np.random.default_rng(1)
        series = rng.normal(size=(1_000, 11))
        r_all = np.corrcoef(series)[np.triu_indices(1_000, k=1)]  # every pair once
        print(f"{len(r_all):,} pairs; {(np.abs(r_all) >= r_obs).sum():,} reach |r| >= {r_obs:.3f}; "
              f"the best: |r| = {np.abs(r_all).max():.2f}")
        alpha = 0.05 / len(r_all)  # Bonferroni: a 5% chance of any false alarm in the screen
        t = stats.t.ppf(1 - alpha / 2, df=9)
        print(f"Bonferroni: p < {alpha:.1e}, i.e. |r| >= {t / np.sqrt(9 + t**2):.3f} with 11 years")
    '''),
    md("""
        A screen of 1,000 unrelated series turns up 12,806 pairs at least as strongly
        correlated as Cage and drownings, and its best pair reaches $|r| = 0.97$, far
        stronger than the published one. Correcting for the number of comparisons
        (Bonferroni) would demand $|r| \\geq 0.981$ from 11 years: even the best chance
        pair falls short, and 0.666 is nowhere near. Vigen's screen compared thousands
        of series, so it had at least this many chances. The p-value of Step 2 is
        valid only for a pair chosen before looking.

        ### Step 6: How fragile is it? Leave one year out

        A relationship measured over 11 years should not hinge on one year. Drop each
        year in turn and recompute the correlation and its p-value.
    """),
    code('''
        rows = []
        for year in d.year:
            rest = d[d.year != year]
            r, p = stats.pearsonr(rest.films, rest.drownings)
            rows.append({"year left out": year, "r": round(r, 2), "p": round(p, 3)})
        print(pd.DataFrame(rows).to_string(index=False))
    '''),
    md("""
        Without 2007 (Cage's 4 films, the 123 drownings) $r$ drops from 0.67 to 0.49
        and $p$ rises to 0.152; leaving out 2003 also costs significance ($p =
        0.072$). Every other year leaves $r$ between 0.65 and 0.75. Much of the
        correlation rests on the one year in which both series peaked.

        ### Step 7: What "fail to reject" means with 10 or 11 years

        Without 2007, `Pearsonr` no longer rejects independence. That does not show
        the series are independent. A test of *near*-independence asks the opposite
        question: pgmpy's `PearsonrEquivalence` takes $|\\rho| \\geq \\delta$ as its null
        hypothesis, so rejecting it concludes that any dependence is smaller than
        $\\delta$ (here 0.1). First, what each test can detect with this little data:
    """),
    code('''
        ten = d[d.year != 2007]
        print("without 2007, Pearsonr says independent:", Pearsonr(data=ten)(X="films", Y="drownings", Z=[]))
        r_crit = {}
        for n in [11, 10]:
            t = stats.t.ppf(0.975, df=n - 2)
            r_crit[n] = t / np.sqrt(n - 2 + t**2)  # the |r| at which p = 0.05
            print(f"n = {n}: rejects at 5% only if |r| >= {r_crit[n]:.2f}")

        rng = np.random.default_rng(2)  # 10,000 samples of 11 years with a real correlation of 0.3
        a = rng.normal(size=(10_000, 11))
        b = 0.3 * a + np.sqrt(1 - 0.3**2) * rng.normal(size=(10_000, 11))
        print(f"true rho = 0.3: rejected in {(np.abs(corr_rows(a, b)) >= r_crit[11]).mean():.0%} of samples")
    '''),
    code('''
        eq = PearsonrEquivalence(data=ten, delta_threshold=0.1)
        print(f"without 2007, |rho| < 0.1? {eq(X='films', Y='drownings', Z=[])} (p = {eq.p_value_:.2f})")
        # the same test, for a sample correlation of exactly 0 (Fisher z, as in pgmpy)
        z = stats.norm.ppf(0.95) / np.arctanh(0.1)
        print(f"r = 0 with 11 years: p = {stats.norm.cdf(-np.sqrt(11 - 3) * np.arctanh(0.1)):.2f}; "
              f"years needed for p < 0.05: {np.ceil(3 + z**2):.0f}")
    '''),
    md("""
        With 11 years, `Pearsonr` rejects only correlations of 0.60 or more (0.63 with
        10), and a real but modest dependence ($\\rho = 0.3$) would be detected in
        about 14% of samples. In the other direction, the equivalence test cannot
        conclude near-independence ($p = 0.87$); even a sample correlation of exactly 0
        would give $p = 0.39$ with 11 years, and it would take 272 years to show
        $|\\rho| < 0.1$. With this little data neither "reject" nor "fail to reject" is
        strong evidence either way. The case against a causal link rests on the
        missing mechanism (Step 1), not on a test.

        ### Step 8: Causal discovery does not rescue a chance finding

        Constraint-based discovery algorithms such as PC build the graph from CI tests.
        With two variables, PC's output is Step 2's test: an edge if the test rejects,
        none if it does not. Films → Drownings and Drownings → Films imply the same
        independencies (none), so PC cannot orient the edge either.
    """),
    code('''
        for alpha in [0.05, 0.01]:
            pdag = PC(ci_test="pearsonr", significance_level=alpha, show_progress=False).fit(
                d[["films", "drownings"]]).causal_graph_
            print(f"alpha = {alpha}: directed {sorted(pdag.directed_edges)}, "
                  f"undirected {sorted(pdag.undirected_edges)}")
    '''),
    md("""
        At 5% PC draws an undirected edge between films and drownings; at 1% it draws
        none. The algorithm adds no information beyond the one test, and it cannot know
        that the pair was selected from thousands. The same holds downstream:
        identification (Step 1) takes the graph as given, and an effect estimated
        under graph 1 would return the regression slope, 5.8 drownings per film.
        Causal tools make assumptions explicit and check what can be checked; they do
        not turn a coincidence into evidence.

        ### Step 9: What would convince us: a mechanism and replication

        A chance finding fails on new data; a real one replicates. The honest test
        uses years that played no part in choosing the pair: 2010 onward, which IMDb
        and CDC WONDER have but this file does not. Splitting the 11 years we have is
        no substitute, as the next cell shows.
    """),
    code('''
        for label, part in [("1999-2004", d[d.year <= 2004]), ("2005-2009", d[d.year >= 2005])]:
            r, p = stats.pearsonr(part.films, part.drownings)
            print(f"{label}: n = {len(part)}, r = {r:.2f}, p = {p:.2f}")
    '''),
    md("""
        Both halves correlate ($r = 0.54$ and $0.71$), but neither is significant ($p
        = 0.27$ and $0.18$): five or six points cannot test anything. Worse, both
        halves belong to the 11 years on which the pair was selected, so their
        agreement is not independent evidence. Replication needs new years. And even
        a correlation that replicated would only rule out chance: to act on it, we
        would still need a mechanism, and a causal graph under which doing equals
        seeing.

        ## 5. Take-home

        - **A good fit says what we saw, not what happens if we act.** $R^2 = 0.44$
          and $p = 0.025$ describe 11 years. Doing equals seeing only under a graph
          with the arrow Films → Drownings and no back door, and no such graph is
          plausible here.
        - **Chance correlations between short yearly series are common.** About 2.7%
          of unrelated pairs reach $r = 0.666$, far more when the series drift, and a
          screen of many series finds thousands. This one leans on a single year.
        - **Causal tools do not rescue a chance finding.** A CI test with 11 points is
          weak in both directions, and discovery and identification inherit what goes
          into them. Ask for a mechanism, and for replication on data that played no
          part in finding the pattern.

        **Sources.** T. Vigen, *Spurious Correlations*, Hachette 2015 (data: IMDb;
        CDC WONDER, Centers for Disease Control and Prevention). G. U. Yule, "Why do
        we sometimes get nonsense-correlations between time-series?", *Journal of the
        Royal Statistical Society* 89(1), 1926. C. W. J. Granger and P. Newbold,
        "Spurious regressions in econometrics", *Journal of Econometrics* 2(2), 1974.
    """),
]
