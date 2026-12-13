"""Notebook 01 (sections 1_ and 2_, When Prediction Misleads): four predictive models.

One section per example on the slides: 1 Whickham, 2 birth weight, 3 IPL toss,
4 TPX2/NUF2. The model code of every predictive slide is copied from the slide;
the twist slide after it becomes an exercise: the one change that reverses or
tests the model's conclusion. Merged on 2026-12-11 from the old notebooks
01_motivating_examples and 02_unknown_graphs.
"""
from _cells import code, exercise, md, slide

TITLE = "When Prediction Misleads"
ABOUT = """
Four examples, numbered as on the slides. Each fits the predictive model from its
slide, then asks for **one change** that reverses or tests the model's conclusion.
In the session (about 3 minutes): the environment check (section 0) and the
smoking exercise (section 1). Sections 2-4 are take-home (about 15 minutes).
"""
SLIDE_SECTIONS = ["1_", "2_"]

CELLS = [
    md("## 0. Environment check"),
    code('''
        # The imports of this notebook, and a check that your environment has everything
        # the workshop needs. If this cell fails, see the setup slide.
        import sys
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import pgmpy
        import scipy
        import sklearn
        import statsmodels
        import statsmodels.formula.api as smf
        from pgmpy.datasets import load_dataset
        from scipy.stats import binomtest, ttest_ind

        print("Python", sys.version.split()[0], "| pgmpy", pgmpy.__version__,
              "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__)
        try:  # the notebooks use pgmpy's dev branch (the next release)
            from pgmpy.identification import ID
        except ImportError:
            raise ImportError("pgmpy is too old: install it from requirements.txt") from None
        assert Path("../data/whickham.csv").exists(), "Run this notebook from the notebooks/ folder."
        # Pre-fetch the pgmpy datasets used in notebooks 03-06 so they are cached locally
        for name in ("adult", "sachs_mixed", "sachs_continuous"):
            load_dataset(name)
        print("Cached pgmpy datasets: adult, sachs_mixed, sachs_continuous")
    '''),

    md("""
        ## 1. Does smoking help you live longer? *(live, 3 min)*

        1,314 women in Whickham, UK, current or never smokers, surveyed in 1972-74 and
        traced 20 years later (Appleton, French and Vanderpump, *The American
        Statistician* 1996), as counts by smoking, age group at the survey (18-64,
        65+) and outcome. A linear probability model (weighted least squares on the
        counts): the coefficient is the difference in 20-year death rates. (Note:
        `smf.wls` on aggregated count rows gives exact point estimates in `fit.params`,
        but its standard errors and p-values treat the 8 rows as 8 observations rather
        than 1,314 women, so read `fit.params` only.)
    """),
    slide("1_", "Example 1: Does Smoking Help You Live Longer?"),
    md("""
        The same women split by age group, as on the slide *Example 1: The Smokers
        Were Younger*:
    """),
    code('''
        women = w.pivot_table(index="age", columns="smoker", values="n", aggfunc="sum")
        deaths = w[w.died == 1].pivot_table(index="age", columns="smoker", values="n", aggfunc="sum")
        print("died within 20 years (columns: smoker)")
        print((deaths / women).round(3).to_string())
        print("share who smoked:", (women[1] / women.sum(axis=1)).round(2).to_dict())
    '''),
    md("""
        Under 65, smokers died more often (0.182 vs 0.121); at 65 and over, about
        equally often. Only 20% of the older women smoked, against half of the
        younger ones, and the older women were the most likely to die.
    """),
    exercise(
        "Add age group to the regression. Does smoking still look protective?",
        '''
        fit2 = smf.wls("died ~ smoker", data=w,  # <- add age group
                       weights=w.n).fit()
        print(fit2.params.round(3).to_string())
        ''',
        '''
        fit2 = smf.wls("died ~ smoker + age", data=w,
                       weights=w.n).fit()
        print(fit2.params.round(3).to_string())
        ''',
        """The sign flips: adjusting for age group, smokers are 5.4 points *more*
        likely to die (a variance-weighted average of +6.1 points under 65 and +0.2
        at 65+; notebook 02's population-standardized adjustment gives +5.0). Age
        decides both who smokes and who dies, so the overall comparison mixes smoking
        with age (Simpson's paradox). Here adding a variable removes the bias;
        example 2 shows that this is not a general rule."""),
    md("""
        Worked analysis, with the causal graph and pgmpy's adjustment set:
        `../appendix/02_whickham_smoking.ipynb`.
    """),

    md("""
        ## 2. Does smoking protect low-birth-weight babies? *(take-home)*

        The 3.0 million US births of 1991 with the mother's smoking recorded (NCHS
        linked birth/infant death file), as counts by smoking, low birth weight
        (< 2500 g) and death in the first year (Hernández-Díaz, Schisterman and
        Hernán, *AJE* 2006).
    """),
    slide("1_", "Example 2: Does Smoking Protect Low-Birth-Weight Babies?"),
    exercise(
        """Fit the same regression on *all* babies, without conditioning on birth
        weight. Does smoking still look protective?""",
        '''
        fit2 = smf.wls("died ~ smoker", data=low, weights=low.n).fit()  # <- use all babies: b, b.n
        base, diff = fit2.params
        print(f"per 1000: {1000 * base:.1f} vs {1000 * (base + diff):.1f}, "
              f"RR = {(base + diff) / base:.2f}")
        ''',
        '''
        fit2 = smf.wls("died ~ smoker", data=b,
                       weights=b.n).fit()
        base, diff = fit2.params
        print(f"per 1000: {1000 * base:.1f} vs {1000 * (base + diff):.1f}, "
              f"RR = {(base + diff) / base:.2f}")
        ''',
        """Across all babies, smokers' infants die more often: 11.9 vs 7.7 per 1000,
        relative risk 1.54 (among low-weight babies it was 0.80). Restricting to
        low-weight babies blocks the mediated path through weight and conditions on a
        *collider*: smoking and other, deadlier causes (such as birth defects) both
        lower birth weight, so a low-weight baby of a non-smoker more likely has one
        of those causes. (Unadjusted RR 1.54 removes that collider bias, though it
        still does not adjust for maternal confounders such as age or income.)
        Whickham needed age in the comparison; here conditioning on weight creates
        the bias. The numbers cannot tell the two apart; the causal graph decides."""),
    md("""
        Worked analysis, with the paths that conditioning opens and birth defects in
        the data: `../appendix/04_birth_weight.ipynb`.
    """),

    md("""
        ## 3. Should the toss winner field first? *(take-home)*

        All IPL matches with an outright winner, 2008-2026 (Cricsheet, ODC-By licence),
        one row per match. `won`: did the toss winner win the match? `decision`: did
        they choose to bat or field?
    """),
    slide("1_", "Example 3: Should the Toss Winner Field First?"),
    exercise(
        """The toss itself is a coin flip. How often does the toss winner win, and is
        that different from 50%? (Hint: `binomtest`, imported at the top.)""",
        '''
        print(f"toss winner won {t.won.mean():.1%} of {len(t)} matches")
        print(f"chose to field: {(t.decision == 'field').mean():.1%}")
        # Exercise: test whether the toss winner's win rate differs from 50%
        ''',
        '''
        print(f"toss winner won {t.won.mean():.1%} of {len(t)} matches")
        print(f"chose to field: {(t.decision == 'field').mean():.1%}")
        print(f"p = {binomtest(int(t.won.sum()), len(t)).pvalue:.2f}")
        ''',
        """Winning the toss gives a 51.6% win rate (p = 0.29), and this comparison is
        causal: a fair coin decides who wins the toss, so nothing about the teams can
        confound it. The captain's choice to field is not randomized: 66.5% of toss
        winners fielded, and stronger teams (or asymmetric team preferences) can both
        win more often and prefer to chase—mixing team strength with the fielding
        decision. (Note: symmetric match conditions like dew or pitch affect both
        teams symmetrically and cannot by themselves bias the toss winner's fielding
        gap upward; in fact, chasing won 54.7% whether the toss winner fielded or
        batted. Also, when 66.5% choose to field, a +9.3-point fielding advantage
        implies a 51.5% toss-winner win rate, consistent with 51.6%.) Only the coin
        points into the toss; unrecorded team factors also point into the choice."""),
    md("""
        Worked analysis, with the effects pgmpy can identify and how strong an
        unrecorded condition would have to be: `../appendix/06_ipl_toss.ipynb`.
    """),

    md("""
        ## 4. Will knocking down TPX2 lower NUF2? *(take-home)*

        Which gene regulates which? In a Perturb-seq screen, CRISPR silences one gene
        in each cell and the cell's whole transcriptome is read. For most pairs of
        genes, nobody can draw the causal graph. Here, one row per K562 cell from the
        essential-gene screen (Replogle et al., *Cell* 2022, via CausalBench):
        normalized expression of the genes TPX2 and NUF2. `knockdown` says which gene
        was silenced in that cell: `none` for the unperturbed cells.
    """),
    slide("2_", "Example 4: Will Knocking Down TPX2 Lower NUF2?"),
    md("""
        The model learned from a correlation. TPX2 $\\rightarrow$ NUF2,
        NUF2 $\\rightarrow$ TPX2 and a hidden common cause all fit it equally well
        (slide *Example 4: Which Gene Regulates Which?*):
    """),
    code('''
        r = np.log1p(ctrl[["TPX2", "NUF2"]]).corr().iloc[0, 1]  # on the log scale
        print(f"r(TPX2, NUF2) = {r:.2f} in {len(ctrl):,} unperturbed cells")
        print(f"no TPX2 detected in {(ctrl.TPX2 == 0).mean():.0%} of them")
    '''),
    exercise(
        """Test the prediction. 212 cells had TPX2 silenced. By how much does NUF2
        change in those cells, compared with the unperturbed cells?""",
        '''
        kd = g[g.knockdown == "TPX2"]  # cells with TPX2 silenced
        print(f"TPX2 is zero in {(kd.TPX2 == 0).mean():.0%} of these {len(kd)} cells")
        # Exercise: relative change of mean NUF2 in kd compared with ctrl
        # Optional: Welch t-test on np.log1p(kd.NUF2) vs np.log1p(ctrl.NUF2) using ttest_ind
        ''',
        '''
        kd = g[g.knockdown == "TPX2"]  # cells with TPX2 silenced
        print(f"TPX2 is zero in {(kd.TPX2 == 0).mean():.0%} of these {len(kd)} cells")
        change = kd.NUF2.mean() / ctrl.NUF2.mean() - 1
        tstat = ttest_ind(np.log1p(kd.NUF2), np.log1p(ctrl.NUF2), equal_var=False).statistic
        print(f"NUF2 after silencing TPX2: {change:+.0%} (Welch t = {tstat:.1f}, log scale)")
        ''',
        """TPX2 is gone in every cell (CausalBench keeps cells at or below the 10th
        percentile of control cells, which is 0 for TPX2), but NUF2 barely moves:
        $-2\\%$ against the predicted $-45\\%$, with $t = -0.7$ on the log scale.
        Seeing and doing disagree."""),
    exercise(
        """Maybe the arrow points the other way. Compute seeing and doing for
        NUF2 $\\rightarrow$ TPX2 (404 cells had NUF2 silenced).""",
        '''
        def seeing(cause, effect):
            """Predicted change in `effect` when `cause` is absent (unperturbed cells)."""
            fit = smf.ols(f"{effect} ~ I({cause} > 0)", data=ctrl).fit()
            return fit.params["Intercept"] / ctrl[effect].mean() - 1


        print(f"seeing, NUF2 -> TPX2: {seeing('NUF2', 'TPX2'):+.0%}")
        # Exercise: doing, the change in TPX2 in cells with NUF2 silenced
        ''',
        '''
        def seeing(cause, effect):
            """Predicted change in `effect` when `cause` is absent (unperturbed cells)."""
            fit = smf.ols(f"{effect} ~ I({cause} > 0)", data=ctrl).fit()
            return fit.params["Intercept"] / ctrl[effect].mean() - 1


        print(f"seeing, NUF2 -> TPX2: {seeing('NUF2', 'TPX2'):+.0%}")
        kd = g[g.knockdown == "NUF2"]
        print(f"doing,  NUF2 -> TPX2: {kd.TPX2.mean() / ctrl.TPX2.mean() - 1:+.0%} ({len(kd)} cells)")
        ''',
        """Seeing $-20\\%$, doing $+3\\%$: neither gene regulates the other. Both are
        mitotic genes, switched on together when a cell prepares to divide. The cell
        cycle is a hidden common cause: it creates the association, and silencing
        either gene leaves the other untouched. Nothing in the unperturbed data
        alone tells you this."""),
    md("""
        Worked analysis, with the three graphs tested, the cell cycle traced, and a
        pair of genes whose knockdowns reveal a direction:
        `../appendix/07_gene_knockdowns.ipynb`.
    """),

    md("""
        ## Take-home

        Every model above estimates what we *see* accurately, and none answers *what
        happens if we intervene?* A hidden common cause (examples 1 and 4) or a
        comparison within a common effect (example 2) separates seeing from doing.
        Only a randomized assignment (the toss) or an experiment (the knockdowns)
        answers the question from data alone; otherwise it needs assumptions about the
        causal structure, a causal graph, which is what notebook 02 starts with.

        Five more examples, cut from the slides, as worked notebooks:

        - `../appendix/01_cage_drownings.ipynb`: Nicolas Cage films and pool drownings, a strong correlation by chance.
        - `../appendix/03_berkeley_admissions.ipynb`: Berkeley admissions, where department reverses the gender gap and the causal graph decides which table to read.
        - `../appendix/05_hormone_therapy.ipynb`: hormone therapy and heart disease (observational studies vs. the WHI randomized trial).
        - `../appendix/08_yeast_knockouts.ipynb`: predicting yeast gene deletions from observational expression (IDA vs. Lasso).
        - `../appendix/09_pneumonia_hospital.ipynb`: chest X-ray pneumonia classifiers learning hospital markers instead of disease.
    """),
]
