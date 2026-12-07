"""Notebook 01 (section 1, Motivating Examples): when prediction misleads.

The model code of every predictive slide is copied from the slide; each example
then gets one exercise: the one change that reverses the model's conclusion.
"""
from _cells import code, exercise, md, slide

TITLE = "When Prediction Misleads"
ABOUT = """
Each example fits a predictive model, then asks for **one change** that
reverses its conclusion. Most models are the ones on the slides; examples 1 and 2
are in this notebook only. In the session we do the kidney-stone exercise
(example 3); the rest is take-home. The first cell checks that your environment has
everything the workshop needs.
"""
SLIDE_SECTIONS = ["1_"]
S = "1_"

CELLS = [
    md("## 0. Environment check"),
    code('''
        # Everything the workshop notebooks import. If this cell fails, see the setup slide.
        import sys
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import pgmpy
        import scipy
        import sklearn
        import statsmodels
        import statsmodels.formula.api as smf

        print("Python", sys.version.split()[0], "| pgmpy", pgmpy.__version__,
              "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__)
        try:  # the notebooks use pgmpy's dev branch (the next release)
            from pgmpy.identification import ID
        except ImportError:
            raise ImportError("pgmpy is too old: install it from requirements.txt") from None
        assert Path("../data/kidney_stones.csv").exists(), "Run this notebook from the notebooks/ folder."
    '''),

    md("""
        ## 1. Nicolas Cage and swimming-pool drownings

        Films Nicolas Cage appeared in and US swimming-pool drownings, 1999-2009
        (Tyler Vigen, *Spurious Correlations*; data from IMDb and CDC WONDER). A
        regression on 11 years of data:
    """),
    code('''
        d = pd.read_csv("../data/cage_drownings.dat", sep=" ")
        fit = smf.ols("drownings ~ films", data=d).fit()
        print(fit.params.round(2).to_string())
        print(f"R2 = {fit.rsquared:.2f}")
    '''),
    md("""
        Read as a recipe for action, the model says each film Cage skips saves
        about six lives.
    """),
    exercise(
        """How often does a correlation this strong appear by pure chance? The cell
        below draws 10,000 pairs of unrelated 11-year series. Count the pairs with
        $|r| \\geq 0.666$.""",
        '''
        rng = np.random.default_rng(0)
        x = rng.normal(size=(10_000, 11))  # 10,000 made-up "film" series
        y = rng.normal(size=(10_000, 11))  # 10,000 unrelated "drowning" series
        r = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y)])
        # Exercise: how many pairs have |r| >= 0.666?
        ''',
        '''
        rng = np.random.default_rng(0)
        x = rng.normal(size=(10_000, 11))  # 10,000 made-up "film" series
        y = rng.normal(size=(10_000, 11))  # 10,000 unrelated "drowning" series
        r = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y)])
        strong = np.abs(r) >= 0.666
        print(f"{strong.sum()} of 10,000 pairs ({strong.mean():.1%})")
        ''',
        """About 2.7% of unrelated pairs (273 of 10,000) correlate this strongly, in
        line with the regression's $p \\approx 0.025$. Compare thousands of series, as
        Vigen did, and dozens of such pairs are guaranteed."""),

    md("""
        ## 2. Do police cause crime?

        Police officers and violent crimes per 100,000 residents, averaged over
        1971-1992 for 59 US cities (Levitt, *AER* 1997; data from J. McCrary's
        replication archive).
    """),
    code('''
        d = pd.read_csv("../data/police_crime.dat", sep=" ")
        fit = smf.ols("violent ~ police", data=d).fit()
        print(fit.params.round(2).to_string())
        print(f"R2 = {fit.rsquared:.2f}")
        print(f"p = {fit.pvalues['police']:.0e}")
    '''),
    md("""
        Taken literally: ten fewer officers per 100,000 residents, 36 fewer
        violent crimes. Cut the police to cut crime?
    """),
    exercise(
        "Swap the roles: regress police on violent crime. Which model fits better?",
        '''
        rev = smf.ols("violent ~ police", data=d).fit()  # <- swap the two variables
        print(f"R2 = {rev.rsquared:.2f}")
        ''',
        '''
        rev = smf.ols("police ~ violent", data=d).fit()
        print(f"R2 = {rev.rsquared:.2f}")
        ''',
        """Both directions fit equally well ($R^2$ is the squared correlation, which
        is symmetric). The data cannot tell which way the arrow points; studies that
        use police increases unrelated to crime find that more police means *less*
        violent crime."""),

    md("""
        ## 3. Which kidney-stone treatment would you choose? *(live, 3 min)*

        700 patients treated for kidney stones (Charig et al., *BMJ* 1986; split by
        stone size in Julious and Mullee, *BMJ* 1994), as counts by treatment, stone
        size and outcome. A linear probability model (weighted least squares on the
        counts): the coefficient is the difference in success rates.
    """),
    slide(S, "A Model Says: Give Everyone Treatment B"),
    exercise(
        "Add stone size to the regression. Which treatment looks better now?",
        '''
        fit2 = smf.wls("success ~ treatment", data=k,  # <- add stone size
                       weights=k.n).fit()
        print(fit2.params.round(3).to_string())
        ''',
        '''
        fit2 = smf.wls("success ~ treatment + size", data=k,
                       weights=k.n).fit()
        print(fit2.params.round(3).to_string())
        ''',
        """The sign flips: given stone size, B is 5.4 points *worse*. Doctors gave A
        mostly to large stones, which are harder to treat (Simpson's paradox). Here
        adding a variable removes the bias; in the next example it creates one."""),

    md("""
        ## 4. Does smoking protect low-birth-weight babies?

        All 1991 US births with smoking and birth weight recorded (NCHS linked
        birth/infant death file), as counts by smoking, low birth weight (< 2500 g)
        and death in the first year. See Hernández-Díaz, Schisterman and Hernán,
        *AJE* 2006.
    """),
    slide(S, "A Model Says: Smoking Protects Low-Weight Babies"),
    exercise(
        """Fit the same regression on *all* babies, without conditioning on birth
        weight. Does smoking still look protective?""",
        '''
        fit2 = smf.wls("died ~ smoker", data=low,  # <- use all babies, b
                       weights=low.n).fit()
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
        """Across all babies, smokers' infants die more often (RR 1.54). Restricting
        to low-weight babies conditions on a *collider*: smoking and other, deadlier
        causes (such as birth defects) both lower birth weight, so a low-weight baby
        of a non-smoker more likely has one of those causes."""),

    md("""
        ## 5. Hormone therapy and heart disease

        Observational studies found that women on hormone therapy had 44% less heart
        disease (Nurses' Health Study, RR 0.56; Stampfer et al., *NEJM* 1991). The
        randomized trial found 29% *more* (WHI, HR 1.29; *JAMA* 2002). The
        patient-level data are not public, so there is no code for this example.
    """),

    md("""
        ## 6. Does winning the toss win the match?

        All IPL matches with a result, 2008-2026 (Cricsheet, ODC-By licence).
        `won`: did the toss winner win the match? `decision`: did they choose to bat
        or field?
    """),
    slide(S, "A Model Says: Always Field First"),
    exercise(
        """The toss itself is a coin flip. How often does the toss winner win, and is
        that different from 50%? (Hint: `scipy.stats.binomtest`.)""",
        '''
        print(f"toss winner won {t.won.mean():.1%} of {len(t)} matches")
        # Exercise: test whether this differs from 50%
        ''',
        '''
        from scipy.stats import binomtest

        print(f"toss winner won {t.won.mean():.1%} of {len(t)} matches")
        print(f"p = {binomtest(int(t.won.sum()), len(t)).pvalue:.2f}")
        ''',
        """Winning the toss barely matters (51.6%, not significant), and this
        comparison is causal because the toss is randomized. The choice to field is
        not randomized: captains field when dew and pitch favour chasing, so the
        9.3-point gap mixes the choice with the conditions."""),

    md("""
        ## Take-home

        Every model above predicts well. None of them answers *what happens if we
        intervene?* Answering that needs assumptions about the causal structure,
        which is what the rest of the workshop is about.
    """),
]
