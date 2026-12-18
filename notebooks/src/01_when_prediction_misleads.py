"""Notebook 01 (sections 1_ and 2_, When Prediction Misleads): five predictive models.

Covers the three examples of Section 1, the common examples of Sections 1-2:
1 Kidney stones (intervention), 2 Berkeley admissions (direct vs. total),
3 Birth weight (conditioning on a collider). Two more stay here as at-home sections:
4 Hormone therapy (a hidden common cause) and 5 Signalling proteins (which way the
arrows point); their slides were cut on 2026-12-18. Notebook 02 explains Examples 1-3
with causal graphs (Example 4 in an at-home section); notebook 04 learns Example 5's
graph. Yeast knockouts and pneumonia X-rays have full worked notebooks in appendix/08
and appendix/09.
2026-12-17: paper details, session markers and the take-home removed; plotting code in
plot(...) cells; the notebook ends with a summary.
"""
from _cells import code, md, plot, worked

TITLE = "When Prediction Misleads"
ABOUT = """
The three studies of Section 1, and two more to work through at home (sections 4
and 5, not on the slides). Each predictive model answers a **predictive question**
well; the decision we wanted needs a **causal question**:

1. **Kidney stones**: did puncture succeed more? vs. should we switch patients to puncture?
2. **Berkeley admissions**: are women admitted less? vs. do the panels discriminate against women?
3. **Birth weight**: which small babies died? vs. does smoking harm babies?
4. *(at home)* **Hormone therapy**: do users die less? vs. will prescribing hormones protect women?
5. *(at home)* **Signalling proteins**: which protein predicts Erk? vs. will inhibiting Akt lower Erk?

Two more examples have full worked notebooks: `../appendix/08_yeast_knockouts.ipynb`
(discovery) and `../appendix/09_pneumonia_hospital.ipynb` (transfer to a new hospital).
"""

CELLS = [
    md("## 0. Environment check"),
    code('''
        # The imports of this notebook, and a check that your environment has everything
        # the workshop needs. If this cell fails, see the setup slide.
        import sys
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import pgmpy
        import scipy
        import sklearn
        import statsmodels
        import statsmodels.formula.api as smf
        from pgmpy.datasets import load_dataset

        print("Python", sys.version.split()[0], "| pgmpy", pgmpy.__version__,
              "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__)
        try:  # the notebooks use pgmpy's dev branch (the next release)
            from pgmpy.identification import ID
        except ImportError:
            raise ImportError("pgmpy is too old: install it from requirements.txt") from None
        assert Path("../data/kidney_stones.csv").exists(), "Run this notebook from the notebooks/ folder."
        # Pre-fetch the pgmpy datasets used in notebooks 03-06 so they are cached locally
        for name in ("adult", "sachs_mixed", "sachs_continuous"):
            load_dataset(name)
        print("Cached pgmpy datasets: adult, sachs_mixed, sachs_continuous")
    '''),

    md("""
        ## 1. Should we switch patients to puncture?

        700 kidney-stone patients, treated with open surgery (`treatment = A`, 350
        patients) or a small-puncture procedure (`treatment = B`, 350 patients). The
        data are counts by treatment, stone size (`small` or `large`) and success
        (stone-free at 3 months). A linear probability model, weighted least squares on
        the counts, compares the overall success rates; `treatment[T.B]` is puncture
        minus open surgery. (Read only `fit.params`: on 8 count rows, the standard
        errors count rows, not patients.)
    """),
    code('''
        # 700 patients: A = open surgery, B = small puncture
        k = pd.read_csv("../data/kidney_stones.csv")
        fit = smf.wls("success ~ treatment", data=k,
                      weights=k.n).fit()
        print(fit.params.round(3).to_string())
    '''),
    md("""
        Split the same 700 patients by stone size, as on the slide *Example 1: Open
        Surgery Got the Harder Cases*:
    """),
    code('''
        patients = k.pivot_table(index="size", columns="treatment", values="n", aggfunc="sum")
        cured = k[k.success == 1].pivot_table(index="size", columns="treatment", values="n", aggfunc="sum")
        rates = cured / patients
        share_large = patients.loc["large"] / patients.sum()
        print("success rate by stone size and treatment:")
        print(rates.round(3).to_string())
        print("share with large stones:", share_large.round(2).to_dict())
    '''),
    plot('''
        # Plot: success rate by stone size, and the case mix
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.8))
        for sz, col in [("small", "#0F766E"), ("large", "#2563EB")]:
            ax1.plot(["A (open)", "B (puncture)"], rates.loc[sz], "o-", color=col, lw=2)
            ax1.annotate(f"{sz} stones", (1, rates.loc[sz, "B"]), xytext=(8, 0),
                         textcoords="offset points", va="center", fontsize=8, color=col)
        ov = k.groupby("treatment").apply(lambda g: (g.success * g.n).sum() / g.n.sum(), include_groups=False)
        ax1.plot(["A (open)", "B (puncture)"], ov[["A", "B"]], "o--", color="#64748B", lw=1.8)
        ax1.annotate("all patients", (1, ov["B"]), xytext=(8, 0),
                     textcoords="offset points", va="center", fontsize=8, color="#64748B")
        ax1.set(xlim=(-0.2, 1.6), ylim=(0.6, 1.0), ylabel="Success rate", title="Success by stone size")
        ax1.spines[["top", "right"]].set_visible(False)
        ax2.barh(["A (open)", "B (puncture)"], share_large[["A", "B"]], color="#2563EB", alpha=0.8)
        ax2.set(xlim=(0, 1), xlabel="Share with large stones", title="Case mix")
        ax2.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
    '''),
    md("""
        Open surgery (A) wins for **small stones** (93.1% vs 86.7%) **and** for
        **large stones** (73.0% vs 68.8%). Yet overall it looks worse (78.0% vs
        82.6%), because 75% of open-surgery patients had large, harder stones against
        only 23% of puncture patients.
    """),
    worked(
        "Add stone size (`size`) to the regression. Which procedure wins now?",
        '''
        fit2 = smf.wls("success ~ treatment + size", data=k,
                       weights=k.n).fit()
        print(fit2.params.round(3).to_string())
        ''',
        """The sign flips: adjusting for stone size, `treatment[T.B]` drops from
        `+0.046` to `-0.054`, so open surgery A beats puncture B by 5.4 percentage
        points. Stone size drives both which treatment a patient got and success (a
        *fork*), which creates Simpson's paradox. Here adding a feature fixed the
        answer; in section 3, conditioning on a variable *creates* the wrong sign
        instead."""),

    md("""
        ## 2. Do admissions panels discriminate against women?

        UC Berkeley graduate admissions, 1973, the six largest departments: 4,526
        applicants, as counts by gender, department and admission.
    """),
    code('''
        # 4,526 applicants, six largest departments (1973)
        u = pd.read_csv("../data/ucb_admissions.csv")
        fit = smf.wls("admitted ~ female", data=u,
                      weights=u.n).fit()
        print(fit.params.round(3).to_string())
    '''),
    worked(
        """Add `department` to the regression and compare department-by-department
        admission rates and applicant shares. Which table should you trust?""",
        '''
        fit2 = smf.wls("admitted ~ female + department", data=u,
                       weights=u.n).fit()
        print(f"female coefficient adjusted for department: {fit2.params['female']:+.3f}")
        apps = u.pivot_table(index="department", columns="female", values="n", aggfunc="sum")
        adm = u[u.admitted == 1].pivot_table(index="department", columns="female", values="n", aggfunc="sum")
        tbl = pd.DataFrame({
            "men %": (100 * adm[0] / apps[0]).round(1),
            "women %": (100 * adm[1] / apps[1]).round(1),
            "men share %": (100 * apps[0] / apps[0].sum()).round(1),
            "women share %": (100 * apps[1] / apps[1].sum()).round(1),
        })
        print(tbl.to_string())
        ''',
        """Adjusting for department flips the gender coefficient from -14.2 to +1.8
        percentage points: women were admitted at a higher rate in 4 of 6 departments.
        Yet 93% of women applied to the competitive departments C–F, against 49% of
        men. Unlike stone size, which came before the treatment, department choice lies
        *between* gender and admission (a *mediator*, on a chain). Adjusting for it
        gives the direct effect of the panels (+1.8), if men and women applying to the
        same department are equally qualified; leaving it out gives the total admission
        gap (-14.2). Both answer real, different questions. Full analysis:
        `../appendix/03_berkeley_admissions.ipynb`."""),

    md("""
        ## 3. Does smoking harm babies?

        3.0 million US births from 1991 with the mother's smoking recorded, as counts
        by smoking, low birth weight (< 2500 g) and death in the first year. Babies of
        smokers are more often small, so compare like with like: low-weight babies only.
    """),
    code('''
        # 3.0M US births (1991) as counts
        b = pd.read_csv("../data/birthweight_1991.csv")
        low = b[b.low_weight == 1]  # condition on weight
        fit = smf.wls("died ~ smoker", data=low,
                      weights=low.n).fit()
        print((1000 * fit.params).round(1).to_string())
    '''),
    worked(
        """Fit the same regression on *all* babies, without the weight filter. Does
        smoking still look protective?""",
        '''
        fit_bw = smf.wls("died ~ smoker", data=b, weights=b.n).fit()
        base, diff = fit_bw.params
        print(f"per 1000: {1000 * base:.1f} vs {1000 * (base + diff):.1f}, "
              f"RR = {(base + diff) / base:.2f}")
        ''',
        """Across all babies, smokers' infants die more often: 11.9 vs 7.7 per 1000,
        a relative risk of 1.54 (among low-weight babies it was 0.80). Kidney stones
        needed stone size in the comparison; here conditioning on birth weight *creates*
        the bias. (The 1.54 is not adjusted for the mother's age or income.)
        Notebook 02, section 7, shows why: low weight is a *collider*."""),

    md("""
        ## 4. Will prescribing hormones protect women?

        *At home: this example is not on the slides.* 1,017 women aged 50–79 from
        NHANES 1999–2002, followed for 15 years (`../data/hormone_therapy.csv`). The
        model adjusts for age and 8 recorded risks: smoking, obesity, diabetes, high
        blood pressure, fair or poor self-rated health, college, low income, race.
        All were measured at the NHANES interview, years after most users had
        started: the 358 current users had taken hormones for a median of 9 years
        (90% for at least 2), so these are measurements of prevalent users, not of
        women before they began. A Poisson regression on the 0/1 outcome is a
        working model for the risk ratio (its fitted values are rates, not
        probabilities: 13 of them exceed 1).
    """),
    code('''
        # 1,017 women (NHANES 1999-2002), followed 15 years
        h = pd.read_csv("../data/hormone_therapy.csv")
        h["died"] = ((h.months <= 180)
                     & (h.cause != "alive")).astype(int)
        risks = h.loc[:, "college":"fair_poor_health"]  # 8
        f = "died ~ hormones + age + " + " + ".join(risks)
        fit = smf.poisson(f, data=h).fit(disp=0)
        rr = np.exp(fit.params["hormones"])
        print(f"risk ratio = {rr:.2f}")
    '''),
    worked(
        """Drop the risks: what is the crude risk ratio? How far did adjusting for
        age and 8 risks move it towards the randomized trial's 0.98?""",
        '''
        crude = smf.poisson("died ~ hormones", data=h).fit(disp=0)
        print(f"crude risk ratio = {np.exp(crude.params['hormones']):.2f}")
        ''',
        """Crude: 0.55. Adjusting for age and 8 risks moved it to 0.69, towards the
        trial but nowhere near it: when a coin chose who took hormones, deaths did not
        fall (0.98). Two reasons the adjustment falls short: the risks are proxies of
        a hidden cause (notebook 06, section 7, draws such a graph: adjusting for proxies
        cannot shut its back door), and they were measured years after most users
        started, among women who stayed on hormones. Full analysis:
        `../appendix/05_hormone_therapy.ipynb`."""),

    md("""
        ## 5. Which protein controls Erk?

        *At home: this example is not on the slides.* The question: will inhibiting
        Akt lower Erk? 11 signalling molecules measured in single human T cells.
        Some cells also got a
        drug aimed at one molecule (`sachs.interventions`, one 0/1 column per drug;
        `cd3_cd28` is the standard stimulation, not a drug). Values are ln(x + 10) of
        the measured intensities. The regression below uses the 853 cells without a
        drug.
    """),
    code('''
        sachs = load_dataset("sachs_mixed")  # 11 molecules
        drugs = sachs.interventions.drop(columns="cd3_cd28")
        cells = sachs.data[~drugs.any(axis=1)]  # 853 T cells
        z = (cells - cells.mean()) / cells.std()
        others = " + ".join(z.columns.drop("erk"))
        fit = smf.ols(f"erk ~ {others}", data=z).fit()
        print(f"R2 = {fit.rsquared:.2f}")
        print(fit.params[["akt", "mek"]].round(2).to_string())
    '''),
    worked(
        """The regression points at Akt. Compare Erk in the cells treated with the
        Akt inhibitor (`aktinhib`), and with the Mek inhibitor U0126 (`u0126`),
        against the cells without a drug (`cells`). Which drug lowers Erk?""",
        '''
        for drug in ["aktinhib", "u0126"]:
            alone = (drugs[drug].astype(int) == 1) & (drugs.astype(int).sum(axis=1) == 1)
            shift = sachs.data.loc[alone, "erk"].mean() - cells.erk.mean()
            print(f"{drug}: {alone.sum()} cells, Erk shift {shift:+.2f} (ln(x+10) scale)")
        print("reference arrows at Erk and Akt:",
              sorted(e for e in sachs.ground_truth.edges() if "erk" in e or "akt" in e))
        ''',
        """Inhibiting Akt does not lower Erk (+0.13); inhibiting Mek does (-0.56). The
        drug blocks Akt's *activity*, not its measured level: in the inhibitor cells
        measured Akt still tracks Erk (correlation 0.879, against 0.871 without a
        drug) and is even slightly higher (+0.15). The reference graph has
        Mek → Erk → Akt, with PKA a parent of both Erk and Akt: Akt sits downstream
        of Erk, so it predicts Erk well, but blocking it leaves Erk unchanged. The
        regression fit the cells; it did not say which way the arrows point.
        Notebook 04 runs causal discovery on these cells."""),

    md("""
        ## Summary

        Each predictive model summarized the associations in its data; each question
        asked what happens when we act, which needs a causal answer:

        1. **Kidney stones:** adding stone size flips puncture's +4.6 points to -5.4:
           open surgery is better.
        2. **Berkeley admissions:** adding department turns the total gap (-14.2 points)
           into the direct effect (+1.8 points): no evidence the panels discriminate.
        3. **Birth weight:** restricting to low-weight babies flips the risk ratio from
           1.54 to 0.80: smoking does harm babies.
        4. *(at home)* **Hormone therapy:** age and 8 recorded risks leave a benefit
           (0.69) that the randomized trial did not find (0.98).
        5. *(at home)* **Signalling proteins:** the best predictor of Erk (Akt) sits
           downstream of it; blocking Akt does not lower Erk.

        Notebook 02 explains Examples 1–3 with causal graphs and one rule
        ($d$-separation), and Example 4 in an at-home section.
    """),
]
