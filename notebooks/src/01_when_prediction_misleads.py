"""Notebook 01 (sections 1_ and 2_, When Prediction Misleads): two predictive models.

Covers the two runnable code examples of Section 1, each testing a different causal
question type: 1 Kidney stones (intervention / policy), 2 UCB admissions (mechanism &
fairness: direct vs. total effect). Examples 3 (yeast discovery) and 4 (pneumonia
transfer/OOD) have full worked notebooks in appendix/08 and appendix/09. The
birth-weight collider exercise lives in notebook 02 (section 7).
"""
from _cells import code, exercise, md, slide

TITLE = "When Prediction Misleads"
ABOUT = """
Two peer-reviewed studies from Section 1, each bridging a **predictive question**
(which the model answers accurately) to a **causal question**:

1. **Kidney stones** — *intervention* ("what if we assign A vs. B?").
2. **UCB admissions** — *mechanism & fairness* ("direct committee bias vs. total gap?").

In the session (about 3 minutes): the environment check (section 0) and the
kidney-stones exercise (section 1). Section 2 is take-home (about 5 minutes).
For Section 1's other two question types, see `../appendix/08_yeast_knockouts.ipynb`
(discovery) and `../appendix/09_pneumonia_hospital.ipynb` (transfer / OOD).
"""
SLIDE_SECTIONS = ["1_", "2_"]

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
        ## 1. Should we choose puncture over open surgery? *(live, 3 min)*

        700 kidney-stone patients treated with either open surgery (`treatment = A`,
        350 patients) or percutaneous nephrolithotomy, a small-puncture procedure
        (`treatment = B`, 350 patients; Charig et al., *BMJ* 1986; split by stone
        size in Julious and Mullee, *BMJ* 1994). The data are counts by treatment,
        stone size (`small` < 2 cm, `large` >= 2 cm), and clinical success. A linear
        probability model (weighted least squares on the counts) compares overall
        success rates. (Note: `smf.wls` on 8 count rows gives exact point estimates
        in `fit.params`, but its SEs treat 8 rows as 8 observations rather than 700
        patients, so read `fit.params` only.)
    """),
    slide("1_", "Example 1: Should We Choose Puncture Over Open Surgery?"),
    md("""
        Split the same 700 patients by stone size, as on the slide *Example 1: Open
        Surgery Got the Harder Cases*:
    """),
    code('''
        patients = k.pivot_table(index="size", columns="treatment", values="n", aggfunc="sum")
        cured = k[k.success == 1].pivot_table(index="size", columns="treatment", values="n", aggfunc="sum")
        rates = cured / patients
        print("success rate by stone size and treatment:")
        print(rates.round(3).to_string())
        print("share with large stones:", (patients.loc["large"] / patients.sum()).round(2).to_dict())

        # Quick visual: rates by stratum + case mix
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 2.8))
        for sz, col in [("small", "#0F766E"), ("large", "#2563EB")]:
            ax1.plot(["A (open)", "B (puncture)"], rates.loc[sz], "o-", color=col, lw=2, label=f"{sz} stones")
        ov = k.groupby("treatment").apply(lambda g: (g.success * g.n).sum() / g.n.sum(), include_groups=False)
        ax1.plot(["A (open)", "B (puncture)"], ov[["A", "B"]], "o--", color="#64748B", lw=1.8, label="all patients")
        ax1.set(ylim=(0.6, 1.0), ylabel="Success rate", title="Success by stone size")
        ax1.spines[["top", "right"]].set_visible(False)
        ax1.legend(frameon=False, fontsize=8)
        share_large = patients.loc["large"] / patients.sum()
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
    exercise(
        "Add stone size (`size`) to the regression. Which procedure wins now?",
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
        """The sign flips: adjusting for stone size, `treatment[T.B]` drops from
        `+0.046` to `-0.054`—open surgery A beats puncture B by 5.4 percentage
        points (matching notebook 02's exact adjustment formula to three decimals).
        Stone size drives both treatment choice and recovery (a *fork*), creating
        Simpson's paradox. Here adding a feature fixed the answer; in notebook 02
        (section 7) we will see a 3-million-birth case where conditioning on a
        variable *creates* the wrong sign instead."""),

    md("""
        ## 2. Was Berkeley biased against women? *(take-home)*

        UC Berkeley graduate admissions, fall 1973, six largest departments: 4,526
        applicants (Bickel, Hammel and O'Connell, *Science* 1975).
    """),
    slide("1_", "Example 2: Was Berkeley Biased Against Women?"),
    exercise(
        """Add `department` to the regression and compare department-by-department
        admission rates and applicant shares. Which table should you trust?""",
        '''
        fit2 = smf.wls("admitted ~ female", data=u,  # <- add department
                       weights=u.n).fit()
        print(fit2.params.round(3).to_string())
        ''',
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
        """Adjusting for department flips the gender coefficient from `-14.2 pp` to
        `+1.8 pp`: women were admitted at a higher rate in 4 of 6 departments. Yet 93%
        of women applied to competitive departments C–F (vs. 49% of men). Unlike
        kidney stones (where stone size preceded treatment), department choice lies
        *between* gender and admission (a *mediator* / chain): adjusting isolates
        direct committee bias (`+1.8 pp`), while unadjusted captures the total
        admission gap (`-14.2 pp`). Worked analysis: `../appendix/03_berkeley_admissions.ipynb`."""),

    md("""
        ## Take-home

        Each predictive model in Section 1 estimates $P(Y \\mid X)$ accurately—the
        mistake is reading that answer as a **causal** answer:

        1. **Intervention (kidney stones):** adjusting for stone size flips `+4.6` → `-5.4 pp`.
        2. **Mechanism & fairness (UCB admissions):** adjusting for department shifts from *total* gap (`-14.2 pp`) to *direct* committee effect (`+1.8 pp`).
        3. **Discovery (yeast knockouts):** top predictors (Lasso/Elastic-net) need not be causal levers (`../appendix/08_yeast_knockouts.ipynb`).
        4. **Transfer / OOD (pneumonia X-rays):** high pooled AUC can hide a hospital shortcut that fails at a new site (`../appendix/09_pneumonia_hospital.ipynb`).

        Notebook 02 introduces causal graphs, turns these intuitions into one rule
        ($d$-separation), and adds the birth-weight paradox (where adding a feature
        *breaks* the answer).
    """),
]
