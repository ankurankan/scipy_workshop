"""Notebook 05 (opening of Part 1: three questions, three datasets): meet the data.

About 10 minutes. Loads the three workshop datasets and asks one descriptive
question of each, so that the later notebooks can start from the analysis.
"""
from _cells import code, exercise, md

TITLE = "Meet the Data"
ABOUT = """
Three questions, three datasets. **Marketing:** did an email bring customers to
the website (Hillstrom, a randomized experiment)? **Biology:** if a gene is silenced, which
other genes respond (K562 knockdown cells)? **Society:** does education raise
income (UCI Adult census extract)? About 10 minutes, take-home: run the cells, then
do the exercises; the ones marked *optional* go further.
"""

CELLS = [
    code('''
        import numpy as np
        import pandas as pd
        from pgmpy.datasets import load_dataset
    '''),

    md("""
        ## 1. Marketing: the Hillstrom email experiment

        64,000 customers who bought in the last year were randomly split into three
        groups of about 21,300: a men's merchandise email, a women's merchandise
        email, or no email (K. Hillstrom, MineThatData challenge, 2008). Over the
        next two weeks we see whether they visited the website (`visit`), bought
        (`conversion`) and how much they spent (`spend`). Everything else was
        recorded *before* the emails went out.
    """),
    code('''
        mkt = pd.read_csv("../data/hillstrom.csv")
        mkt["email"] = (mkt.segment != "No E-Mail").astype(int)  # 1 = got either email
        print(mkt.shape)
        print(mkt.head(3).T.to_string())
    '''),
    md("""
        Because the emails were assigned by lot, customers with and without an email
        should look alike *before* the email. A quick balance check on three
        pre-treatment variables:
    """),
    code('''
        print(mkt.groupby("email")[["history", "recency", "newbie"]].mean().round(2).to_string())
    '''),
    exercise(
        """Compare the visit and purchase rates of customers with
        and without an email. Because of randomization, the difference is the
        causal effect of the email.""",
        '''
        rates = mkt.groupby("email")[["visit"]].mean()  # <- add "conversion"
        print(rates.round(4).to_string())
        ''',
        '''
        rates = mkt.groupby("email")[["visit", "conversion"]].mean()
        print(rates.round(4).to_string())
        print(f"effect on visits: {rates.visit[1] - rates.visit[0]:+.1%} points, "
              f"on purchases: {rates.conversion[1] - rates.conversion[0]:+.2%} points")
        ''',
        """An email raises the visit rate from 10.6% to 16.7% (+6.1 points) and the
        purchase rate from 0.57% to 1.07% (+0.5 points). The groups were balanced
        before the email (mean spend last year $241 vs. $243), so these differences
        are causal effects. This is the ground truth we try to recover later from
        a deliberately biased subsample."""),
    exercise(
        """*(optional)* Split the effect by email type: does the men's or the
        women's email work better?""",
        '''
        print(mkt.groupby("email")[["visit", "conversion", "spend"]].mean().round(4).to_string())
        # <- group by `segment` instead
        ''',
        '''
        print(mkt.groupby("segment")[["visit", "conversion", "spend"]].mean().round(4).to_string())
        ''',
        """The men's email works best: 18.3% visits, 1.25% purchases and $1.42
        average spend, against 15.1%, 0.88% and $1.08 for the women's email and
        10.6%, 0.57% and $0.65 without an email."""),

    md("""
        ## 2. Biology: knockdown cells

        Single K562 leukemia cells from a Perturb-seq screen (Replogle et al., *Cell*
        2022, as packaged by CausalBench, Chevalley et al. 2025). In each cell, one
        gene was silenced with CRISPR interference, or none (control cells). Values
        are log(1 + normalized count). This extract keeps 19 genes in two groups:
        9 cell-cycle genes active in the G2/M phase, and 10 ribosomal-protein genes.
    """),
    code('''
        cells = pd.read_csv("../data/k562_genes.csv")
        genes = [c for c in cells.columns if c != "knockdown"]
        control = cells[cells.knockdown == "none"]
        print(f"{len(control):,} control cells; knockdown cells per gene:")
        print(cells.knockdown.value_counts().drop("none").to_string())
    '''),
    exercise(
        """Does a knockdown work? Compare the expression of TPX2 in
        TPX2-knockdown cells with control cells, as a percentage change of the mean
        normalized count. Then do the same for one more gene.""",
        '''
        def change(gene, knocked_down):
            """% change of `gene`'s mean normalized count when `knocked_down` is silenced."""
            kd = cells[cells.knockdown == knocked_down][gene]
            return 100 * (np.expm1(kd).mean() / np.expm1(control[gene]).mean() - 1)

        print(f"TPX2 in TPX2-knockdown cells: {change('TPX2', 'TPX2'):+.0f}%")
        # <- try another gene, e.g. RPS6
        ''',
        '''
        def change(gene, knocked_down):
            """% change of `gene`'s mean normalized count when `knocked_down` is silenced."""
            kd = cells[cells.knockdown == knocked_down][gene]
            return 100 * (np.expm1(kd).mean() / np.expm1(control[gene]).mean() - 1)

        print(f"TPX2 in TPX2-knockdown cells: {change('TPX2', 'TPX2'):+.0f}%")
        print(f"RPS6 in RPS6-knockdown cells: {change('RPS6', 'RPS6'):+.0f}%")
        own = pd.Series({g: change(g, g) for g in genes})
        print(f"median over all 19 genes: {own.median():+.0f}%")
        ''',
        """Each knockdown silences its target: TPX2 is not detected in any of the 212
        TPX2-knockdown cells (−100%; it is detected in 86% of control cells), and
        RPS6 drops by 95%. The median over the 19 genes is −95%. Partly by
        construction: CausalBench keeps only cells in which the target fell below the
        10th percentile of control cells. The knockdowns are interventions on single
        genes; the other 18 genes show what responds."""),

    md("""
        ## 3. Society: the Adult census extract

        32,561 adults from the 1994 US Current Population Survey (Becker and Kohavi,
        UCI Machine Learning Repository, 1996), loaded through pgmpy. It records
        demographics, education, occupation and whether income exceeded \\$50K.
        Nobody was assigned an education, so there is no experiment to check against.
        The dataset ships with expert knowledge: sex, race and country of birth come
        first in time.
    """),
    code('''
        adult = load_dataset("adult")
        print(adult.data.shape)
        print(adult.expert_knowledge)
    '''),
    md("""
        The later notebooks use a numeric version with the names of the deck's income
        graph. `Education` is the education level `educ-num`, from 1 (preschool) to
        16 (doctorate); 9 = high-school graduate, 13 = bachelor's degree.
        `Occupation` keeps all 15 categories (`*` = not recorded).
    """),
    code('''
        a = adult.data
        income = pd.DataFrame({
            "Age": a["age"],
            "Sex": (a["sex"] == "Female").astype(int),               # 1 = female
            "Race": (a["race"] == "White").astype(int),              # 1 = white
            "Native": (a["nat-count"] == "United-States").astype(int),  # 1 = born in the US
            "Education": a["educ-num"],                              # 1 (preschool) to 16 (doctorate)
            "Married": (a["mar-stat"] == "Married-civ-spouse").astype(int),
            "Occupation": a["occup"].astype(str),
            "Hours": a["hrs-wk"],                                    # hours worked per week
            "Income": (a["Income"] == ">50K").astype(int),           # 1 = income > $50K
        })
        print(income.describe().round(2).T[["mean", "min", "max"]].to_string())
    '''),
    exercise(
        """What share of people earn more than \\$50K at each
        education level? Is the comparison causal?""",
        '''
        share = income.groupby("Sex").Income.mean()  # <- group by "Education"
        print(share.round(3).to_string())
        ''',
        '''
        share = income.groupby("Education").Income.mean()
        print(share.round(3).to_string())
        print(f"high-school graduates (9): {share[9]:.0%}; bachelor (13): {share[13]:.0%}; doctorate (16): {share[16]:.0%}")
        ''',
        """The share rises from 0% (preschool) and 16% for high-school graduates
        (level 9) to 41% with a bachelor's degree (13) and 74% with a doctorate
        (16). It is not a causal effect: people who studied longer differ
        in age, background and ability, and nothing was randomized. Separating the
        effect from these differences is what the rest of the workshop is about."""),

    md("""
        ## Take-home

        | | Marketing | Biology | Society |
        |---|---|---|---|
        | Data | 64,000 customers | 15,204 cells, 19 genes | 32,561 adults |
        | Intervention | email (randomized) | gene knockdown | education (chosen) |
        | Ground truth | the experiment | the knockdowns | none |

        Two datasets contain their own answer key. We use them to check methods that
        we then have to trust on the third. Part 1 builds a causal model for each:
        the graph (notebooks 06 and 07), then its parameters, which make it a
        simulator (notebook 08).
    """),
]
