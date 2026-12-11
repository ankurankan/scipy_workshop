"""Notebook 08 (section 8, Fitting and Simulating the Model).

About 20 minutes of hands-on (sections 4 and 6 are take-home). The last two
steps of Part 1: the graph gets its parameters (pgmpy.parameter_estimator:
counting, priors, a regression per node, EM for a hidden variable), and the
fitted model is simulated, with and without do. Numbers on the section 8 slides
come from the outputs of the solutions notebook.
"""
from _cells import code, exercise, md, slide

TITLE = "Fitting and Simulating the Model"
SLIDE_SECTIONS = ["8_"]
ABOUT = """
A causal graph says which tables exist; the data fill them in. We learn the
Whickham tables by counting, see why sparse tables need a prior, fit a linear
Gaussian network to the K562 genes, let EM learn a hidden cell-cycle phase, and
then run the fitted models as simulators, with and without interventions. About
20 minutes: exercises marked *live* are done in the session, *take-home* ones
(including sections 4 and 6) later.
"""

CELLS = [
    code('''
        import numpy as np
        import pandas as pd
        from scipy import stats

        from pgmpy.datasets import load_dataset
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.parameter_estimator import DiscreteBayesianEstimator, DiscreteEM, DiscreteMLE
    '''),

    md("""
        ## 1. Counting: the Whickham tables

        In notebook 03 we wrote the Whickham tables down by hand. Here pgmpy learns
        them. For discrete variables the maximum-likelihood estimate of a table is
        counting: each entry is the share of rows with that parent combination
        that have that value. The data file holds 8 rows of counts (column `n`),
        so `sample_weight` makes each row count `n` times.
    """),
    slide("8_", "Counting Recovers the Tables"),
    md("The death table, $P(\\text{died} \\mid \\text{age}, \\text{smoker})$, and the age table:"),
    code('''
        died = whickham.get_cpds("died")
        for age in ["18-64", "65+"]:
            for s in [1, 0]:
                print(f"P(died | {age}, smoker={s}) = {died.get_value(died=1, age=age, smoker=s):.3f}")
        print(f"P(age = 65+) = {whickham.get_cpds('age').get_value(age='65+'):.3f}")
    '''),
    exercise(
        """*(live, 3 min)* Fit the same graph again **without** `sample_weight`, as if
        each of the 8 rows were one woman. What does $P(\\text{smoker} \\mid \\text{age})$
        become, and why?""",
        '''
        unweighted = DiscreteBayesianNetwork([("age", "smoker"), ("age", "died"),
                                              ("smoker", "died")])
        unweighted.fit(w[["age", "smoker", "died"]], estimator=DiscreteMLE(),
                       sample_weight=w.n)  # <- drop sample_weight
        for age in ["18-64", "65+"]:
            print(f"P(smoker | {age}) = {unweighted.get_cpds('smoker').get_value(smoker=1, age=age):.3f}")
        ''',
        '''
        unweighted = DiscreteBayesianNetwork([("age", "smoker"), ("age", "died"),
                                              ("smoker", "died")])
        unweighted.fit(w[["age", "smoker", "died"]], estimator=DiscreteMLE())
        for age in ["18-64", "65+"]:
            print(f"P(smoker | {age}) = {unweighted.get_cpds('smoker').get_value(smoker=1, age=age):.3f}")
        ''',
        """Every age group has 4 rows, 2 of them smokers, so both probabilities are
        0.5. Counting counts rows: when a row stands for many people, pass its count
        as `sample_weight` (or expand the rows) or the tables describe the file, not
        the people.""",
    ),

    md("""
        ## 2. Sparse tables need a prior

        The census graph of Part 1 (age, sex, education, occupation, income) gives
        Income four parents. Age is cut into four groups and the 1,843 people with
        an unknown occupation are left out. Passing `state_names` fixes every
        variable's states, so a state that a subset of the data happens to miss is
        still in the tables.
    """),
    code('''
        a = load_dataset("adult").data
        occupation = a["occup"].astype(str)
        census = pd.DataFrame({
            "Age": pd.cut(a["age"], [16, 29, 44, 59, 90],
                          labels=["17-29", "30-44", "45-59", "60-90"]).astype(str),
            "Sex": a["sex"].astype(str),
            "Education": a["educ-num"],
            "Occupation": occupation.where(occupation != "*"),
            "Income": (a["Income"] == ">50K").astype(int)}).dropna()
        states = {"Age": ["17-29", "30-44", "45-59", "60-90"], "Sex": ["Female", "Male"],
                  "Education": list(range(1, 17)),
                  "Occupation": sorted(census.Occupation.unique()), "Income": [0, 1]}
        census_edges = [("Age", "Education"), ("Education", "Occupation"), ("Sex", "Occupation"),
                        ("Age", "Occupation"), ("Education", "Income"), ("Occupation", "Income"),
                        ("Age", "Income"), ("Sex", "Income")]


        def fit_census(estimator):
            model = DiscreteBayesianNetwork(census_edges)
            model.fit(census, estimator=estimator)
            return model


        mle = fit_census(DiscreteMLE(state_names=states))
        print(f"{len(census):,} complete rows; {(occupation == '*').sum():,} with an unknown occupation")
        print({v: mle.get_cardinality(v) for v in states})
    '''),
    md("How many people sit behind each entry of the Income table?"),
    code('''
        parents = ["Education", "Occupation", "Age", "Sex"]
        combos = pd.MultiIndex.from_product([states[p] for p in parents], names=parents)
        n = census.groupby(parents).size().reindex(combos, fill_value=0)
        print(f"Income parent combinations: {len(n):,}; empty: {(n == 0).sum()}; "
              f"1-3 people: {n.between(1, 3).sum()}")
        empty = n[n == 0].index[0]
        print(f"an empty combination {empty}: MLE P(Income = 1) = "
              f"{mle.get_cpds('Income').get_value(Income=1, **dict(zip(parents, empty))):.2f}")
    '''),
    md("""
        One cell holds a single woman: education level 1, a clerical job, aged
        30-44, not a high earner. Counting says no such woman ever earns over
        \\$50K. A Dirichlet prior adds pseudo-counts to every entry: K2 adds 1, BDeu
        spreads an *equivalent sample size* (here 5) over all entries of a table.
    """),
    code('''
        one = {"Education": 1, "Occupation": "Adm-clerical", "Age": "30-44", "Sex": "Female"}
        print(f"people in the cell: {n[tuple(one.values())]}")
        bdeu = fit_census(DiscreteBayesianEstimator(state_names=states, prior_type="BDeu",
                                                    equivalent_sample_size=5))
        k2 = fit_census(DiscreteBayesianEstimator(state_names=states, prior_type="K2"))
        for name, model in [("MLE", mle), ("BDeu(5)", bdeu), ("K2", k2)]:
            print(f"{name:8s} P(Income = 1 | cell) = {model.get_cpds('Income').get_value(Income=1, **one):.4f}")
    '''),
    md("""
        A prior has a cost too. We summarise the effect of education on income by
        the slope of $P(\\text{Income} = 1 \\mid do(\\text{Education} = e))$ over the
        16 levels, weighted by how common each level is. (Part 2 explains the
        do-query; here it is just one number per fitted model.)
    """),
    code('''
        p_education = census.Education.value_counts(normalize=True).sort_index()


        def education_effect(model):
            """Weighted least-squares slope of P(Income=1 | do(Education=e)) on e."""
            ci = CausalInference(model)
            curve = pd.Series({e: ci.query(["Income"], do={"Education": e}, show_progress=False)
                               .get_value(Income=1) for e in states["Education"]})
            e, y, wt = curve.index.to_numpy(float), curve.to_numpy(), p_education.to_numpy()
            e_bar, y_bar = np.average(e, weights=wt), np.average(y, weights=wt)
            return np.sum(wt * (e - e_bar) * (y - y_bar)) / np.sum(wt * (e - e_bar) ** 2)


        for name, model in [("MLE", mle), ("BDeu(5)", bdeu), ("K2", k2)]:
            print(f"{name:8s} effect of one education level: {education_effect(model):.3f}")
    '''),
    exercise(
        """*(live, 4 min)* Make the BDeu prior stronger: an equivalent sample size of
        500, then 5,000. What happens to the single-person cell and to the effect?""",
        '''
        ess = 5  # <- 500, then 5000
        model = fit_census(DiscreteBayesianEstimator(state_names=states, prior_type="BDeu",
                                                     equivalent_sample_size=ess))
        print(f"BDeu({ess}): cell {model.get_cpds('Income').get_value(Income=1, **one):.3f}, "
              f"effect {education_effect(model):.3f}")
        ''',
        '''
        for ess in [500, 5000]:
            model = fit_census(DiscreteBayesianEstimator(state_names=states, prior_type="BDeu",
                                                         equivalent_sample_size=ess))
            print(f"BDeu({ess}): cell {model.get_cpds('Income').get_value(Income=1, **one):.3f}, "
                  f"effect {education_effect(model):.3f}")
        ''',
        """The pseudo-counts per entry grow with the equivalent sample size, so sparse
        cells move toward 1/2 and the curve flattens. A prior is a choice: strong
        enough to keep empty and tiny cells sensible, weak enough that the data
        still speak where there are many people.""",
    ),
    md("""
        *Missing values.* pgmpy's `DiscreteEM` learns hidden **columns** (section 4
        below).
        Rows with a value missing in an observed column, such as the unknown
        occupations, are currently dropped rather than filled in, so we fit on the
        complete rows.
    """),

    md("""
        ## 3. Continuous variables: one regression per node

        For continuous variables a linear Gaussian network replaces each table with
        a linear regression on the parents plus Gaussian noise. The graph is the
        one PC learned from 3,000 control cells in notebook 07; the regressions use
        all 10,691 control cells.
    """),
    slide("8_", "Continuous Variables: One Regression per Node"),
    md("""
        A fitted network predicts interventions. `simulate` draws cells from the
        network, parents first; `simulate(do={gene: level})` sets the gene to that
        level in every simulated cell, cutting the arrows into it, and runs the rest
        unchanged (section 5 shows both on the Whickham network). Set the
        knocked-down gene to its average level in the knockdown cells and compare
        each gene's shift with what the knockdown cells show.
    """),
    code('''
        names = list(control.columns)
        print(f"{len(genes.nodes())} genes, {len(genes.edges())} edges")


        def predicted_shift(model, knockdown):
            level = cells[cells.knockdown == knockdown][knockdown].mean()
            sim = model.simulate(100_000, do={knockdown: level}, rng=0)
            return sim[names].mean() - control.mean()


        def observed_shift(knockdown):
            return cells[cells.knockdown == knockdown][names].mean() - control.mean()


        for kd, show in [("RPS12", ["RPS6", "RPS9", "RPS19", "RPL23", "RPS3", "RPL31"]),
                         ("TPX2", ["NUF2", "NDC80", "CKAP5", "CENPE"])]:
            print(f"--- {kd} knocked down")
            print(pd.DataFrame({"predicted": predicted_shift(genes, kd)[show],
                                "observed": observed_shift(kd)[show]}).round(2).T.to_string())
    '''),
    exercise(
        """*(live, 4 min)* Predict the RPS19 knockdown. The model predicts almost no
        change, yet the knockdown cells show every ribosomal gene dropping. Why?
        (Hint: `genes.get_children(...)`.)""",
        '''
        kd = "RPS12"  # <- "RPS19"
        print(pd.DataFrame({"predicted": predicted_shift(genes, kd),
                            "observed": observed_shift(kd)}).round(2).T.to_string())
        ''',
        '''
        kd = "RPS19"
        print(pd.DataFrame({"predicted": predicted_shift(genes, kd),
                            "observed": observed_shift(kd)}).round(2).T.to_string())
        print("children of RPS19 in the learned graph:", genes.get_children("RPS19"))
        ''',
        """RPS19 has no children in the learned graph, so setting it changes nothing
        downstream. The knockdown cells disagree: RPS19 matters to the other
        ribosomal genes, and PC oriented its edges the wrong way. A fitted model
        inherits every mistake of its graph; good parameters cannot repair it.""",
    ),
    md("""
        *(take-home)* All knockdowns at once: for each ribosomal knockdown, the
        predicted and observed shifts of the other ribosomal genes. Where the
        knockdown clearly moves a gene ($|t| > 5$), does the model predict a shift
        at all, and in the right direction? (A predicted shift of at most 0.01
        counts as none: with 100,000 simulated cells the Monte Carlo error is about
        0.002.)
    """),
    code('''
        ribosome = names[9:]
        rows = []
        for kd in ribosome:
            kcells = cells[cells.knockdown == kd][names]
            t = pd.Series(stats.ttest_ind(kcells, control, equal_var=False).statistic, index=names)
            pred, obs = predicted_shift(genes, kd), observed_shift(kd)
            rows += [{"kd": kd, "gene": g, "pred": pred[g], "obs": obs[g], "t": t[g]}
                     for g in ribosome if g != kd]
        pairs = pd.DataFrame(rows)
        clear = pairs[pairs.t.abs() > 5]
        predicted = clear[clear.pred.abs() > 0.01]
        print(f"mean shift: predicted {pairs.pred.mean():.2f}, observed {pairs.obs.mean():.2f}")
        print(f"clear responses: {len(clear)}; predicted: {len(predicted)} "
              f"({(np.sign(predicted.pred) == np.sign(predicted.obs)).sum()} in the right direction); "
              f"predicted as no change: {len(clear) - len(predicted)}")
    '''),

    md("""
        ## 4. EM learns a hidden cause *(take-home)*

        TPX2 and NUF2 share a hidden common cause, the cell-cycle phase. We add it
        to the model as a latent variable with two states and let `DiscreteEM`
        learn its table and its effect on four mitosis genes, each split into high
        and low at its median. (With only two genes a two-state hidden cause is not
        identifiable: 5 parameters, 3 degrees of freedom.)
    """),
    code('''
        indicators = ["TPX2", "NUF2", "CDK1", "NDC80"]
        held_out = ["SMC4", "TTK", "RANGAP1", "CKAP5", "CENPE"]
        ctrl = control.reset_index(drop=True)
        high_low = pd.DataFrame({g: (ctrl[g] > ctrl[g].median()).astype(int) for g in indicators})


        def fit_phase(rng):
            model = DiscreteBayesianNetwork([("phase", g) for g in indicators], latents={"phase"})
            model.fit(high_low, estimator=DiscreteEM(latent_card={"phase": 2}, max_iter=500,
                                                     rng=rng, show_progress=False))
            return model


        phase_model = fit_phase(rng=0)
        tpx2 = phase_model.get_cpds("TPX2")
        high = max(tpx2.state_names["phase"], key=lambda s: tpx2.get_value(TPX2=1, phase=s))
        low = [s for s in tpx2.state_names["phase"] if s != high][0]
        print(f"P(phase = high) = {phase_model.get_cpds('phase').get_value(phase=high):.2f}")
        for g in indicators:
            cpd = phase_model.get_cpds(g)
            print(f"P({g} high | phase): high {cpd.get_value(**{g: 1, 'phase': high}):.2f}, "
                  f"low {cpd.get_value(**{g: 1, 'phase': low}):.2f}")
    '''),
    md("""
        The check uses genes EM never saw: the average of five other G2/M markers.
        If the learned phase is real, cells it calls *high* should score higher.
    """),
    code('''
        def p_high(model, high):
            ve = VariableElimination(model)
            post = {r: ve.query(["phase"], evidence=dict(zip(indicators, r)), show_progress=False)
                    .get_value(phase=high) for r in high_low.drop_duplicates().itertuples(index=False)}
            return pd.Series([post[r] for r in high_low.itertuples(index=False)])


        posterior = p_high(phase_model, high)
        called_high = posterior > 0.5
        score = ctrl[held_out].mean(axis=1)
        print(f"cells called high: {called_high.mean():.2f}")
        print(f"held-out score: high {score[called_high].mean():.2f}, low {score[~called_high].mean():.2f}")
        print(f"r(P(high), held-out score) = {np.corrcoef(posterior, score)[0, 1]:.2f}")
    '''),
    exercise(
        """*(take-home)* EM starts from random tables. Refit with `rng=1` and `rng=2`:
        is the learned phase the same?""",
        '''
        seed = 0  # <- 1, then 2
        m = fit_phase(rng=seed)
        t = m.get_cpds("TPX2")
        h = max(t.state_names["phase"], key=lambda s: t.get_value(TPX2=1, phase=s))
        print(f"rng {seed}: r = {np.corrcoef(p_high(m, h), score)[0, 1]:.2f}")
        ''',
        '''
        for seed in [1, 2]:
            m = fit_phase(rng=seed)
            t = m.get_cpds("TPX2")
            h = max(t.state_names["phase"], key=lambda s: t.get_value(TPX2=1, phase=s))
            print(f"rng {seed}: r = {np.corrcoef(p_high(m, h), score)[0, 1]:.2f}")
        ''',
        """The same r for every start: EM finds the same phase. Which state is called
        "high" is arbitrary (the labels can swap), which is why we name the state by
        its effect on TPX2 rather than by its label.""",
    ),

    md("""
        ## 5. The fitted model is a simulator

        `simulate` runs the tables in causal order, parents first, exactly what the
        hand-written simulator of notebook 03 did, but with learned tables.
    """),
    slide("8_", "The Learned Model Is a Simulator"),
    md("""
        Simulation is also a check of the fitted model. Simulate a million people
        from the census network (many, so that chance plays no part) and compare
        the share of high earners by education with the census:
    """),
    code('''
        observed = census.groupby("Education").Income.mean()


        def simulated_rates(model):
            sim = model.simulate(1_000_000, rng=0, show_progress=False)
            return sim.groupby("Education").Income.apply(lambda s: (s == 1).mean())


        simulated = simulated_rates(mle)
        gap = (simulated - observed).abs()
        print(pd.DataFrame({"observed": observed, "simulated": simulated}).round(3).T.to_string())
        print(f"hand-drawn graph: largest gap {gap.max():.3f} (level {gap.idxmax()})")
    '''),
    md("""
        Up to level 14 the curves agree; at levels 15 and 16 (professional school,
        doctorate) the model predicts too few high earners. The graph says that
        sex does not affect education given age. The data disagree, in a way the
        averages hide:
    """),
    code('''
        women = census.groupby("Education").Sex.apply(lambda s: (s == "Female").mean())
        print(f"share of women: overall {(census.Sex == 'Female').mean():.2f}, "
              f"by level {women.min():.2f} to {women.max():.2f}, level 15 {women[15]:.2f}")
        print("mean education:", census.groupby("Sex").Education.mean().round(1).to_dict())
    '''),
    md("Add the arrow and simulate again:"),
    code('''
        fixed = DiscreteBayesianNetwork(census_edges + [("Sex", "Education")])
        fixed.fit(census, estimator=DiscreteMLE(state_names=states))
        simulated_fixed = simulated_rates(fixed)
        gap_fixed = (simulated_fixed - observed).abs()
        print(simulated_fixed.round(3).to_frame("simulated").T.to_string())
        print(f"with Sex -> Education: largest gap {gap_fixed.max():.3f} (level {gap_fixed.idxmax()})")
        print(f"effect of education: {education_effect(mle):.3f} without the arrow, "
              f"{education_effect(fixed):.3f} with it")
    '''),
    md("""
        The misfit is gone. The effect of education does not change: its do-query
        never uses education's own table, which is the only table the arrow
        changes. The adjustment sets do change: with `Sex → Education`, sex is a
        common cause of education and income, so a valid set must contain it.
        Notebooks 09 and 10 use the graph with this arrow.
    """),
    md("`simulate(do=...)` cuts the arrows into the intervened variable and runs the rest unchanged:"),
    slide("8_", "Simulating an Intervention"),
    exercise(
        """*(live, 3 min)* `simulate(evidence=...)` simulates *given* a value instead of
        *setting* it. Simulate women given `smoker = 1` and given `smoker = 0`, and
        compare with the do-simulation above.""",
        '''
        for s in [1, 0]:
            seen = whickham.simulate(100_000, do={"smoker": s}, rng=0,  # <- evidence=
                                     show_progress=False)
            print(f"given smoker = {s}: {(seen.died == 1).mean():.2f}")
        ''',
        '''
        for s in [1, 0]:
            seen = whickham.simulate(100_000, evidence={"smoker": s}, rng=0,
                                     show_progress=False)
            print(f"given smoker = {s}: {(seen.died == 1).mean():.2f}")
        ''',
        """Given smoking: 0.24 against 0.31, the raw comparison, because smokers are
        younger. Setting smoking: 0.31 against 0.26, because `do` cuts the arrow from
        age and every simulated woman keeps her age distribution. Seeing and doing
        differ by exactly the confounding.""",
    ),

    md("""
        ## 6. Updating with new data *(take-home)*

        `fit_update` adds a new batch of rows to a fitted model, using the current
        tables (times `n_prev_samples`) as the prior. Fit on half of the census,
        then update with the other half, and compare with fitting on all rows at
        once: for Sex (no parents) and for one Income cell (250 people in the
        first half).
    """),
    code('''
        first = census.sample(frac=0.5, random_state=0)
        second = census.drop(first.index)
        half = DiscreteBayesianNetwork(census_edges)
        half.fit(first, estimator=DiscreteMLE(state_names=states))
        cell = {"Education": 13, "Occupation": "Exec-managerial", "Age": "30-44", "Sex": "Male"}


        def show(label, m):
            print(f"{label:12s} P(Male) {m.get_cpds('Sex').get_value(Sex='Male'):.4f}   "
                  f"P(Income = 1 | cell) {m.get_cpds('Income').get_value(Income=1, **cell):.3f}")


        show("first half", half)
        half.fit_update(second, n_prev_samples=len(first))
        show("updated", half)
        show("all at once", mle)
    '''),
    md("""
        For Sex the update is exact. For the Income cell it barely moves: pgmpy
        currently gives *every* parent combination the weight of all
        `n_prev_samples` earlier rows (15,359 here, not the cell's 250), so the
        old table dominates. Until that changes, refit on all rows when the
        numbers matter.
    """),
]
