"""Notebook 05 (section 8, Fitting and Simulating the Model).

About 20 minutes of hands-on (section 4, EM, and the all-knockdowns check of
section 8 are take-home). The last two steps of Part 1: the graph gets its
parameters (pgmpy.parameter_estimator: counting, priors, a regression per node,
EM for a hidden variable), and the fitted model is simulated, with and without
do. Sections follow the frames of sections/8_fitting_and_simulating.tex; numbers
on the section 8 slides come from the outputs of the solutions notebook.
"""
from _cells import code, exercise, md, slide

TITLE = "Fitting and Simulating the Model"
SLIDE_SECTIONS = ["8_"]
ABOUT = """
A causal graph says which tables exist; the data fill them in. We learn the
kidney-stone tables by counting, see why sparse census tables need a prior, fit a
linear Gaussian network to the K562 genes, and let EM learn a hidden cell-cycle
phase. Then we run the fitted models as simulators: to check them against the
data, to simulate an intervention, and to predict knockdowns. About 20 minutes:
the four exercises marked *live* are done in the session; section 4 and the
part marked *take-home* in section 8 are for later.
"""

CELLS = [
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from scipy import stats

        from pgmpy.datasets import load_dataset
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.parameter_estimator import DiscreteBayesianEstimator, DiscreteEM, DiscreteMLE
    '''),

    md("""
        ## 1. Counting recovers the tables

        Notebook 02 typed the kidney-stone tables by hand; here pgmpy learns them
        from the data file. For discrete variables the maximum-likelihood table is
        counting: each entry is the share of rows with that parent combination that
        have that value. The file holds 8 rows of counts (column `n`), so
        `sample_weight` makes each row count `n` times.
    """),
    slide("8_", "Counting Recovers the Tables"),
    md("The success table, $P(\\text{success} \\mid \\text{size}, \\text{treatment})$, and the stone-size table:"),
    code('''
        succ = kidney.get_cpds("success")
        for sz in ["small", "large"]:
            for t in ["A", "B"]:
                print(f"P(success | {sz}, treatment={t}) = {succ.get_value(success=1, size=sz, treatment=t):.3f}")
        print(f"P(size = large) = {kidney.get_cpds('size').get_value(size='large'):.3f}")
    '''),
    exercise(
        """*(live, 3 min)* Fit the same graph again **without** `sample_weight`, as if
        each of the 8 rows were one patient. What does $P(\\text{treatment}=A \\mid \\text{size})$
        become, and why?""",
        '''
        unweighted = DiscreteBayesianNetwork([("size", "treatment"), ("size", "success"),
                                              ("treatment", "success")])
        unweighted.fit(k[["size", "treatment", "success"]], estimator=DiscreteMLE(),
                       sample_weight=k.n)  # <- drop sample_weight
        for sz in ["small", "large"]:
            print(f"P(A | {sz}) = {unweighted.get_cpds('treatment').get_value(treatment='A', size=sz):.3f}")
        ''',
        '''
        unweighted = DiscreteBayesianNetwork([("size", "treatment"), ("size", "success"),
                                              ("treatment", "success")])
        unweighted.fit(k[["size", "treatment", "success"]], estimator=DiscreteMLE())
        for sz in ["small", "large"]:
            print(f"P(A | {sz}) = {unweighted.get_cpds('treatment').get_value(treatment='A', size=sz):.3f}")
        ''',
        """Every stone size has 4 rows, 2 of them treatment A, so both probabilities
        are 0.5. Counting counts rows: when a row stands for many patients, pass its
        count as `sample_weight` (or expand the rows) or the tables describe the file,
        not the patients.""",
    ),

    md("""
        ## 2. Sparse cells need a prior

        The census graph of notebook 03 (age, sex, education, occupation, income,
        with the `Age → Occupation` arrow its tests added) gives Income four
        parents. Age is cut into four groups and the people with an unknown
        occupation are left out. Passing `state_names` fixes every variable's
        states, so a state that a subset of the data happens to miss is still in
        the tables.
    """),
    code('''
        a = load_dataset("adult").data
        a_complete = a.dropna(subset=["occup"])  # drop missing before .astype(str) (pandas 2 & 3 safe)
        census = pd.DataFrame({
            "Age": pd.cut(a_complete["age"], [16, 29, 44, 59, 90],
                          labels=["17-29", "30-44", "45-59", "60-90"]).astype(str),
            "Sex": a_complete["sex"].astype(str),
            "Education": a_complete["educ-num"],
            "Occupation": a_complete["occup"].astype(str),
            "Income": (a_complete["Income"] == ">50K").astype(int)})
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
        print(f"{len(census):,} complete rows; {a['occup'].isna().sum():,} with an unknown occupation")
        print({v: int(mle.get_cardinality(v)) for v in states})
    '''),
    md("How many people sit behind each entry of the Income table?"),
    code('''
        parents = ["Education", "Occupation", "Age", "Sex"]
        combos = pd.MultiIndex.from_product([states[p] for p in parents], names=parents)
        n = census.groupby(parents).size().reindex(combos, fill_value=0)
        print(f"Income parent combinations: {len(n):,}; empty: {(n == 0).sum()}; "
              f"1-3 people: {n.between(1, 3).sum()}")
        empty = tuple(int(x) if isinstance(x, np.integer) else x for x in n[n == 0].index[0])
        print(f"an empty combination {empty}: pgmpy MLE fallback P(Income = 1) = "
              f"{mle.get_cpds('Income').get_value(Income=1, **dict(zip(parents, empty))):.2f}")
    '''),
    md("""
        One cell holds a single woman: education level 1, a clerical job, aged
        30-44, not a high earner. Counting says no such woman ever earns over
        \\$50K (while for empty cells, 0/0 is undefined mathematically and pgmpy
        defaults to a uniform 0.50). A Dirichlet prior adds pseudo-counts to every
        entry: K2 adds 1, BDeu spreads an *equivalent sample size* (here 5) over all
        entries of a table.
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
        16 levels, weighted by how common each level is. (Notebook 02 introduced the
        do-query and notebook 06 estimates this effect properly; here it is just
        one number per fitted model.)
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
        ## 3. Continuous variables: one regression per node

        For continuous variables a linear Gaussian network replaces each table with
        a linear regression on the parents plus Gaussian noise (in pgmpy's printout
        `N(mean; 0.428)`, the second number is the residual **standard deviation**, not
        variance; note that single-cell log-counts are zero-inflated, so Gaussian noise
        is an approximation). The graph is the one PC learned from 3,000 control cells
        in notebook 04; the regressions use all control cells. (`sorted(dag.edges())`
        fixes the edge order across Python hash seeds; if a graph could have isolated
        nodes, call `add_nodes_from(sorted(dag.nodes()))` as well.)
    """),
    slide("8_", "Continuous Variables: One Regression per Node"),
    code('''
        names = list(control.columns)
        print(f"{len(genes.nodes())} genes, {len(genes.edges())} edges, "
              f"fitted on {len(control):,} control cells")
    '''),

    md("""
        ## 4. EM can learn a hidden cause *(take-home)*

        TPX2 and NUF2 share a hidden common cause, the cell-cycle phase. We add it
        to the model as a latent variable with two states and let `DiscreteEM`
        learn its table and its effect on four mitosis genes, each split into high
        and low at its median (for zero-inflated genes like NUF2 and NDC80 whose median
        is 0, `>` splits detected vs. undetected). With only two genes a two-state
        hidden cause is not identifiable (5 parameters, 3 degrees of freedom); three
        genes already give generic identifiability, and four give over-identification
        and sharper separation.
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
        """The same r across all three starts: EM finds the same phase here (in general
        EM only guarantees a local optimum, so checking multiple seeds is good habit).
        Which state is called "high" is arbitrary (the labels can swap), which is why
        we name the state by its effect on TPX2 rather than by its label.""",
    ),
    md("""
        *Missing values.* pgmpy's `DiscreteEM` learns hidden **columns**. Rows with
        a value missing in an observed column, such as the census's unknown
        occupations, are currently dropped rather than filled in, which is why
        section 2 fits on the complete rows.
    """),

    md("""
        ## 5. The learned model is a simulator

        `simulate` runs the tables in causal order, parents first, exactly what the
        hand-written simulator of notebook 02 did, but with learned tables.
    """),
    slide("8_", "The Learned Model Is a Simulator"),
    md("""
        The match with the real success rates (0.78 and 0.83) proves nothing here:
        the kidney-stone graph has every possible arrow, so its fitted tables
        reproduce any data. The check has teeth when the graph leaves arrows out.
    """),

    md("""
        ## 6. Simulated data should look like real data

        The census graph leaves arrows out. Simulate a million people from its
        fitted network (many, so that Monte Carlo noise is tiny) and compare the share
        of high earners by education with the census:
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
        doctorate) the model predicts too few high earners. The graph implies
        `Sex ⟂ Education` (both marginally and given age). Notebook 03's marginal test
        flagged this claim, but because `Education` was numeric it compared only means,
        hiding a stark difference in the upper tail:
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

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 3.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
        ax1.plot(observed.index, observed, "o-", color="#334155", lw=2, label="Census")
        ax1.plot(simulated.index, simulated, "o--", color="#DC2626", lw=1.8, mfc="white", label="Sim (no Sex→Educ)")
        ax1.plot(simulated_fixed.index, simulated_fixed, "^-.", color="#0F766E", lw=1.8, label="Sim (+ Sex→Educ)")
        ax1.set(ylabel="P(Income > 50K)")
        ax1.legend(frameon=False, fontsize=8)
        ax2.axhline(0, color="#334155", ls="--", lw=0.8)
        ax2.vlines(observed.index - 0.12, 0, simulated - observed, color="#DC2626", lw=2)
        ax2.vlines(observed.index + 0.12, 0, simulated_fixed - observed, color="#0F766E", lw=2)
        ax2.set(xlabel="Education level", ylabel="Sim − real", xticks=[1, 4, 9, 13, 16])
        for ax in (ax1, ax2):
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
    '''),
    md("""
        The misfit is gone (the tiny remaining 0.010 gap comes from the unmodeled
        selection dependence between Age and Sex). The effect of education does not
        change: its do-query never uses education's own table, which is the only table
        the arrow changes. The adjustment sets do change: with `Sex → Education`, sex
        is a common cause of education and income, so a valid set must contain it.
        Notebook 06 uses the graph with this arrow.
    """),

    md("""
        ## 7. Simulating an intervention

        `simulate(do=...)` cuts the arrows into the intervened variable and runs the
        rest unchanged:
    """),
    slide("8_", "Simulating an Intervention"),
    exercise(
        """*(live, 3 min)* `simulate(evidence=...)` simulates *given* a value instead of
        *setting* it. Simulate patients given `treatment = "A"` and given
        `treatment = "B"`, and compare with the do-simulation above.""",
        '''
        for t in ["A", "B"]:
            seen = kidney.simulate(100_000, do={"treatment": t}, rng=0,  # <- evidence=
                                   show_progress=False)
            print(f"given treatment = {t}: {(seen.success == 1).mean():.2f}")
        ''',
        '''
        for t in ["A", "B"]:
            seen = kidney.simulate(100_000, evidence={"treatment": t}, rng=0,
                                   show_progress=False)
            print(f"given treatment = {t}: {(seen.success == 1).mean():.2f}")
        ''',
        """Given treatment: 0.78 for A against 0.83 for B, the raw comparison, because
        open surgery got mostly large stones. Setting treatment: 0.83 for A against
        0.78 for B, because `do` cuts the arrow from stone size and keeps the overall
        case mix. Seeing and doing differ by exactly the confounding.""",
    ),

    md("""
        ## 8. A learned model is only as good as its graph

        Notebook 04 used the knockdowns to check which genes respond; fitted, the
        same PC graph also predicts by how much. Set the knocked-down
        gene to its average level in the knockdown cells with
        `simulate(do={gene: level})` and compare each gene's predicted shift with
        what the knockdown cells show (all shifts are in `log(1 + normalized count)`
        units, not percentage points).
    """),
    code('''
        def predicted_shift(model, knockdown):
            level = cells[cells.knockdown == knockdown][knockdown].mean()
            sim = model.simulate(100_000, do={knockdown: level}, rng=0)
            return sim[names].mean() - control.mean()


        def observed_shift(knockdown):
            return cells[cells.knockdown == knockdown][names].mean() - control.mean()


        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for ax, (kd, show) in zip(axes, [("RPS12", ["RPS6", "RPS9", "RPS19", "RPL23", "RPS3", "RPL31"]),
                                         ("TPX2", ["NUF2", "NDC80", "CKAP5", "CENPE"])]):
            pred, obs = predicted_shift(genes, kd)[show], observed_shift(kd)[show]
            print(f"--- {kd} knocked down")
            print(pd.DataFrame({"predicted": pred, "observed": obs}).round(2).T.to_string())
            ys = range(len(show))
            ax.axvline(0, color="#334155", ls="--", lw=0.9)
            ax.hlines(ys, obs, pred, color="#DC2626", lw=2)
            ax.scatter(obs, ys, color="#0F766E", s=42, label="Observed", zorder=3)
            ax.scatter(pred, ys, color="#2563EB", marker="D", s=42, label="Predicted", zorder=4)
            ax.set(yticks=list(ys), yticklabels=show, xlabel="Shift (log expr)", title=f"{kd} knocked down")
            ax.invert_yaxis()
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout()
    '''),
    exercise(
        """*(live, 4 min)* Predict the RPS19 knockdown. The model predicts almost no
        change for any other gene, yet the knockdown cells show every ribosomal gene
        dropping. Why? (Hint: `genes.get_children(...)`.)""",
        '''
        kd = "RPS12"  # <- "RPS19"
        print(pd.DataFrame({"predicted": predicted_shift(genes, kd),
                            "observed": observed_shift(kd)}).round(2).to_string())
        ''',
        '''
        kd = "RPS19"
        print(pd.DataFrame({"predicted": predicted_shift(genes, kd),
                            "observed": observed_shift(kd)}).round(2).to_string())
        print("children of RPS19 in the learned graph:", genes.get_children("RPS19"))
        ''',
        """RPS19 has no children (it is a sink) in the learned DAG, so setting it
        changes nothing downstream. The knockdown cells disagree: every small-subunit
        gene (`RPS3, RPS6, RPS9, RPS12, RPS19`) lowers all nine other ribosomal genes
        (notebook 04 §7). That mutual co-dependence is cyclic, and **every finite DAG
        must have at least one sink**—so no acyclic graph can capture all directions
        at once, just as linear extrapolation overshoots on RPS12. A fitted model
        inherits every assumption and mistake of its graph; good parameters cannot
        repair it.""",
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
        ## Take-home

        * Fitting fills in the tables the graph names: counting for discrete
          variables (with a prior when cells are sparse), a regression per node for
          continuous ones, EM when a cause is hidden.
        * A fitted model is a simulator, and `simulate(do=...)` replaces one table
          while the rest runs unchanged. Simulated data that do not look like the
          real data point to a missing arrow.
        * A fitted model inherits its graph's mistakes: check its predictions
          against interventions where you can. Next, notebook 06 asks when a causal
          effect can be computed from data at all, and how to estimate it.
    """),
]
