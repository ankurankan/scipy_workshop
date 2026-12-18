"""Notebook 05 (section 8, Fitting and Simulating the Model).

The last two steps of Part 1: the graph gets its parameters
(pgmpy.parameter_estimator: counting, priors, a regression per node, EM for a
hidden variable), and the fitted model is simulated, with and without do.
Sections follow the frames of sections/8_fitting_and_simulating.tex; numbers on
the section 8 slides come from the outputs of the notebook.
2026-12-17: paper details, session markers and the take-home removed; plotting code in
plot(...) cells; the notebook ends with a summary.
2026-12-18: the slide "Continuous Variables: One Regression per Node" was cut, so
section 3 carries its code as a plain cell. Sections 5-6 run after section 1 alone
(the live route of the hands-on slide): they use census_net from section 1, and the
education-effect comparison that needs section 2 is an optional cell.
"""
from _cells import code, md, plot, slide, worked

TITLE = "Fitting and Simulating the Model"
SLIDE_SECTIONS = ["8_"]
ABOUT = """
A causal graph says which tables exist; the data fill them in. We learn the
census tables by counting, see why their sparse cells need a prior, fit a
linear Gaussian network to the K562 genes, and let EM learn a hidden cell-cycle
phase. Then we run the fitted models as simulators: to check them against the
data, to simulate an intervention, and to predict knockdowns.
"""

CELLS = [
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from scipy import stats

        from pgmpy.base import DAG
        from pgmpy.datasets import load_dataset
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.parameter_estimator import DiscreteBayesianEstimator, DiscreteEM, DiscreteMLE
    '''),

    md("""
        ## 1. Counting recovers the tables

        Notebook 03 drew the income graph by hand, and its tests added the arrow
        `Age → Occupation`. Here pgmpy learns the graph's tables from the census: the
        30,718 people with a recorded occupation, age cut into four groups. For
        discrete variables the maximum-likelihood table is counting: each entry is
        the share of rows with that parent combination that have that value. The
        graph of notebook 03:
    """),
    code('''
        income_graph = DAG([("Age", "Education"), ("Age", "Income"),
                            ("Sex", "Occupation"), ("Sex", "Income"),
                            ("Education", "Occupation"), ("Education", "Income"),
                            ("Occupation", "Income")])
    '''),
    slide("8_", "Counting Recovers the Tables"),
    md("The education table, $P(\\text{Education} \\mid \\text{Age})$, for three levels:"),
    code('''
        edu = census_net.get_cpds("Education")
        ages = ["17-29", "30-44", "45-59", "60-90"]
        print(pd.DataFrame({ag: [edu.get_value(Education=e, Age=ag) for e in (9, 13, 16)] for ag in ages},
                           index=["high school (9)", "bachelor's (13)", "doctorate (16)"]).round(3).to_string())
    '''),
    worked(
        """Count the entry of the slide by hand with pandas: among
        the people aged 30-44, what share has education level 13?""",
        '''
        mid = census[census.Age == "30-44"]
        print(f"{len(mid):,} people aged 30-44; education 13: {(mid.Education == 13).sum():,}, "
              f"share {(mid.Education == 13).mean():.3f}")
        ''',
        """2,359 of 12,198: 0.193, the table entry. Maximum likelihood for a discrete
        table is counting. When each row stands for many people (a table of counts),
        pass the counts as `sample_weight`, or the tables describe the file, not
        the people.""",
    ),

    md("""
        ## 2. Sparse cells need a prior

        The census graph of section 1 gives Income four parents. Passing
        `state_names` fixes every variable's states, so a state that a subset of
        the data happens to miss is still in the tables.
    """),
    code('''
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
        unknown = load_dataset("adult").data["occup"].isna().sum()
        print(f"{len(census):,} complete rows; {unknown:,} with an unknown occupation")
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
        \\$50K. (In an empty cell counting gives 0/0, and pgmpy falls back to a
        uniform 0.50.) A Dirichlet prior adds pseudo-counts to every entry: K2 adds
        1, BDeu spreads an *equivalent sample size* (here 5) over all entries of a
        table.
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
    worked(
        """Make the BDeu prior stronger: an equivalent sample size of
        500, then 5,000. What happens to the single-person cell and to the effect?""",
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
        a linear regression on the parents plus Gaussian noise. In pgmpy's printout
        `N(mean; 0.428)`, the second number is the residual **standard deviation**,
        not the variance. (Many cells have zero counts, so Gaussian noise is only an
        approximation.) The graph is the one PC learned from 3,000 control cells in
        notebook 04; the regressions use all control cells. (`sorted(dag.edges())`
        keeps the edge order the same from run to run: PC returns the edges in a
        different order in each Python session, and `simulate` draws in node order.)

        In this graph NUF2's parents are CDK1 and TPX2. PC oriented TPX2 → NUF2 from
        the independences (the edge is directed in its PDAG too), yet silencing TPX2
        left NUF2 without a detectable change (notebook 04, sections 0 and 6). The
        regression describes the unperturbed cells; section 8 tests whether the
        arrows are causal.
    """),
    code('''
        from pgmpy.causal_discovery import PC
        from pgmpy.models import LinearGaussianBayesianNetwork
        from pgmpy.parameter_estimator import LinearGaussianMLE

        cells = pd.read_csv("../data/k562_genes.csv")
        control = cells[cells.knockdown == "none"].drop(columns="knockdown")
        pc = PC(ci_test="pearsonr", significance_level=0.001, max_cond_vars=3,
                return_type="dag", show_progress=False)
        dag = pc.fit(control.sample(3000, random_state=0)).causal_graph_
        genes = LinearGaussianBayesianNetwork(sorted(dag.edges()))
        genes.fit(control, estimator=LinearGaussianMLE())
        print(genes.get_cpds("NUF2"))
    '''),
    code('''
        names = list(control.columns)
        print(f"{len(genes.nodes())} genes, {len(genes.edges())} edges, "
              f"fitted on {len(control):,} control cells")
    '''),

    md("""
        ## 4. EM can learn a hidden cause

        TPX2 and NUF2 most likely share a hidden common cause, the cell-cycle phase.
        We add a latent variable with two states and let `DiscreteEM` learn its
        table and its effect on four mitosis genes, each split into high and low at
        its median (for NUF2 and NDC80 the median is 0, so the split is detected vs.
        undetected). With only two genes, a two-state hidden cause could not be
        identified. EM learns *a* two-state factor that explains how the four genes
        vary together; calling it the cell-cycle phase is an interpretation, which
        the next cells check against genes EM never saw.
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
        If the latent factor tracks the cell cycle, cells it calls *high* should
        score higher on them.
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
    worked(
        """EM starts from random tables. Refit with `rng=1` and `rng=2`: is the
        learned phase the same?""",
        '''
        for seed in [1, 2]:
            m = fit_phase(rng=seed)
            t = m.get_cpds("TPX2")
            h = max(t.state_names["phase"], key=lambda s: t.get_value(TPX2=1, phase=s))
            post = p_high(m, h)
            print(f"rng {seed}: r = {np.corrcoef(post, score)[0, 1]:.2f}, largest change in "
                  f"P(high | cell) from rng 0: {(post - posterior).abs().max():.3f}")
        ''',
        """All three starts give every cell the same posterior (largest change
        0.000), so EM reached the same solution from each; in general EM only
        guarantees a local optimum, so try several starts. A stable fit is not a
        proof of meaning: the latent factor is associated with the five held-out
        G2/M markers (0.73 vs. 0.49, r = 0.49), which supports reading it as the
        cell-cycle phase without proving it. Which state is called "high" is
        arbitrary (the labels can swap), which is why we name the state by its
        effect on TPX2 rather than by its label.""",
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
        High-school graduates match (0.163); bachelor's graduates are off by 0.017.
        The census graph leaves arrows out, so a match is not guaranteed, and a
        mismatch is a clue. (The kidney-stone graph of notebook 02 had every possible
        arrow: its fitted tables reproduce any data.)
    """),

    md("""
        ## 6. Simulated data should look like real data

        Now all 16 levels. Simulate a million people from the fitted network (many, so that Monte Carlo noise is tiny) and compare the share
        of high earners by education with the census:
    """),
    code('''
        observed = census.groupby("Education").Income.mean()


        def simulated_rates(model):
            sim = model.simulate(1_000_000, rng=0, show_progress=False)
            return sim.groupby("Education").Income.apply(lambda s: (s == 1).mean())


        simulated = simulated_rates(census_net)  # the network of section 1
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
        fixed = DiscreteBayesianNetwork([*census_net.edges(), ("Sex", "Education")])
        fixed.fit(census)  # maximum likelihood, as in section 1
        simulated_fixed = simulated_rates(fixed)
        gap_fixed = (simulated_fixed - observed).abs()
        print(simulated_fixed.round(3).to_frame("simulated").T.to_string())
        print(f"with Sex -> Education: largest gap {gap_fixed.max():.3f} (level {gap_fixed.idxmax()})")
    '''),
    plot('''
        # Plot: share of high earners by education, census vs. the two simulations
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
        The misfit is gone. The largest remaining gap, 0.010 at level 14, is small;
        one candidate source is the dependence between age and sex that the graph
        leaves out (notebook 03). With `Sex → Education`, sex is a common cause of
        education and income, so a valid adjustment set must contain it. Notebook 06
        uses the graph with this arrow.

        *Optional, needs section 2:* does the new arrow change the effect of
        education (the weighted slope of section 2)?
    """),
    code('''
        if "education_effect" in globals():  # defined in section 2
            print(f"effect of education: {education_effect(mle):.3f} without the arrow, "
                  f"{education_effect(fixed):.3f} with it")
        else:
            print("Run section 2 first: it defines mle and education_effect().")
    '''),
    md("""
        The effect does not change: the do-query never uses education's own table,
        which is the only table the arrow changes.
    """),

    md("""
        ## 7. Simulating an intervention

        `simulate(do=...)` cuts the arrows into the intervened variable and runs the
        rest unchanged. This section uses `census_net`, the network of the slides
        (without `Sex → Education`); the discussion below says what the arrow changes.
    """),
    code('''
        for e in [9, 13]:
            sim = census_net.simulate(1_000_000, do={"Education": e}, rng=0,
                                      show_progress=False)
            print(f"do(Education = {e}): {(sim.Income == 1).mean():.3f}")
    '''),
    worked(
        """`simulate(evidence=...)` simulates *given* a value instead of
        *setting* it. Simulate people given `Education = 9` and given
        `Education = 13`, and compare with the do-simulation above.""",
        '''
        for e in [9, 13]:
            seen = census_net.simulate(200_000, evidence={"Education": e}, rng=0,
                                       show_progress=False)
            print(f"given Education = {e}: {(seen.Income == 1).mean():.3f}")
        ''',
        """Given education, 0.163 and 0.404: the people with each level, with
        the ages they happen to have. Setting it, 0.160 and 0.394: `do` cuts the
        arrow from age into education and keeps everyone's age. Seeing and doing
        differ by the back door through age, which is weak here. With the arrow
        `Sex → Education` (`fixed`, section 6), `do` gives the same numbers, since
        the intervention replaces education's table either way; conditioning still
        runs through that table, so the given-education shares move to 0.159 and
        0.417, closer to the census's 0.163 and 0.420. Notebook 06 asks when such a
        difference can be trusted, and computes it exactly.""",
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


        shown = {"RPS12": ["RPS6", "RPS9", "RPS19", "RPL23", "RPS3", "RPL31"],
                 "TPX2": ["NUF2", "NDC80", "CKAP5", "CENPE"]}
        shifts = {}
        for kd, show in shown.items():
            shifts[kd] = pd.DataFrame({"predicted": predicted_shift(genes, kd)[show],
                                       "observed": observed_shift(kd)[show]})
            print(f"--- {kd} knocked down")
            print(shifts[kd].round(2).T.to_string())
    '''),
    plot('''
        # Plot: predicted and observed shifts of the genes shown, for the two knockdowns
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for ax, (kd, shift) in zip(axes, shifts.items()):
            ys = range(len(shift))
            ax.axvline(0, color="#334155", ls="--", lw=0.9)
            ax.hlines(ys, shift.observed, shift.predicted, color="#DC2626", lw=2)
            ax.scatter(shift.observed, ys, color="#0F766E", s=42, label="Observed", zorder=3)
            ax.scatter(shift.predicted, ys, color="#2563EB", marker="D", s=42, label="Predicted", zorder=4)
            ax.set(yticks=list(ys), yticklabels=shift.index, xlabel="Shift (log expr)", title=f"{kd} knocked down")
            ax.invert_yaxis()
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout()
    '''),
    worked(
        """Predict the RPS19 knockdown. The model predicts almost no
        change for any other gene, yet the knockdown cells show every ribosomal gene
        dropping. Why?""",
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
        All knockdowns at once: for each ribosomal knockdown, the predicted and
        observed shifts of the other ribosomal genes. Where the knockdown clearly
        moves a gene ($|t| > 5$), does the model predict a shift at all, and in the
        right direction? (A predicted shift of at most 0.01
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
        ## Summary

        Fitting fills in the tables the graph names; the fitted model is a simulator:

        1. **Counting:** each table entry is a share of rows; 2,359 of the 12,198
           people aged 30-44 have education level 13, so the entry is 0.193.
        2. **Priors:** 674 of the 1,792 Income cells are empty, and counting gives a
           one-person cell 0. BDeu(5) leaves the effect of education at 0.048; a
           strong prior flattens it (0.035 at 5,000).
        3. **Regressions and EM:** a linear Gaussian network fits one regression per
           gene (19 genes, 59 edges); EM learns a two-state latent factor that
           separates five genes it never saw (0.73 vs. 0.49), consistent with the
           cell-cycle phase.
        4. **Checking by simulation:** the hand-drawn graph misses the high earners at
           level 15 by 0.067; adding `Sex → Education` cuts the largest gap to 0.010.
        5. **Simulating an intervention:** `do(Education = 13)` gives 0.394 high
           earners, against 0.404 given `Education = 13`.
        6. **Knockdowns:** of 65 clear ribosomal responses, the model predicts 30
           (all in the right direction) and misses 35. A fitted model inherits its
           graph's mistakes.

        Notebook 06 asks when a causal effect can be computed from data at all, and
        how to estimate it.
    """),
]
