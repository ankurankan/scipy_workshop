"""Notebook 10 (section 10, Estimation and Sensitivity).

About 15 minutes. Several estimators with the same adjustment set on the
targeted-campaign subsample, checked against the experiment; the effect of
education on income; and a sensitivity analysis (Cinelli and Hazlett 2020) for
both, including a test on a confounder we hide on purpose.
"""
from _cells import code, exercise, md

TITLE = "Estimation and Sensitivity"
ABOUT = """
Step 3 of the workflow: estimate the effect, then ask how strong a hidden common
cause would need to be to change the conclusion. The targeted email campaign
from notebook 09 has a known answer (the experiment); education and income do
not. About 15 minutes: exercises marked *live* are done in the session,
*take-home* ones later.
"""

CELLS = [
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import LogisticRegression

        from pgmpy.base import DAG
        from pgmpy.datasets import load_dataset
        from pgmpy.inference import CausalInference
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.parameter_estimator import DiscreteMLE
        from pgmpy.prediction import DoubleMLRegressor, NaiveAdjustmentRegressor

        COLOURS = {"naive": "#C82828", "adjusted": "#234BC8", "ML": "#823CAA", "truth": "#148C3C"}
    '''),
    md("""
        The targeted campaign of notebook 09: a subsample of the experiment in which
        emailed customers are mostly the best customers (same function, same seed).
        The experiment on all 64,000 customers gives the true effect and its 95%
        confidence interval.
    """),
    code('''
        mkt = pd.read_csv("../data/hillstrom.csv")
        mkt["email"] = (mkt.segment != "No E-Mail").astype(int)
        mkt["log_history"] = np.log(mkt.history)


        def targeted(d, seed=3, strength=1.5):
            """Subsample in which emailed customers are mostly the best customers."""
            rng = np.random.default_rng(seed)
            z = lambda x: (x - x.mean()) / x.std()
            score = z(d.log_history) - z(d.recency)  # high spending, recent purchase
            p_keep = 1 / (1 + np.exp(-strength * np.where(d.email == 1, score, -score)))
            return d[rng.random(len(d)) < p_keep].reset_index(drop=True)


        rates = mkt.groupby("email").visit.agg(["mean", "count"])
        truth = rates["mean"][1] - rates["mean"][0]
        se = np.sqrt((rates["mean"] * (1 - rates["mean"]) / rates["count"]).sum())
        truth_ci = (truth - 1.96 * se, truth + 1.96 * se)
        obs = targeted(mkt)
        print(f"experiment: {truth:.4f} (95% CI {truth_ci[0]:.4f} to {truth_ci[1]:.4f}); "
              f"subsample: {len(obs):,} customers")
    '''),

    md("""
        ## 1. Same adjustment set, different estimators

        Notebook 09 found the adjustment set {log_history, recency}. pgmpy's
        estimators read it from the graph's roles. Each estimator below uses the
        same set; they differ in how they model the data:

        * **regression adjustment**: a linear model of visits on email and the set;
        * **g-computation**: a flexible model (gradient boosting), then the average
          difference between predictions with everybody emailed and nobody emailed;
        * **inverse propensity weighting (IPW)**: model who gets an email, then
          reweight customers so that both groups look alike;
        * **double machine learning (DML)**: flexible models for both, combined so
          that their errors largely cancel (Chernozhukov et al. 2018).
    """),
    code('''
        graph = DAG([("log_history", "email"), ("recency", "email"),
                     ("log_history", "visit"), ("recency", "visit"), ("email", "visit")],
                    roles={"exposures": "email", "outcomes": "visit",
                           "adjustment": ["log_history", "recency"]})
        X, y = obs[["email", "log_history", "recency"]], obs.visit
        estimates = {"naive": y[X.email == 1].mean() - y[X.email == 0].mean()}

        linear = NaiveAdjustmentRegressor(causal_graph=graph).fit(X, y)
        estimates["regression adjustment"] = linear.estimator_.coef_[0]  # coefficient of email

        boosted = NaiveAdjustmentRegressor(
            causal_graph=graph, estimator=HistGradientBoostingRegressor(random_state=0)).fit(X, y)
        estimates["g-computation (boosting)"] = (boosted.predict(X.assign(email=1)).mean()
                                                 - boosted.predict(X.assign(email=0)).mean())

        Z = obs[["log_history", "recency"]]
        p = LogisticRegression().fit(Z, obs.email).predict_proba(Z)[:, 1]  # propensity score
        w1, w0 = obs.email / p, (1 - obs.email) / (1 - p)
        estimates["IPW"] = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()

        for name, value in estimates.items():
            print(f"{name:26s} {value:.4f}")
        print(f"{'experiment':26s} {truth:.4f}")
    '''),
    exercise(
        """*(live, 3 min)* Add the double machine learning estimate with
        `DoubleMLRegressor`, using gradient boosting
        (`HistGradientBoostingRegressor(random_state=0)`) for the nuisance models.
        The effect is in `.effect_est_.coef_[0]`.""",
        '''
        # dml = DoubleMLRegressor(causal_graph=graph, nuisance_estimators=..., seed=0).fit(X, y)
        # estimates["double ML"] = ...
        print(pd.Series(estimates).round(4).to_string())
        ''',
        '''
        dml = DoubleMLRegressor(causal_graph=graph,
                                nuisance_estimators=HistGradientBoostingRegressor(random_state=0),
                                seed=0).fit(X, y)
        estimates["double ML"] = dml.effect_est_.coef_[0]
        print(pd.Series(estimates).round(4).to_string())
        ''',
        """Double ML gives 0.061, the true effect. All adjusted estimators move from
        the naive 0.106 to the right neighbourhood: regression 0.060, IPW 0.058.
        G-computation with boosting (0.051) falls just below the experiment's
        interval: the regularized model smooths away part of the email effect, the
        bias that DML's cross-fitting and residualization are designed to remove.
        The adjustment set did most of the work; the estimator decides the rest."""),
    md("""
        **The other route: query the fitted network.** Part 1 fitted whole networks
        (notebook 08). Fit one here, on the same graph, and ask it the do-question.
        The network is discrete, so past spending is cut into 8 bins of equal size.
    """),
    code('''
        def fitted_network_effect(bins):
            d = obs.assign(history_bin=pd.qcut(obs.log_history, bins, labels=False, duplicates="drop"))
            network = DiscreteBayesianNetwork([("history_bin", "email"), ("recency", "email"),
                                               ("history_bin", "visit"), ("recency", "visit"),
                                               ("email", "visit")])
            network.fit(d[["history_bin", "recency", "email", "visit"]], estimator=DiscreteMLE())
            ci = CausalInference(network)
            p = {e: ci.query(["visit"], do={"email": e}, show_progress=False).get_value(visit=1)
                 for e in (0, 1)}
            return p[1] - p[0]


        estimates["fitted network"] = fitted_network_effect(bins=8)
        print(f"fitted network (8 bins): {estimates['fitted network']:.4f}")
    '''),
    exercise(
        """*(take-home)* The fitted network trusts every table, including how past
        spending was binned. Try 4, 16 and 32 bins.""",
        '''
        for bins in [8]:  # <- [4, 16, 32]
            print(f"{bins} bins: {fitted_network_effect(bins):.4f}")
        ''',
        '''
        for bins in [4, 16, 32]:
            print(f"{bins} bins: {fitted_network_effect(bins):.4f}")
        ''',
        """Between 0.053 and 0.059, and 16 bins falls outside the experiment's
        interval. The flexible estimators never bin anything; the fitted network
        has to, and every such choice is part of the model it trusts. In return it
        answers any query from one fit."""),
    md("Every estimate against the experiment (the green band is its 95% interval):"),
    code('''
        names = list(estimates)
        colours = [COLOURS["naive"] if n == "naive" else
                   COLOURS["ML"] if ("ML" in n or "boosting" in n) else COLOURS["adjusted"] for n in names]
        fig, ax = plt.subplots(figsize=(6, 0.5 * len(names) + 1))
        ax.axvspan(*truth_ci, color=COLOURS["truth"], alpha=0.2)
        ax.axvline(truth, color=COLOURS["truth"], label="experiment")
        ax.scatter([estimates[n] for n in names], names, color=colours, s=60, zorder=3)
        ax.invert_yaxis()
        ax.set_xlabel("effect of an email on the visit rate")
        ax.legend(loc="lower right")
        print("figure: estimates vs. experiment")
    '''),
    exercise(
        """*(take-home)* Seed 3 is one draw of the subsample. Repeat the naive,
        regression and DML estimates for seeds 0-9. How much do they vary, and is
        the bias of the naive estimate an accident of one draw?""",
        '''
        rows = []
        for seed in range(2):  # <- range(10)
            o = targeted(mkt, seed=seed)
            Xs, ys = o[["email", "log_history", "recency"]], o.visit
            rows.append({"naive": ys[Xs.email == 1].mean() - ys[Xs.email == 0].mean()})
            # <- add "regression" and "double ML"
        print(pd.DataFrame(rows).agg(["mean", "std"]).round(4).to_string())
        ''',
        '''
        rows = []
        for seed in range(10):
            o = targeted(mkt, seed=seed)
            Xs, ys = o[["email", "log_history", "recency"]], o.visit
            dml_s = DoubleMLRegressor(causal_graph=graph,
                                      nuisance_estimators=HistGradientBoostingRegressor(random_state=0),
                                      seed=0).fit(Xs, ys)
            rows.append({
                "naive": ys[Xs.email == 1].mean() - ys[Xs.email == 0].mean(),
                "regression": NaiveAdjustmentRegressor(causal_graph=graph).fit(Xs, ys).estimator_.coef_[0],
                "double ML": dml_s.effect_est_.coef_[0],
            })
        print(pd.DataFrame(rows).agg(["mean", "std"]).round(4).to_string())
        ''',
        """Over ten subsamples the naive estimate is 0.105 on average with a standard
        deviation of 0.003: the bias is systematic. Regression (0.057) and DML
        (0.058) average close to the true 0.061, and vary by about 0.006 from draw
        to draw, so seed 3 is a typical draw."""),

    md("""
        ## 2. Income: the effect of education

        No experiment here: the answer rests entirely on the graph. We extend the
        income graph of notebook 09 with race and country of birth, which also come
        before education. A valid adjustment set is {Age, Sex, Race, Native}.
    """),
    code('''
        a = load_dataset("adult").data
        income = pd.DataFrame({
            "Age": a["age"], "Sex": (a["sex"] == "Female").astype(int),
            "Race": (a["race"] == "White").astype(int),
            "Native": (a["nat-count"] == "United-States").astype(int),
            "Education": a["educ-num"], "Income": (a["Income"] == ">50K").astype(int)})
        confounders = ["Age", "Sex", "Race", "Native"]
        income_graph = DAG([(c, "Education") for c in ["Age", "Race", "Native"]]
                           + [(c, "Income") for c in confounders] + [("Education", "Income")],
                           roles={"exposures": "Education", "outcomes": "Income",
                                  "adjustment": confounders})
        Xi, yi = income[["Education", *confounders]], income.Income
        educ = {
            "naive": smf.ols("Income ~ Education", data=income).fit().params["Education"],
            "regression adjustment": NaiveAdjustmentRegressor(causal_graph=income_graph)
                                     .fit(Xi, yi).estimator_.coef_[0],
            "double ML": DoubleMLRegressor(causal_graph=income_graph,
                                           nuisance_estimators=HistGradientBoostingRegressor(random_state=0),
                                           seed=0).fit(Xi, yi).effect_est_.coef_[0],
        }
        print(pd.Series(educ).round(4).to_string())
    '''),
    md("""
        **The fitted-network route.** Notebook 08 fitted the census network (age in
        four groups, sex, education, occupation, income). Its do-curve,
        $P(\\text{Income} = 1 \\mid do(\\text{Education} = e))$, summarised by a
        slope weighted by how common each level is. (Notebook 08's simulation check
        adds the arrow Sex → Education; the do-curve is the same with or without
        it.)
    """),
    code('''
        occupation = a["occup"].astype(str)
        census = pd.DataFrame({
            "Age": pd.cut(a["age"], [16, 29, 44, 59, 90],
                          labels=["17-29", "30-44", "45-59", "60-90"]).astype(str),
            "Sex": a["sex"].astype(str), "Education": a["educ-num"],
            "Occupation": occupation.where(occupation != "*"),
            "Income": (a["Income"] == ">50K").astype(int)}).dropna()
        states = {"Age": ["17-29", "30-44", "45-59", "60-90"], "Sex": ["Female", "Male"],
                  "Education": list(range(1, 17)),
                  "Occupation": sorted(census.Occupation.unique()), "Income": [0, 1]}
        census_net = DiscreteBayesianNetwork([
            ("Age", "Education"), ("Education", "Occupation"), ("Sex", "Occupation"),
            ("Age", "Occupation"), ("Education", "Income"), ("Occupation", "Income"),
            ("Age", "Income"), ("Sex", "Income")])
        census_net.fit(census, estimator=DiscreteMLE(state_names=states))
        ci = CausalInference(census_net)
        curve = pd.Series({e: ci.query(["Income"], do={"Education": e}, show_progress=False)
                           .get_value(Income=1) for e in states["Education"]})
        level = curve.index.to_numpy(float)
        weight = census.Education.value_counts(normalize=True).sort_index().to_numpy()
        e_bar, y_bar = np.average(level, weights=weight), np.average(curve, weights=weight)
        educ["fitted network"] = (np.sum(weight * (level - e_bar) * (curve - y_bar))
                                  / np.sum(weight * (level - e_bar) ** 2))
        print(curve.round(3).to_string())
        print(f"weighted mean point: level {e_bar:.2f}, P(Income = 1) {y_bar:.3f}")
        print(f"per level: levels 1-8 {(curve[8] - curve[1]) / 7:.3f}, "
              f"levels 9-16 {(curve[16] - curve[9]) / 7:.3f}")
        print(pd.Series(educ).round(4).to_string())
    '''),
    code('''
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(curve.index, curve, "o-", color=COLOURS["adjusted"], label="fitted network: do-curve")
        slope = educ["regression adjustment"]
        ax.plot(curve.index, y_bar + slope * (curve.index - e_bar), color="grey",
                label=f"one slope: {slope:.3f} per level")
        ax.set_xlabel("education level")
        ax.set_ylabel("P(Income > 50K | do(education))")
        ax.legend()
        print("figure: the do-curve vs one slope")
    '''),
    md("""
        The fitted network gives a smaller slope (0.048) than the regression
        (0.054): its graph leaves out race and country of birth, it cuts age into
        four groups, and it weights the levels differently. More useful is the
        curve itself: almost flat up to level 8, then steep from high school (9)
        on. One slope hides that; the fitted model answers it.
    """),
    md("""
        One more education level raises the probability of earning over \\$50K by
        about 5 points under every estimator. The estimators agree because they share
        the same assumption: no common cause of education and income outside
        {Age, Sex, Race, Native}. Ability and family background are obvious
        candidates. How strong would they need to be?
    """),

    md("""
        ## 3. Sensitivity analysis

        Cinelli and Hazlett (*JRSS-B* 2020) describe a hidden confounder $Z$ by two
        numbers: the share of the treatment's residual variance it explains,
        $R^2_{D \\sim Z \\mid X}$, and the share of the outcome's residual variance,
        $R^2_{Y \\sim Z \\mid D, X}$. For a linear regression, the bias it causes is

        $$|\\text{bias}| = \\text{se}(\\hat\\beta)\\,\\sqrt{\\text{df}}\\,
          \\sqrt{\\frac{R^2_{Y \\sim Z \\mid D,X}\\; R^2_{D \\sim Z \\mid X}}{1 - R^2_{D \\sim Z \\mid X}}}.$$

        The **robustness value** (RV) is the strength, equal on both sides, that
        would bring the estimate to zero. To judge whether that is plausible, compare
        it with the observed covariates (**benchmarking**): a confounder $k$ times as
        strong as covariate $X_j$.
    """),
    code('''
        def partial_r2(fit, var):
            t = fit.tvalues[var]
            return t**2 / (t**2 + fit.df_resid)


        def robustness_value(fit, d):
            f = abs(fit.tvalues[d]) / np.sqrt(fit.df_resid)  # partial Cohen's f of the treatment
            return 0.5 * (np.sqrt(f**4 + 4 * f**2) - f**2)


        def adjusted_estimate(fit, d, r2_d, r2_y):
            bias = fit.bse[d] * np.sqrt(fit.df_resid) * np.sqrt(r2_y * r2_d / (1 - r2_d))
            return np.sign(fit.params[d]) * (abs(fit.params[d]) - bias)


        def benchmark(outcome_fit, treatment_fit, xj, k=1.0):
            """(R2_D, R2_Y) of a confounder k times as strong as covariate xj (Cinelli and Hazlett, Sec. 6)."""
            r2dx, r2yx = partial_r2(treatment_fit, xj), partial_r2(outcome_fit, xj)
            r2_d = k * r2dx / (1 - r2dx)
            r2zx = k * r2dx**2 / ((1 - k * r2dx) * (1 - r2dx))
            r2_y = ((np.sqrt(k) + np.sqrt(r2zx)) / np.sqrt(1 - r2zx))**2 * r2yx / (1 - r2yx)
            return r2_d, min(r2_y, 1.0)


        def contour_plot(fit, d, points, r2_max=(0.5, 0.5)):
            """Adjusted estimate for every confounder strength, with labelled points."""
            r2_d, r2_y = np.meshgrid(np.linspace(0, r2_max[0], 200), np.linspace(0, r2_max[1], 200))
            est = adjusted_estimate(fit, d, r2_d, r2_y)
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            lines = ax.contour(r2_d, r2_y, est, levels=8, colors="grey", linewidths=0.8)
            ax.clabel(lines, fontsize=8)
            ax.contour(r2_d, r2_y, est, levels=[0], colors=COLOURS["naive"], linestyles="--")
            for label, (x, y) in points.items():
                ax.scatter(x, y, color="black", zorder=3)
                ax.annotate(f"{label}: {adjusted_estimate(fit, d, x, y):.3f}", (x, y),
                            textcoords="offset points", xytext=(5, 5), fontsize=9)
            ax.set_xlabel("$R^2$ of the confounder with the treatment")
            ax.set_ylabel("$R^2$ of the confounder with the outcome")
            return ax
    '''),
    md("""
        **A test where we know the answer.** Pretend recency was never recorded and
        adjust for history only. Recency is then a real hidden confounder, and we can
        check the sensitivity analysis against it.
    """),
    code('''
        short = smf.ols("visit ~ email + log_history", data=obs).fit()        # recency "unobserved"
        short_d = smf.ols("email ~ log_history", data=obs).fit()
        full = smf.ols("visit ~ email + log_history + recency", data=obs).fit()
        full_d = smf.ols("email ~ log_history + recency", data=obs).fit()
        print(f"estimate without recency: {short.params['email']:.4f} (truth {truth:.4f})")
        print(f"robustness value: {robustness_value(short, 'email'):.3f}")

        points = {"1x history": benchmark(short, short_d, "log_history"),
                  "recency (actual)": (partial_r2(full_d, "recency"), partial_r2(full, "recency"))}
        for label, (r2d, r2y) in points.items():
            print(f"{label:17s} R2_D = {r2d:.3f}, R2_Y = {r2y:.4f}, "
                  f"adjusted estimate = {adjusted_estimate(short, 'email', r2d, r2y):.4f}")
        contour_plot(short, "email", points, r2_max=(0.4, 0.02))
    '''),
    md("""
        Without recency the estimate is 0.084, 39% too high. The robustness value is
        0.09: a confounder explaining 9% of the residual variance of both email and
        visits would remove the effect. A confounder as strong as purchase history
        would lower it to 0.043. The real hidden confounder, recency, is somewhat
        weaker; correcting for its actual strength gives 0.060, the estimate with
        recency included, close to the true 0.061. The benchmark bracketed the truth.
    """),
    exercise(
        """*(live, 5 min)* Now the income estimate, where nothing is known. Compute
        the robustness value of the education coefficient, and benchmark a confounder
        as strong as each observed covariate. Would a confounder like age overturn
        the conclusion? Would ability?""",
        '''
        outcome_fit = smf.ols("Income ~ Education + Age + Sex + Race + Native", data=income).fit()
        treatment_fit = smf.ols("Education ~ Age + Sex + Race + Native", data=income).fit()
        print(f"estimate {outcome_fit.params['Education']:.4f}")
        # <- robustness_value(...), then benchmark(outcome_fit, treatment_fit, xj) for each covariate
        ''',
        '''
        outcome_fit = smf.ols("Income ~ Education + Age + Sex + Race + Native", data=income).fit()
        treatment_fit = smf.ols("Education ~ Age + Sex + Race + Native", data=income).fit()
        print(f"estimate {outcome_fit.params['Education']:.4f}, "
              f"robustness value {robustness_value(outcome_fit, 'Education'):.3f}")
        points = {f"1x {xj}": benchmark(outcome_fit, treatment_fit, xj) for xj in confounders}
        for label, (r2d, r2y) in points.items():
            print(f"{label:10s} R2_D = {r2d:.4f}, R2_Y = {r2y:.4f}, "
                  f"adjusted = {adjusted_estimate(outcome_fit, 'Education', r2d, r2y):.4f}")
        contour_plot(outcome_fit, "Education", {"1x Age": points["1x Age"]})
        ''',
        """The robustness value is 0.30: a hidden confounder would have to explain
        30% of the residual variance of both education and income to remove the
        effect. Each observed covariate explains under 1% of education, so a
        confounder like age, sex, race or country of birth barely moves the
        estimate (0.054 → 0.053 for age). But that comparison is reassuring only if
        the hidden confounder resembles the observed ones. Ability and family
        background predict education far better than age does; whether they reach
        30% is a substantive question, not a statistical one. Sensitivity analysis
        turns "there may be confounding" into a number that experts can argue about."""),

    md("""
        ## Take-home

        * With the right adjustment set, very different estimators agree with the
          experiment; without it, no estimator can help.
        * Flexible models need care: double ML corrects the bias of plugging in a
          regularized model.
        * Every observational estimate rests on "no hidden confounder";
          sensitivity analysis says how strong a violation would have to be.
    """),
]
