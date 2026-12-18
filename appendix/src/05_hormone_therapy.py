"""Appendix notebook 05: does hormone therapy protect the heart? (healthy users, prevalent users).

The long version of the cut slide "Example 5: Does Hormone Therapy Protect the
Heart?" (sections/cut_for_length.tex): the observational comparison, who the
users were, a negative-control outcome, the causal graph with a hidden cause,
what pgmpy can and cannot identify, why the randomized trial answers the
question, and the prevalent-user (timing) bias. Data: NHANES 1999-2002 with
deaths to 2019 (data/hormone_therapy.csv), plus published counts and estimates
from the Women's Health Initiative and the Nurses' Health Study, typed in with
their sources.
"""
from _cells import code, md

TITLE = "Does Hormone Therapy Protect the Heart? Healthy Users, Prevalent Users and a Trial"
ABOUT = """
In the 1990s, women who took hormones after menopause had 40-60% less heart
disease than women who did not, even after adjusting for age and the usual risk
factors. The randomized trial that followed found *more* heart disease. This
notebook shows why the two disagree, with 1,017 US women from NHANES 1999-2002
whose deaths were traced to 2019 and the published numbers of the Nurses'
Health Study and the Women's Health Initiative. pgmpy tells us what the
observational data can identify (not the effect), what a negative-control
outcome reveals, why randomization works, and how starting the clock at the
wrong time biases a comparison.
"""

CELLS = [
    md("""
        ## 1. The question

        After menopause, a woman's estrogen level falls. In the 1980s and 1990s many
        doctors prescribed hormone therapy (estrogen, or estrogen with a progestin)
        not only for hot flushes but also to **prevent heart disease**, the main
        killer of older women. The decision: should a healthy woman past menopause
        take hormones to protect her heart?

        The evidence came from observational studies. The largest, the Nurses'
        Health Study (NHS; Grodstein et al., *NEJM* 1996), followed 59,337 nurses
        for up to 16 years. Women taking estrogen with a progestin had a relative
        risk (RR) of major coronary heart disease of 0.39 (95% CI 0.19-0.78)
        compared with women who did not use hormones, and women taking estrogen
        alone 0.60 (0.43-0.83). This was not a naive comparison: the model adjusted
        for age and the usual cardiovascular risk factors.

        Then the Women's Health Initiative (WHI) randomized 16,608 women aged 50-79
        to estrogen plus progestin or placebo (Rossouw et al., *JAMA* 2002). The
        trial was stopped early: coronary heart disease (CHD) had a hazard ratio of
        1.29 (nominal 95% CI 1.02-1.63; 1.24 in the final analysis, Manson et al.,
        *NEJM* 2003). Seeing (who had heart disease among women who chose hormones)
        and doing (what hormones do to a woman's heart) pointed in opposite
        directions. This notebook asks why.
    """),

    md("""
        ## 2. The data

        The patient-level data of the NHS and the WHI are available only by
        application, so we use a public survey with the same structure as the
        nurses' study: hormone use recorded once, then deaths followed for years.

        **NHANES.** The US National Health and Nutrition Examination Survey
        interviews and examines a sample of the US population. In 1999-2002 women
        were asked whether they had ever used female hormones and whether they took
        them *now*, in which form and for how long. NCHS links participants to the
        National Death Index; the public-use Linked Mortality Files record deaths
        and their underlying cause up to 31 December 2019, so every woman here was
        followed for at least 17 years.

        `../data/hormone_therapy.csv` (written by `../data/hormone_therapy.py`) has
        one row per woman aged 50-79 who took hormones at the interview
        (`hormones` = 1) or never had (0), with no history of heart disease, angina,
        heart attack or stroke (the question is prevention), and every covariate
        recorded:

        - `age`; `college` (some college or more), `low_income` (family income below
          twice the poverty line), `white` (non-Hispanic white);
        - `smoker` (smokes now), `obese` (BMI 30 or more), `diabetes`, `high_bp`
          (ever told), `fair_poor_health` (her own rating);
        - `years_on_hormones` and `progestin` (users only);
        - `months` from the interview to death or to the end of 2019, and the
          `cause` of death (`heart`, `cancer`, `stroke`, `other`, or `alive`).

        **What is not recorded.** How health-conscious a woman was, how often she
        saw a doctor, her diet and exercise, when she started hormones relative to
        menopause, and whether she kept taking them after the interview (many women
        stopped after July 2002, when the WHI results were published). The rows are not
        weighted, so they describe this sample, not the US population.
    """),
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf

        from pgmpy.base import DAG
        from pgmpy.identification import ID, Adjustment
        from pgmpy.inference import CausalInference
        from pgmpy.models import DiscreteBayesianNetwork
    '''),
    code('''
        h = pd.read_csv("../data/hormone_therapy.csv")
        within_15 = h.months <= 180  # deaths within 15 years of the interview
        h["heart_death"] = (within_15 & (h.cause == "heart")).astype(int)
        h["other_death"] = (within_15 & ~h.cause.isin(["alive", "heart"])).astype(int)
        h["death"] = h.heart_death + h.other_death
        print(h.drop(columns="cycle").head(3).to_string(index=False))
        print(f"\\n{len(h):,} women: {h.hormones.sum()} took hormones, {(h.hormones == 0).sum()} never had")
    '''),

    md("""
        ## 3. The naive analysis

        Fifteen years is a window that every woman's follow-up covers. The first
        comparison: the share of users and of never-users who died within it, of
        heart disease (`heart_death`), of any other cause (`other_death`), and of
        any cause (`death`). RR is the users' risk divided by the never-users'.

        Users are also younger, so the second is a predictive model of the kind the
        NHS used, adjusted for age and the usual cardiovascular risk factors.
        Poisson regression of a 0/1 outcome gives risk ratios directly, and robust
        standard errors make its confidence intervals valid (Zou, *AJE* 2004).
    """),
    code('''
        outcomes = ["heart_death", "other_death", "death"]
        n = h.groupby("hormones")[outcomes].sum().T.rename(columns={0: "never", 1: "users"})
        risk = h.groupby("hormones")[outcomes].mean().T.rename(columns={0: "never %", 1: "users %"})
        table = n.join(100 * risk)
        table["RR"] = table["users %"] / table["never %"]
        print("deaths within 15 years of the interview:")
        print(table.round(2).to_string())
    '''),
    code('''
        SOCIAL = ["college", "low_income", "white"]
        RISK = ["smoker", "obese", "diabetes", "high_bp", "fair_poor_health"]


        def risk_ratio(outcome, adjust=()):
            """Users vs never-users: RR and 95% CI from a Poisson regression with robust errors."""
            formula = f"{outcome} ~ hormones" + "".join(f" + {c}" for c in adjust)
            fit = smf.glm(formula, data=h, family=sm.families.Poisson()).fit(cov_type="HC0")
            return np.exp([fit.params["hormones"], *fit.conf_int().loc["hormones"]])


        for outcome in ["heart_death", "death"]:
            rr, lo, hi = risk_ratio(outcome, ["age"] + RISK)
            print(f"{outcome:12s} RR {rr:.2f} (95% CI {lo:.2f}-{hi:.2f}), adjusted for age, risk factors")
    '''),
    md("""
        The users died less often of everything. Within 15 years, 3.6% of them
        died of heart disease against 5.3% of the never-users (RR 0.68), and 17.3%
        died of any cause against 31.4% (RR 0.55). For heart disease, 48 deaths
        are too few for a clear answer: adjusted for age and risk factors the RR
        is 1.13, with a 95% confidence interval from 0.59 to 2.15, compatible with
        both lower and higher heart-disease mortality among users. The published
        numbers count a different outcome: the NHS's 0.39 and the WHI's 1.29 are
        for coronary events (heart attacks and coronary deaths), not deaths from
        any heart disease, so they are not directly comparable with this sample.
        The NHS, with 770 heart attacks and coronary deaths, had the precision
        this sample lacks.

        For death from any cause the model is clear: adjusted for age and risk
        factors, users died 27% less often (RR 0.73, 95% CI 0.58-0.93). The NHS
        found the same, 0.63 (0.56-0.70) for current users (Grodstein et al., *NEJM*
        1997). Read as a recipe: take hormones and live longer. The WHI trial found
        no difference in deaths (231 with estrogen plus progestin, 218 with placebo,
        HR 0.98, 95% CI 0.82-1.18; Rossouw et al. 2002), nor did its trial of
        estrogen alone (HR 1.04, 0.88-1.22; Anderson et al., *JAMA* 2004). Before
        acting on the model, ask who the users were.
    """),

    md("""
        ## 4. Who took hormones?

        The share of each group with each characteristic (age in years):
    """),
    code('''
        profile = h.groupby("hormones")[["age"] + SOCIAL + RISK].mean().T
        print(profile.rename(columns={0: "never", 1: "users"}).round(3).to_string())

        users = h[h.hormones == 1]
        print(f"\\nusers: median {users.years_on_hormones.median():.0f} years on hormones, "
              f"{(users.years_on_hormones >= 2).mean():.1%} for 2 years or more; "
              f"{users.progestin.mean():.1%} also took a progestin")
    '''),
    md("""
        The users were not like the never-users. They were more often college
        educated (54.5% against 28.4%), less often poor (23.2% against 54.3%),
        more often white (72.9% against 39.3%), less often obese or diabetic, and
        half as likely to rate their health fair or poor (17.3% against 33.5%);
        they smoked as often, and as many had high blood pressure.
        Women who choose a preventive medicine, and whose doctors prescribe it, tend
        to be healthier and better off in many ways. Matthews et al. (*AJE* 1996)
        found the same *before* the women started: future users already had better
        cholesterol, blood pressure and weight. This is the **healthy-user effect**.

        And they were **prevalent users**: at the interview they had been taking
        hormones for a median of 9 years, 90.5% for 2 years or more. The NHS also
        compared current users with never-users. Section 5, step 5 returns to why
        that matters.
    """),

    md("""
        ## 5. The causal analysis

        ### Step 1: Draw the causal graph

        Five nodes, with the nine recorded covariates grouped into one:

        - **recorded** (age, social position, risk factors) → hormones, heart_death,
          other_death: older, poorer, sicker women take hormones less and die more.
        - **health_seeking** → the same three: health consciousness, access to care
          and everything else that makes a woman both take a preventive medicine and
          live longer. Not recorded, so *latent*.
        - **hormones → heart_death**: the effect we want.
        - **No arrow hormones → other_death.** In the trials hormones did not change
          deaths from other causes (WHI 2002: deaths from other causes HR 0.92,
          95% CI 0.74-1.14; over 18 years, cancer deaths 1.03 and deaths from
          other causes 0.95, both trials pooled; Manson et al., *JAMA* 2017). This
          missing arrow makes other_death a **negative-control outcome**: anything
          that links hormones to it is bias.

        A helper draws a graph: dashed for latent, shaded for what an analysis
        conditions on.
    """),
    code('''
        def draw(graph, pos, shaded=(), title=""):
            fig, ax = plt.subplots(figsize=(6.5, 2.8))
            box = {v: ax.text(*pos[v], v, ha="center", va="center", bbox=dict(
                       boxstyle="round", fc="0.85" if v in shaded else "white",
                       ec="0.2", ls="--" if v in graph.latents else "-")) for v in graph}
            for u, v in graph.edges():
                ax.annotate("", pos[v], pos[u], arrowprops=dict(
                    arrowstyle="-|>", color="0.3", ls="--" if u in graph.latents else "-",
                    patchA=box[u].get_bbox_patch(), patchB=box[v].get_bbox_patch()))
            xs, ys = zip(*pos.values())
            ax.set(xlim=(min(xs) - 1, max(xs) + 1), ylim=(min(ys) - 0.4, max(ys) + 0.4), title=title)
            ax.axis("off")
    '''),
    code('''
        edges = [(c, t) for c in ["recorded", "health_seeking"]
                 for t in ["hormones", "heart_death", "other_death"]]
        edges += [("hormones", "heart_death")]
        roles = {"exposures": "hormones", "outcomes": "heart_death"}
        hidden = DAG(edges, latents={"health_seeking"}, roles=roles)
        recorded_only = DAG([e for e in edges if "health_seeking" not in e], roles=roles)

        POS = {"hormones": (0, 1.2), "heart_death": (4.2, 1.2), "other_death": (6.2, 1.2),
               "recorded": (2.6, 2.6), "health_seeking": (2.6, -0.2)}
        draw(hidden, POS, shaded=["recorded"], title="shaded: adjusted for in the regression")
    '''),

    md("""
        ### Step 2: What can the data identify?

        Two versions of the graph: `recorded_only`, in which the recorded covariates
        are the only common causes, and `hidden`, with health seeking. For each,
        pgmpy's `Adjustment` looks for a valid adjustment set and `ID` (the general
        identification algorithm) for any formula for $P(\\text{heart\\_death} \\mid
        do(\\text{hormones}))$ in terms of observed probabilities.
    """),
    code('''
        for name, g in [("recorded_only", recorded_only), ("hidden", hidden)]:
            identified, found = Adjustment().identify(g)
            formula = ID().identify(g)
            print(f"{name}: adjustment set {identified.get_role('adjustment') if found else None}")
            print("   ID:", formula if formula is False else formula.to_latex())
    '''),
    md("""
        If the recorded covariates were the only common causes, adjusting for them
        would identify the effect (the back-door formula). With health seeking in
        the graph there is no adjustment set, and `ID` returns `False`: the arrow
        health_seeking → hormones opens a back-door path that nothing observed can
        block. No regression on these columns, however flexible, estimates the
        effect, and more data would not help.

        That conclusion rests on the arrow from health seeking, an assumption. Can
        the data speak to it?

        ### Step 3: Test the graph with the negative control

        The two graphs make different predictions about other_death. In
        `recorded_only`, hormones and other_death are $d$-separated given the
        recorded covariates: after adjustment, users and never-users should die of
        other causes equally often (RR 1). In `hidden` they stay $d$-connected
        through health seeking. The adjustment set comes from pgmpy; the regression
        uses its nine columns.
    """),
    code('''
        for name, g in [("recorded_only", recorded_only), ("hidden", hidden)]:
            print(f"{name}: hormones, other_death d-connected given recorded:",
                  g.is_dconnected("hormones", "other_death", observed=["recorded"]))

        identified, found = Adjustment().identify(recorded_only)
        COLUMNS = {"recorded": ["age"] + SOCIAL + RISK}  # graph node -> data columns
        adjust = [c for node in identified.get_role("adjustment") for c in COLUMNS[node]]
        rows = {o: [risk_ratio(o)[0], risk_ratio(o, ["age"])[0], *risk_ratio(o, adjust)] for o in outcomes}
        index = ["crude", "age only", "all recorded", "CI low", "CI high"]
        print(pd.DataFrame(rows, index=index).T.round(2).to_string())
    '''),
    md("""
        Adjusting changes the heart-disease RR from 0.68 to 0.94 for age alone and
        to 1.07 (95% CI 0.57-2.02) for everything recorded: the users were 2.2
        years younger, and that explains most of their advantage. But the negative
        control fails the test: adjusted, the users still died of other causes 37%
        less often (RR 0.63, 95% CI 0.47-0.86), and of any cause 31% less often
        (0.69). Hormones do not do that, according to both trials. Granted that
        missing arrow (the exclusion assumption behind any negative control),
        `recorded_only` is wrong: something besides the recorded covariates links
        hormone use and survival. The test does not name it. Health seeking is the
        obvious candidate, but covariates recorded coarsely (each risk factor is one
        yes/no item) would leave a similar residual association. Petitti et al.
        (*Obstet. Gynecol.* 1987) made the same argument with a sharper control:
        estrogen users also died less often of accidents, suicide and homicide,
        which have "no plausible biologic explanation".

        **What adjustment can and cannot fix.** It removed the bias that runs
        through recorded variables, mostly age. It cannot remove the bias
        through health seeking, which the negative control suggests is still there;
        the same bias presumably pulls the adjusted heart-disease RR down, toward
        "protective". The NHS adjusted for age and the usual risk factors, but it
        could not record health seeking either. This is the healthy-user
        bias of the NHS, and a predictive model cannot tell it apart from an
        effect: it predicts equally well either way.

        ### Step 4: Randomization cuts the arrows into hormones

        In the WHI a random number, not the woman or her doctor, decided who took
        hormones. In the graph that is **graph surgery**: every arrow into hormones
        is deleted, the one from health seeking included, and health seeking can
        stay hidden. pgmpy's `DAG.do` performs the surgery; the adjustment set
        becomes empty, so the effect is the plain comparison of the two arms. A
        Bayesian network with one arrow, fitted to the trial's counts (Rossouw et
        al. 2002, Table 2), answers the do-query; with nothing to adjust for, it
        equals the observed risk in each arm.
    """),
    code('''
        trial = hidden.do(["hormones"])  # randomization: no arrows into hormones
        identified, found = Adjustment().identify(trial)
        print("parents of hormones:", list(trial.predecessors("hormones")),
              "| adjustment set:", identified.get_role("adjustment"))
        # WHI estrogen + progestin trial (Rossouw et al., JAMA 2002, Table 2); 0 placebo, 1 E+P
        women, chd, months = {0: 8102, 1: 8506}, {0: 122, 1: 164}, {0: 61.2, 1: 62.2}  # mean follow-up
        counts = pd.DataFrame([(s, y, chd[s] if y else women[s] - chd[s]) for s in (0, 1) for y in (0, 1)],
                              columns=["hormones", "chd", "n"])
        net = DiscreteBayesianNetwork([("hormones", "chd")])
        net.fit(counts[["hormones", "chd"]], sample_weight=counts.n)
        doing = CausalInference(net)
        p = {s: doing.query(["chd"], do={"hormones": s}, show_progress=False).get_value(chd=1)
             for s in (0, 1)}
        rate = {s: 1e4 * chd[s] / (women[s] * months[s] / 12) for s in (0, 1)}  # per 10,000 woman-years
        print(f"CHD: placebo {p[0]:.2%}, E+P {p[1]:.2%} (RR {p[1] / p[0]:.2f}); per 10,000 "
              f"woman-years {rate[0]:.1f} vs {rate[1]:.1f} (ratio {rate[1] / rate[0]:.2f})")
    '''),
    md("""
        During the trial (mean follow-up 5.2 years), 1.93% of the women on estrogen
        plus progestin had a heart attack or died of CHD, against 1.51% on placebo:
        RR 1.28, or 37.2 against 29.5 events per 10,000 woman-years (ratio 1.26;
        the paper's Cox model gives HR 1.29). Hormones did not protect the heart;
        if anything, they harmed it. Randomization answered the question that no
        adjustment of the observational data could, because it removed the arrow
        that the observational analysis could not block.

        ### Step 5: When did the clock start? Prevalent users

        Healthy users are half of the story. The other half is timing. In the trial
        the harm came early: the CHD rate ratio was 1.78 in the first year
        (Rossouw et al. 2002, Table 4), and Manson et al. (2003) report HR 1.81
        (95% CI 1.09-3.01) for year 1. From the 2002 table's events and annualized
        percentages:
    """),
    code('''
        # CHD by year of follow-up, WHI E+P trial (Rossouw et al., JAMA 2002, Table 4):
        # events (annualized %) with estrogen + progestin and with placebo, and their ratio
        t4 = pd.DataFrame({"ep": [43, 36, 20, 25, 23, 17],
                           "ep_pct": [0.51, 0.43, 0.24, 0.32, 0.39, 0.33],
                           "placebo": [23, 30, 18, 24, 9, 18],
                           "placebo_pct": [0.29, 0.38, 0.23, 0.32, 0.16, 0.42],
                           "ratio": [1.78, 1.15, 1.06, 0.99, 2.38, 0.78]},
                          index=["1", "2", "3", "4", "5", "6+"])
        print(t4.rename_axis("year").to_string())
        woman_years = {arm: 100 * t4[arm] / t4[f"{arm}_pct"] for arm in ("ep", "placebo")}
        for label, ys in [("years 1-2", ["1", "2"]), ("years 3 and later", ["3", "4", "5", "6+"])]:
            r = {arm: t4[arm][ys].sum() / woman_years[arm][ys].sum() for arm in ("ep", "placebo")}
            print(f"{label}: E+P {1e4 * r['ep']:.0f}, placebo {1e4 * r['placebo']:.0f} per 10,000 "
                  f"woman-years, ratio {r['ep'] / r['placebo']:.2f}")
    '''),
    md("""
        (Woman-years are recovered as events ÷ annualized rate, so they carry the
        rounding of the published percentages.) In the first two years the rate
        ratio was 1.40; from year 3 on, 1.14. Now picture an observational study
        that enrols women who are *already* taking hormones, as the NHS and NHANES
        did. A woman who had a heart attack in her first years of therapy usually
        stopped taking it, or died, and so is not a current user free of heart
        disease when the study starts. The early harm has already happened, out of
        sight, and the women who remain on hormones are those who tolerated them.

        In a graph (Ray, *AJE* 2003, names both biases): `started` is starting
        therapy years before the study, `early_event` a heart event in the first
        years, `frailty` a hidden susceptibility, `taking_now` what a survey records
        as current use, and `risk_factors` covariates measured at the interview,
        years after the start.
    """),
    code('''
        prevalent = DAG([("started", "early_event"), ("frailty", "early_event"),
                         ("frailty", "heart_death"), ("early_event", "taking_now"),
                         ("started", "taking_now"), ("started", "risk_factors"),
                         ("risk_factors", "heart_death"), ("started", "heart_death")],
                        latents={"frailty"}, roles={"exposures": "started", "outcomes": "heart_death"})
        POS2 = {"started": (0, 1), "taking_now": (0, 2.6), "early_event": (2.0, 2.0),
                "frailty": (4.0, 2.6), "risk_factors": (2.2, 0), "heart_death": (4.6, 1)}
        draw(prevalent, POS2, shaded=["taking_now", "early_event", "risk_factors"],
             title="shaded: what a comparison of current users conditions on")
        for given in [[], ["early_event"], ["taking_now"]]:
            print(f"started, frailty d-connected given {given}:",
                  prevalent.is_dconnected("started", "frailty", observed=given))
        for adjustment in [["risk_factors"], []]:
            ok = Adjustment().validate(prevalent.with_role("adjustment", adjustment))
            print(f"adjustment set {adjustment} valid: {ok}")
    '''),
    md("""
        Two biases, both visible in the graph:

        - **Survivor selection.** early_event is a collider on started →
          early_event ← frailty. Comparing current users conditions on it (through
          its effect taking_now), and so does leaving out women with a history of
          heart disease, as section 2 did: both open the path, so that among
          event-free current users the less frail are over-represented. The early
          harm turns into apparent protection.
        - **Adjusting for effects of the therapy.** Covariates measured years after
          the start (weight, blood pressure, self-rated health) may be changed by
          the hormones themselves. `validate` rejects {risk_factors}: it would block
          part of the effect.

        The empty set is valid when the clock starts at the start of therapy: compare
        women who *start* hormones with women who do not, from that day on, with
        covariates measured before it. This is a **new-user design**, the
        observational study analysed like a trial (target trial emulation).
        Hernán et al. (*Epidemiology* 2008) did this with the nurses' own data:
        eligible women who had not used hormones for two years, "initiators" of
        estrogen plus progestin against "noninitiators", followed from initiation.
    """),
    code('''
        # CHD, estrogen + progestin vs none: ratio and 95% CI (sources in the text)
        studies = pd.DataFrame([
            ("NHS 1996: users vs non-users", 0.39, 0.19, 0.78, "prevalent users"),
            ("NHS: current vs never users", 0.68, 0.55, 0.83, "prevalent users"),
            ("NHS re-analysed, same contrast", 0.85, 0.68, 1.07, "prevalent users"),
            ("NHS as a trial of new users", 0.96, 0.78, 1.18, "new users"),
            ("NHS new users, first 2 years", 1.42, 0.92, 2.20, "new users"),
            ("WHI trial, final", 1.24, 1.00, 1.54, "randomized"),
            ("WHI, first 2 years", 1.68, 1.15, 2.45, "randomized")],
            columns=["study", "ratio", "low", "high", "design"])
        print(studies.to_string(index=False))
    '''),
    code('''
        colours = {"prevalent users": "#C82828", "new users": "#234BC8", "randomized": "#148C3C"}
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        for y, s in enumerate(studies[::-1].itertuples()):  # first study at the top
            ax.errorbar(s.ratio, y, xerr=[[s.ratio - s.low], [s.high - s.ratio]], fmt="o",
                        color=colours[s.design])
        ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=d)
                           for d, c in colours.items()], frameon=False, loc="upper right")
        ax.axvline(1, color="0.6", lw=1)
        ax.set(xscale="log", xlim=(0.15, 4), yticks=range(len(studies)), yticklabels=studies.study[::-1],
               xlabel="hazard ratio for CHD (log scale)")
        ax.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"], minor=False)
        ax.minorticks_off()
        ax.spines[["top", "right"]].set_visible(False)
    '''),
    md("""
        From top to bottom: the 1996 NHS estimate (Grodstein et al.); a later NHS
        estimate for current against never users of estrogen plus progestin, 0.68
        (Grodstein et al., *J. Womens Health* 2006, as reported by Hernán et al.
        2008); the same contrast re-analysed by Hernán et al., 0.85; their new-user
        emulation, 0.96 (95% CI 0.78-1.18) over the whole follow-up and 1.42
        (0.92-2.20) in the first two years; the WHI, 1.24 in the final analysis and
        1.68 (1.15-2.45) in the first two years (the WHI estimate quoted by Hernán
        et al.; the 2002 table above gives about 1.4 with fewer events).

        Analysed like a trial, the nurses' data come close to the WHI: the early
        excess is there, and the long-run ratio is near 1. A gap remains (0.96
        against 1.24), though the confidence intervals overlap. The new-user design
        fixes the timing, and Hernán et al. adjusted for many characteristics
        measured before initiation (education, body-mass index, smoking, physical
        activity, diet, aspirin and multivitamin use, among others), but health
        seeking itself was still unrecorded. Hernán et al.
        also found that the effect differed by years since menopause, as did the
        WHI: CHD HR 0.76 (95% CI 0.50-1.16) within 10 years of menopause, 1.10 at
        10-19 years and 1.28 (1.03-1.58) at 20 or more (both WHI trials pooled;
        Rossouw et al., *JAMA* 2007). Women in the observational cohorts tended to
        start hormones around menopause; the WHI women were 63 on average, most of
        them years past it.

        ## 6. What the analysis still assumes

        - **NHANES is small.** 48 heart-disease deaths cannot estimate the effect on
          the heart; the notebook uses NHANES to show the users' profile and the
          negative control, where the numbers are larger (221 other deaths).
        - **One snapshot of hormone use.** NHANES records use at the interview. Many
          women stopped after July 2002, and the 2001-2002 interviews run past it. The
          comparison is "users at the interview", not "15 years of therapy".
        - **Mixed therapies.** 38.5% of the users took a progestin; the rest took
          estrogen alone. The trials tested each regimen separately (the estrogen-
          alone trial in women without a uterus) and neither lowered deaths.
        - **The negative control is not perfect.** In the WHI, estrogen plus
          progestin raised breast cancer and stroke and lowered colorectal cancer and
          hip fractures (Rossouw et al. 2002), so "other causes" are not entirely
          untouched by hormones. Those effects are small next to a 37% reduction, and
          the trials found no net effect on other or total deaths.
        - **The graph is a sketch.** Nine covariates are one node, and the cause of
          death comes from death certificates. The conclusion needs only the
          qualitative claim: something unrecorded drives both hormone use and
          survival.
    """),

    md("""
        ## 7. Take-home

        - **Users were not like non-users.** Women taking hormones were better
          educated, better off, healthier, and long-term users. Comparing them with
          never-users answered "who takes hormones?", not "what do hormones do?".
        - **A negative control exposes hidden confounding.** Adjusted for everything
          recorded, users still died 37% less often of causes that, in the trials,
          hormones did not affect. If hormones indeed leave those causes alone, the
          data reject the graph without a hidden cause; with one, pgmpy finds the
          effect not identified: no adjustment fixes it.
        - **Randomization and the new-user design answer the question.** Graph
          surgery removes the hidden back door: in the WHI, estrogen plus progestin
          raised CHD (HR 1.29; 1.24 final), most clearly in the first years. The
          nurses' data, analysed from the start of therapy like a trial, agree far
          better (0.96 overall, 1.42 in the first two years) than the prevalent-user
          comparison did (0.39-0.68).

        **Sources.** F. Grodstein et al., *Postmenopausal estrogen and progestin use
        and the risk of cardiovascular disease*, NEJM 335, 1996, and *Postmenopausal
        hormone therapy and mortality*, NEJM 336, 1997; Writing Group for the WHI
        Investigators (J. E. Rossouw et al.), *Risks and benefits of estrogen plus
        progestin in healthy postmenopausal women*, JAMA 288, 2002 (Tables 2 and 4);
        J. E. Manson et al., *Estrogen plus progestin and the risk of coronary heart
        disease*, NEJM 349, 2003; G. L. Anderson et al. (WHI), *Effects of conjugated
        equine estrogen in postmenopausal women with hysterectomy*, JAMA 291, 2004;
        J. E. Rossouw et al., *Postmenopausal hormone therapy and risk of
        cardiovascular disease by age and years since menopause*, JAMA 297, 2007;
        J. E. Manson et al., *Menopausal hormone therapy and long-term all-cause and
        cause-specific mortality*, JAMA 318, 2017; M. A. Hernán et al.,
        *Observational studies analyzed like randomized experiments: an application
        to postmenopausal hormone therapy and coronary heart disease*, Epidemiology
        19, 2008, and F. Grodstein, J. E. Manson and M. J. Stampfer, *Hormone therapy
        and coronary heart disease: the role of time since menopause and age at
        hormone initiation*, J. Womens Health 15, 2006 (as reported there); W. A. Ray, *Evaluating medication effects outside of clinical
        trials: new-user designs*, AJE 158, 2003; K. A. Matthews et al., *Prior to
        use of estrogen replacement therapy, are users healthier than nonusers?*,
        AJE 143, 1996; D. B. Petitti, J. A. Perlman and S. Sidney, *Noncontraceptive
        estrogens and mortality*, Obstet. Gynecol. 70, 1987; G. Zou, *A modified
        Poisson regression approach to prospective studies with binary data*, AJE
        159, 2004. Data: National Center for Health Statistics, NHANES 1999-2002 and
        the public-use Linked Mortality Files (deaths to 2019), see
        `../data/hormone_therapy.py`.
    """),
]
