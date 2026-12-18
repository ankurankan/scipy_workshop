"""Appendix 04: the birth-weight paradox (Example 3 of the slides, the collider).

Conditioning on a common effect (low birth weight) makes smoking look
protective. Data: NCHS 1991 linked births (data/birthweight_1991.csv,
data/birth_defects_1991.csv).
"""
from _cells import code, md

TITLE = "Does Smoking Protect Low-Birth-Weight Babies?"
ABOUT = """
Among low-birth-weight babies, those of mothers who smoked die *less* often in
their first year. Using three million US births from 1991, this notebook shows
why: low birth weight is a common effect (a collider) of smoking and of other,
deadlier causes, and comparing babies within it opens a non-causal path. With
pgmpy we draw the causal graph, check which paths conditioning opens, decide
which effects the data can identify, and look at one of the other causes, birth
defects, in the data.
"""

CELLS = [
    md("""
        ## 1. The question

        Babies of mothers who smoke during pregnancy are born lighter, and babies of
        low birth weight (under 2,500 g) are far more likely to die in their first
        year. Yet among low-weight babies, those of smokers die *less* often than
        those of non-smokers. This "birth-weight paradox" has been known since the
        1960s; Yerushalmy (*AJE* 1971) used it to question whether smoking itself
        harms babies.

        The question: **does maternal smoking protect low-weight babies?** It matters
        beyond smoking. Comparing infant deaths within birth-weight groups is a
        common way to make populations "comparable", and more generally low-weight
        babies die less often in the groups where low weight is most common
        (Hernández-Díaz, Schisterman and Hernán, *AJE* 2006).

        A predictive analysis compares like with like: it models death on smoking
        among the low-weight babies only. Its coefficient says smoking lowers the
        risk. Read as a recipe for action: smoking protects small babies, so for a
        pregnancy at risk of a small baby, quitting would do harm. This notebook shows
        why that reading is wrong, and what the data can and cannot say about the
        effect of smoking.
    """),
    code('''
        import matplotlib.pyplot as plt
        import pandas as pd
        import statsmodels.formula.api as smf
        from pgmpy.base import DAG
        from pgmpy.identification import ID, Adjustment
        from pgmpy.inference import CausalInference
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.parameter_estimator import DiscreteMLE
    '''),

    md("""
        ## 2. The data

        **Source.** The US National Center for Health Statistics (NCHS) links every
        birth certificate to the death certificate of an infant who dies before its
        first birthday. We use the 1991 birth cohort (the "denominator-plus" file as
        distributed by NBER), the file Hernández-Díaz et al. (2006) analysed.

        **How it was collected.** The birth certificate is filled in at birth. The
        version used in 1991 (the 1989 revision of the US standard certificate)
        records the birth weight, whether the mother used tobacco during pregnancy,
        and check boxes for congenital anomalies. Smoking is self-reported and
        probably under-reported, and some states did not record it at all. Nobody
        assigned smoking: these are observational data.

        **What is in it.** `../data/birthweight_1991.csv` holds the births with both
        smoking and birth weight recorded, as counts (`n`) by `smoker`, `low_weight`
        (< 2,500 g) and `died` (in the first year). `../data/birthweight_1991.py`
        builds it from the NBER file.
    """),
    code('''
        b = pd.read_csv("../data/birthweight_1991.csv")
        print(b.to_string(index=False))

        total = b.n.sum()
        print(f"\\nbirths: {total:,}")
        print(f"mothers who smoked: {b.n[b.smoker == 1].sum() / total:.1%}")
        print(f"low birth weight:   {b.n[b.low_weight == 1].sum() / total:.1%}")
        print(f"infant deaths:      {b.n[b.died == 1].sum():,} "
              f"({1000 * b.n[b.died == 1].sum() / total:.1f} per 1000)")
    '''),

    md("""
        ## 3. The naive analysis: compare like with like

        Eight rows describe 3,001,621 births: 17.7% of the mothers smoked, 7.3% of the
        babies weighed under 2,500 g, and 25,364 died in their first year (8.5 per
        1000).

        Smokers' babies are more often small, and small babies are the ones at risk.
        So the predictive analyst compares only the low-weight babies, with a linear
        probability model (weighted least squares on the counts): the intercept is
        the death rate of non-smokers' babies, the coefficient the difference for
        smokers'. Then the same comparison in every weight group, as deaths per 1000
        and the relative risk (RR, smokers' rate divided by non-smokers').
    """),
    code('''
        low = b[b.low_weight == 1]  # condition on weight
        fit = smf.wls("died ~ smoker", data=low, weights=low.n).fit()
        print((1000 * fit.params).round(1).to_string())
    '''),
    code('''
        def deaths_per_1000(rows):
            """Infant deaths per 1000 births, non-smokers (0) and smokers (1)."""
            return rows.groupby("smoker").apply(
                lambda g: 1000 * g.n[g.died == 1].sum() / g.n.sum(), include_groups=False)

        groups = {"all babies": b, "normal weight": b[b.low_weight == 0], "low weight": low}
        rates = pd.DataFrame({name: deaths_per_1000(rows) for name, rows in groups.items()}).T
        rates.columns = ["non-smokers", "smokers"]
        rates["RR"] = rates.smokers / rates["non-smokers"]
        print(rates.round({"non-smokers": 1, "smokers": 1, "RR": 2}).to_string())
    '''),
    code('''
        fig, ax = plt.subplots(figsize=(6, 2.2))
        ax.axvline(1, color="0.6", lw=1)
        ax.scatter(rates.RR, rates.index, s=60, color="#257de0", zorder=3)
        for name, rr in rates.RR.items():
            ax.annotate(f"{rr:.2f}", (rr, name), xytext=(0, 8), textcoords="offset points",
                        ha="center", color="0.2")
        ax.set_xlim(0.5, 2.1)
        ax.set_ylim(-0.6, 2.6)
        ax.set_xlabel("infant deaths, smokers' babies ÷ non-smokers' (1 = no difference)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    '''),
    md("""
        Among low-weight babies, smokers' infants die 14.7 fewer times per 1000:
        60.1 vs 74.9 per 1000, RR 0.80 (Hernández-Díaz et al. report 0.79 on the same
        file). In the other groups the comparison goes the other way: across all
        babies, 11.9 vs 7.7 per 1000 (RR 1.54), and among normal-weight babies RR
        1.80.

        The model is right as a *prediction*: among these low-weight babies, smokers'
        babies did die less often. It answers a seeing question ("which small babies
        died?"), and the recipe reads it as a doing question ("what does smoking do
        to a small baby?"). Whether that reading is allowed depends on how the data
        were generated, which a causal graph makes explicit.
    """),

    md("""
        ## 4. A causal graph for birth weight

        * **Smoking → LowWeight**: smoking restricts fetal growth.
        * **LowWeight → Death** and **Smoking → Death**: small babies are more
          fragile, and smoking may also harm the baby in other ways.
        * **OtherCauses → LowWeight** and **OtherCauses → Death**: a baby can be
          small for reasons other than smoking, such as birth defects, infections,
          malnutrition or problems of the placenta, and many of these are far more
          often fatal. Most are not in our data, so `other_causes` is *latent*.

        The graph is deliberately simple. It leaves out real **confounders** of
        smoking and death, such as the mother's socioeconomic status (SES), age,
        alcohol or drug use and prenatal care, which would add back-door paths like
        Smoking ← SES → Death. Everything below holds for this graph only.

        A small helper draws a graph: dashed for latent, shaded for the variables a
        comparison conditions on. The node names follow the data columns.
    """),
    code('''
        POS = {"smoker": (0, 0), "low_weight": (2.4, 1.3), "died": (4.8, 0),
               "defect": (1.0, 2.8), "other_causes": (3.8, 2.8)}

        def draw(graph, conditioned=(), title=""):
            fig, ax = plt.subplots(figsize=(6, 2.6))
            box = {v: ax.text(*POS[v], v, ha="center", va="center", bbox=dict(
                       boxstyle="round", fc="0.85" if v in conditioned else "white",
                       ec="0.2", ls="--" if v in graph.latents else "-")) for v in graph}
            for u, v in graph.edges():
                ax.annotate("", POS[v], POS[u], arrowprops=dict(
                    arrowstyle="-|>", color="0.25", ls="--" if u in graph.latents else "-",
                    patchA=box[u].get_bbox_patch(), patchB=box[v].get_bbox_patch(),
                    connectionstyle=f"arc3,rad={-0.3 if v == 'died' and u != 'smoker' else 0}"))
            ax.set(xlim=(-0.8, 5.6), ylim=(-0.5, 3.3), title=title)
            ax.axis("off")
    '''),
    code('''
        edges = [("smoker", "low_weight"), ("smoker", "died"), ("low_weight", "died"),
                 ("other_causes", "low_weight"), ("other_causes", "died")]
        bw_graph = DAG(edges, latents={"other_causes"},
                       roles={"exposures": "smoker", "outcomes": "died"})
        draw(bw_graph, conditioned=["low_weight"],
             title="shaded: the naive analysis conditions on low_weight")
    '''),

    md("""
        ## 5. Low weight is a collider

        On the path Smoking → LowWeight ← OtherCauses, LowWeight is a **collider**:
        two arrows point into it. A collider valve is shut on its own, so smoking and
        the other causes are independent in the graph. Conditioning on the collider
        opens it: among small babies, a non-smoker's baby needs another reason to be
        small, so it more likely has one of the other causes ("explaining away").

        What does that do to the low-weight comparison? Suppose smoking had **no**
        effect on death except through birth weight: delete the arrow Smoking →
        Death. Conditioning on LowWeight shuts the causal chain Smoking → LowWeight →
        Death but opens Smoking → LowWeight ← OtherCauses → Death. Compare with a
        world without other causes.

        `is_dconnected` checks whether some path is open.
    """),
    code('''
        for given in [[], ["low_weight"]]:
            open_ = bw_graph.is_dconnected("smoker", "other_causes", observed=given)
            print(f"smoker - other_causes | {given}: d-connected = {open_}")

        no_direct = DAG(edges[:1] + edges[2:], latents={"other_causes"})  # no smoker -> died
        no_others = DAG([("smoker", "low_weight"), ("low_weight", "died")])
        for name, g in [("no direct effect", no_direct),
                        ("no direct effect, no other causes", no_others)]:
            print(f"{name}: smoker - died | low_weight d-connected = "
                  f"{g.is_dconnected('smoker', 'died', observed=['low_weight'])}")
    '''),

    md("""
        With other causes in the graph, smoking and death can be associated among
        low-weight babies even if smoking had no direct effect at all. The graph says
        only that the collider path is open; the sign and size of the association it
        carries depend on the other causes, which are not recorded. If they make a
        baby both smaller and more likely to die, as birth defects do (section 7),
        the path pulls the other way: smokers' small babies have fewer of the deadlier
        other causes. The low-weight comparison mixes any direct effect with this
        path, so its sign cannot tell us whether smoking harms.

        ## 6. The total effect needs no adjustment (in this graph)

        The question a mother or a public-health agency asks is the **total effect**:
        what happens to infant deaths if mothers do or do not smoke,
        $P(\\text{died} \\mid do(\\text{smoker}))$, by any route, including through
        birth weight. In this graph no arrow points into smoking, so there is no
        **back door** to block: the empty set is an **adjustment set**, and doing
        equals seeing. pgmpy's `Adjustment` and the ID algorithm check this from the
        graph alone.

        To compute the effect, fit a `DiscreteBayesianNetwork` on the three recorded
        variables (`sample_weight` makes each row of counts count `n` times) and ask
        `CausalInference` the do-query. The hidden other causes do not matter for this
        query: they confound weight and death, not smoking and death.
    """),
    code('''
        identified, found = Adjustment().identify(bw_graph)
        print("adjustment set:", identified.get_role("adjustment"))
        print("ID:", ID().identify(bw_graph).to_latex())

        network = DiscreteBayesianNetwork(edges[:3])  # the recorded variables only
        network.fit(b[["smoker", "low_weight", "died"]], estimator=DiscreteMLE(),
                    sample_weight=b.n)
        doing = CausalInference(network)
        p = {s: 1000 * doing.query(["died"], do={"smoker": s}, show_progress=False)
             .get_value(died=1) for s in [0, 1]}
        print(f"\\nper 1000: do(smoker = 0) {p[0]:.1f}, do(smoker = 1) {p[1]:.1f}, "
              f"RR {p[1] / p[0]:.2f}")
    '''),
    md("""
        The adjustment set is empty. The ID formula sums over birth weight,
        $\\sum_{l} P(l \\mid s)\\,P(d \\mid l, s)$, which is just $P(d \\mid s)$: the
        comparison over **all** babies, not within a weight group. Adjusting for
        LowWeight would remove the part of the effect that runs through weight *and*
        open the collider path.

        If every mother smoked, 11.9 babies per 1000 would die in their first year;
        if none did, 7.7: RR 1.54, the all-babies comparison of section 3. Under this
        graph, smoking raises infant deaths by about half. With SES and the other
        confounders in the graph, this comparison would need adjustment for them, and
        the number would change.
    """),

    md("""
        ## 7. One of the other causes, recorded: birth defects

        Birth defects are one of the other causes, and the certificate records them.
        `../data/birth_defects_1991.csv` holds the births with smoking, weight and all
        22 anomaly check boxes recorded, as counts by `smoker`, `low_weight`, `defect`
        (any box ticked) and `died`; `../data/birth_defects_1991.py` builds it from the
        same NCHS file. If low weight is a collider of smoking and defects, the two
        should be associated differently among low-weight babies than among all
        babies.

        **How `died` was made.** The birth certificate has no death field. NCHS links
        the death certificate of every infant who dies before its first birthday to
        its birth certificate, and the linked file carries the age at death, `aged`,
        only for those births. So `died = 1` where `aged` is present and 0 otherwise,
        the same rule as in `birthweight_1991.csv` (section 2). The defect file keeps
        fewer births (those with all 22 anomaly boxes recorded), so its death counts
        are a subset of section 2's.
    """),
    code('''
        bd = pd.read_csv("../data/birth_defects_1991.csv")
        print(f"infant deaths in the defect file: {bd.n[bd.died == 1].sum():,}")

        def defects_per_1000(rows):
            return rows.groupby("smoker").apply(
                lambda g: 1000 * g.n[g.defect == 1].sum() / g.n.sum(), include_groups=False)

        defects = pd.DataFrame({"all babies": defects_per_1000(bd),
                                "low weight": defects_per_1000(bd[bd.low_weight == 1])}).T
        defects.columns = ["non-smokers", "smokers"]
        defects["ratio"] = defects.smokers / defects["non-smokers"]
        print(f"births: {bd.n.sum():,}")
        print(defects.round({"non-smokers": 1, "smokers": 1, "ratio": 2}).to_string())
    '''),
    code('''
        fig, ax = plt.subplots(figsize=(5, 3))
        for i, (who, color) in enumerate([("non-smokers", "#257de0"), ("smokers", "#f47230")]):
            x = [j + (i - 0.5) * 0.36 for j in range(len(defects))]
            bars = ax.bar(x, defects[who], width=0.34, color=color, label=who)
            ax.bar_label(bars, fmt="%.1f", padding=2, color="0.2")
        ax.set_xticks(range(len(defects)), defects.index)
        ax.set_ylabel("births with a defect, per 1000")
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    '''),

    md("""
        Across all 2,870,468 births, smokers' babies have slightly *more* defects:
        20.6 vs 18.2 per 1000, ratio 1.13. Maternal smoking is linked to several
        specific defects, such as orofacial clefts, clubfoot and gastroschisis
        (Hackshaw, Rodeck and Boniface, *Hum. Reprod. Update* 2011), so the refined
        graph gets an arrow Smoking → Defect. Among low-weight babies the association
        reverses: 44.5 vs 48.0 per 1000, ratio 0.93. Conditioning on the collider
        added a negative association strong enough to flip the weak positive one: a
        non-smoker's small baby more likely has a defect.

        ## 8. Does comparing within defect groups remove the bias?

        Defect is not a collider on Smoking → LowWeight ← Defect → Death, so comparing
        smokers' and non-smokers' low-weight babies **within** defect groups blocks
        that path. Then standardize: average the defect-specific death rates over the
        defect mix of all low-weight babies, for smokers and non-smokers alike.

        The defect file's `died` column (built from the linked death records, as
        explained in section 7) gives the death counts within each smoking × defect
        group of low-weight babies.
    """),
    code('''
        lw = (bd[bd.low_weight == 1].assign(deaths=lambda d: d.n * d.died)
              .groupby(["smoker", "defect"])[["deaths", "n"]].sum()
              .rename(columns={"deaths": "died"}).reset_index())  # low-weight babies
        lw["per_1000"] = 1000 * lw.died / lw.n
        print(lw[["smoker", "defect", "n", "died", "per_1000"]].round(1).to_string(index=False))

        by_defect = lw.groupby("defect")[["died", "n"]].sum()
        mix = by_defect.n / by_defect.n.sum()  # defect mix of all low-weight babies
        print(f"\\nlow-weight babies with a defect: {1000 * mix[1]:.1f} per 1000")
        print("deaths per 1000, without and with a defect:",
              (1000 * by_defect.died / by_defect.n).round(1).tolist())
    '''),
    code('''
        rate = lw.set_index(["smoker", "defect"]).per_1000.unstack()  # rows: smoker
        crude = 1000 * lw.groupby("smoker").died.sum() / lw.groupby("smoker").n.sum()
        standardized = rate @ mix  # sum over defect groups: P(defect) x rate
        for name, r in [("crude", crude), ("standardized for defect", standardized)]:
            print(f"{name:24s} non-smokers {r[0]:.1f}, smokers {r[1]:.1f} per 1000, "
                  f"RR {r[1] / r[0]:.2f}, gap {r[0] - r[1]:.1f}")
        within = rate.loc[1] / rate.loc[0]  # smokers / non-smokers, per defect group
        print(f"RR without a defect {within[0]:.2f}, with a defect {within[1]:.2f}")
    '''),
    md("""
        Defects are deadly: low-weight babies with one die 284.0 per 1000, without
        one 59.7. Yet within both defect groups smokers' babies still die less often
        (RR 0.80 without a defect, 0.83 with one). Standardized for defects, the
        comparison is 59.7 vs 74.3 per 1000 (RR 0.80) instead of the crude 59.2 vs
        74.6 (RR 0.79): the gap shrinks only from 15.4 to 14.6 per 1000. Defects
        explain a sliver of the paradox, because only 47.0 in 1000 low-weight babies
        have one, and that share differs little between smokers and non-smokers.

        The graph says the same: with Defect recorded and conditioned on, the path
        through the unrecorded other causes stays open (again assuming no direct
        effect of smoking).
    """),
    code('''
        edges_d = edges + [("smoker", "defect"), ("defect", "low_weight"), ("defect", "died")]
        defect_graph = DAG(edges_d, latents={"other_causes"})
        draw(defect_graph, conditioned=["low_weight", "defect"],
             title="shaded: compare within weight and defect groups")
        no_direct_d = DAG([e for e in edges_d if e != ("smoker", "died")], latents={"other_causes"})
        print("no direct effect: smoker - died | low_weight, defect d-connected =",
              no_direct_d.is_dconnected("smoker", "died", observed=["low_weight", "defect"]))
    '''),

    md("""
        ## 9. The direct effect: is it identified?

        A sharper question: does smoking harm babies **other than through birth
        weight**? One version is the *controlled direct effect*: fix every baby's
        weight by intervention and compare smoking with not smoking,
        $P(\\text{died} \\mid do(\\text{smoker}), do(\\text{low\\_weight}))$.
        Conditioning on low weight estimates $P(\\text{died} \\mid \\text{smoker},
        \\text{low\\_weight})$ instead.

        The ID algorithm decides whether the recorded variables can give the first,
        with both variables as exposures. It works on the latent projection of the
        graph, where `other_causes` becomes a bidirected edge (`<>`, a hidden common
        cause). We run it on four versions of the graph. Then we ask the network of
        section 6, which has no other causes, the same do-query.
    """),
    code('''
        print("projection:", sorted(bw_graph.to_admg().get_edges(data=True)))
        joint = {"exposures": ["smoker", "low_weight"], "outcomes": "died"}
        hidden = {"other_causes"}
        graphs = {"other causes hidden": DAG(edges, latents=hidden, roles=joint),
                  "defects recorded, rest hidden": DAG(edges_d, latents=hidden, roles=joint),
                  "no other causes": DAG(edges[:3], roles=joint),
                  "all other causes recorded": DAG(edges, roles=joint)}
        for name, g in graphs.items():
            formula = ID().identify(g)
            print(f"{name:30s}", formula if formula is False else formula.to_latex())
        for s in [0, 1]:
            q = doing.query(["died"], do={"smoker": s, "low_weight": 1},
                            show_progress=False).get_value(died=1)
            print(f"P(died | do(smoker = {s}, low_weight = 1)) = {1000 * q:.1f} per 1000")
    '''),
    md("""
        With the other causes hidden, the direct effect is **not identified**: no
        formula over the recorded variables gives it, however many births we have.
        Recording defects does not change that, since the remaining other causes
        still confound weight and death. Conditioning on weight, $P(\\text{died}
        \\mid \\text{low\\_weight}, \\text{smoker})$, is the right formula only in a
        graph without hidden common causes of weight and death; if all the other
        causes were recorded, the formula would average over them instead.

        The network without other causes still answers: 74.9 vs 60.1 per 1000,
        exactly the naive low-weight rates of section 3. A do-query is only as good as
        the graph behind it. The graph with hidden causes says that conditioning on
        weight *can* induce a non-causal association; it does not say how large it
        is, or even its sign. So these data cannot say how much of the low-weight RR
        of 0.80 is bias and how much a direct effect. What remains is to bound the
        direct effect, or to ask how strong the hidden causes would have to be to
        produce the paradox. Wilcox
        (*AJE* 2006, an invited commentary on Hernández-Díaz et al.) goes further and
        questions whether birth weight itself causes infant death; if it does not,
        "fixing weight" is not a meaningful intervention.
    """),

    md("""
        ## Take-home

        * The low-weight comparison (RR 0.80) is no evidence that smoking protects
          small babies. Low birth weight is a common effect (a **collider**) of
          smoking and of other, deadlier causes; comparing within it opens the path
          Smoking → LowWeight ← OtherCauses → Death. The graph says this path *can*
          make smoking look protective; how much of the 0.80 it explains depends on
          the hidden causes, which these data do not record.
        * "Compare like with like" is not always safe: here conditioning *opens* a
          biasing path. The causal graph, not the data, decides what to condition
          on. In this graph the total effect needs no adjustment: RR 1.54, smoking
          harms.
        * Some questions these data cannot answer: with hidden common causes of
          weight and death, the direct effect of smoking is not identified, and
          recording one of those causes (defects) shuts only a sliver of the path.
    """),
]
