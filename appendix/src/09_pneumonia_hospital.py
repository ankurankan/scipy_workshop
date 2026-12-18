"""Appendix 09: does a pneumonia model transfer to a new hospital? (Zech et al. 2018).

The long version of the cut slide "Example 9: Does a Pneumonia Model Transfer to
a New Hospital?" (sections/cut_for_length.tex). Prediction outside the training
distribution: real label rates from the public NIH and Indiana label files, the
published Mount Sinai rate, SIMULATED X-ray features (lung findings and site
markers), a pooled logistic regression, the causal graph, d-separation of the
hospital path, what the pooled AUC measures, evaluation within each hospital and
at a new one, a lungs-only model, and an invariance check with a pgmpy CI test.
"""
from _cells import code, md

TITLE = "Does a Pneumonia Model Transfer to a New Hospital?"
ABOUT = """
A model trained on chest X-rays from two hospitals scored AUC 0.93 on held-out
X-rays pooled from both, but 0.82 at a third hospital, and only 0.73 and 0.81
inside each of the two it was trained on (Zech et al., *PLOS Medicine* 2018).
This notebook rebuilds that pattern with **simulated** X-ray features, calibrated
to the paper and to the real label files of two public X-ray collections. A
causal graph and pgmpy's d-separation show why the pooled score measured a
shortcut through the hospital, and which score a new hospital should expect.
"""

CELLS = [
    md("""
        ## 1. The question

        A hospital is offered a model that reads chest X-rays and flags pneumonia.
        It was trained on X-rays from two other hospital systems, the NIH Clinical
        Center (**NIH**) and Mount Sinai (**MSH**), and on held-out X-rays from
        those two it scored an AUC of **0.931**. (The AUC is the probability that a
        randomly chosen X-ray with pneumonia gets a higher score than a randomly
        chosen one without, with a tie counting as half: 0.5 is guessing, 1 is
        perfect.) Should the hospital
        deploy it, and what performance should it expect?

        Zech et al. (*PLOS Medicine* 2018) asked exactly this. They assembled
        158,323 frontal chest X-rays from three hospital systems, trained a
        convolutional neural network (CNN) on those from NIH and MSH, and tested it
        at the third, Indiana University (**IU**), where it scored **0.815**. The
        obvious reading is that the model fails at a new hospital. The paper found
        something else: inside either training hospital, the same model scored
        only **0.733** (NIH) and **0.805** (MSH). It was no worse at the new
        hospital than at home; the 0.931 was the odd number out.

        The question for this notebook is what the pooled score measured, and why
        a causal graph predicts which score carries over to a new hospital.
    """),

    md("""
        ## 2. The data

        ### 2.1 What is public

        The X-rays of two of the three systems are public, with their labels:

        * **NIH ChestX-ray14** (Wang et al., CVPR 2017): 112,120 frontal X-rays
          of 30,805 patients, with 14 finding labels text-mined from the reports.
          The label file `Data_Entry_2017_v2020.csv` is open ("the usage of the
          data set is unrestricted", with attribution).
        * **Indiana University chest X-ray collection** on Open-i (Demner-Fushman
          et al., *JAMIA* 2016): 3,955 reports with 7,470 X-rays (frontal and
          lateral), coded by curators with MeSH terms (CC BY-NC-ND 4.0).

        Mount Sinai's 42,396 X-rays are private, and images and CNNs are beyond
        this notebook in any case. What the public files can give is real
        **label rates**. `../data/pneumonia_sites.py` counts, per site, the X-rays
        labelled pneumonia and, as one lung finding, those labelled infiltration
        (NIH per image, IU per report). The Mount Sinai row is the published one
        (Zech et al., Table 1).
    """),
    code('''
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score

        from pgmpy.base import DAG
        from pgmpy.ci_tests import Pearsonr

        RED, GREEN = "#C82828", "#148C3C"  # the workshop's colours: the shortcut, the lungs

        sites = pd.read_csv("../data/pneumonia_sites.csv")
        real = sites.pivot_table(index=["site", "unit"], columns="pneumonia", values="n", aggfunc="sum")
        real = pd.DataFrame({"xrays": real.sum(axis=1), "pneumonia": real[1]})
        real.loc[("MSH", "image (published)"), :] = [42396, 14515]
        real["rate (%)"] = (100 * real.pneumonia / real.xrays).round(2)
        print(real.astype({"xrays": int, "pneumonia": int}).to_string())
    '''),
    code('''
        counts = sites.assign(with_finding=sites.n * sites.infiltration)
        counts = counts.groupby(["site", "pneumonia"])[["with_finding", "n"]].sum()
        share = (100 * counts.with_finding / counts.n).unstack().round(1)
        print("labelled infiltration (%), by pneumonia label:")
        print(share.rename(columns={0: "no pneumonia", 1: "pneumonia"}).to_string())
    '''),
    md("""
        Pneumonia labels are rare at NIH (1.28%) and Indiana (1.06%), and common
        at Mount Sinai (34.24%), a 27-fold difference between the two training
        hospitals. (Zech et al. report 1,353 NIH cases, 1.2%; the current public
        file has 1,431. For Indiana they report 39 of 3,807 frontal X-rays, 1.0%.)

        The second table is a warning about labels. NIH's text mining marks
        infiltration on 42.3% of the X-rays labelled pneumonia, Indiana's curators
        on 11.9% of the reports. The lungs need not differ: the two sites name
        findings with different vocabularies (NIH's 14 labels have no "opacity";
        MeSH does). Who labelled the X-ray is part of what "the hospital" means,
        and it is one reason a label rate differs between hospitals.

        ### 2.2 The simulated X-rays

        Everything from here on uses **simulated** data: `../data/pneumonia_sim.csv`,
        written by `../data/pneumonia_sim.py` (numpy, seed 2018). Each X-ray is
        reduced to four numbers that a model could read from it:

        * **lung findings**: `opacity`, a lung-opacity score, higher with
          pneumonia; `infiltration` (0/1), present in 42.3% of X-rays with
          pneumonia and 17.4% of the others, NIH's real label rates;
        * **site markers**: `token`, the style of the laterality token (the "L"
          or "R" burned into the image), and `contrast`, the image processing.
          They depend on the hospital only.

        Pneumonia occurs at the real NIH and IU rates and the published MSH rate.
        The sizes follow the paper: a third of each training hospital's X-rays
        (37,373 NIH, 14,132 MSH) and all 3,807 of Indiana's. The strength of the
        lung findings and the spread of the markers were set by hand so that the
        paper's headline numbers come out roughly right. The simulation
        therefore *assumes* the mechanism the paper suspected; it shows how the
        mechanism produces the pattern, not that it did.
    """),
    code('''
        sim = pd.read_csv("../data/pneumonia_sim.csv")
        LUNGS, MARKERS = ["opacity", "infiltration"], ["token", "contrast"]
        print(sim.head(3).to_string(index=False))
        print(sim.groupby("site", sort=False).agg(xrays=("pneumonia", "size"),
              pneumonia=("pneumonia", "sum"), rate=("pneumonia", "mean")).round(4).to_string())
        print("\\nmean of each feature, by hospital and pneumonia label:")
        means = sim.groupby(["site", "pneumonia"])[LUNGS + MARKERS].mean()
        means = means.reindex(["NIH", "MSH", "IU"], level=0)
        print((means.round(2) + 0.0).to_string())  # + 0.0 turns -0.00 into 0.00
    '''),
    md("""
        The last table shows the design. The lung findings differ between X-rays
        with and without pneumonia, and not between hospitals; the markers differ
        between hospitals, and not with pneumonia.

        ## 3. The predictive analysis

        Train a pneumonia classifier on half of the NIH and MSH X-rays, pooled, and
        test it on the other half, as a developer with data from two hospitals
        would. A logistic regression on the four features stands in for the CNN.
        Indiana is kept out entirely: it plays the new hospital.
    """),
    code('''
        pooled = sim[sim.site != "IU"]
        train = pooled.sample(frac=0.5, random_state=0)
        test = pd.concat([pooled.drop(train.index), sim[sim.site == "IU"]])
        model = LogisticRegression().fit(train[LUNGS + MARKERS], train.pneumonia)
        test["risk"] = model.predict_proba(test[LUNGS + MARKERS])[:, 1]

        held_out = test[test.site != "IU"]
        print(f"trained on {len(train):,} X-rays ({train.pneumonia.sum():,} with pneumonia)")
        print("coefficients:", {f: round(float(c), 2) for f, c in zip(LUNGS + MARKERS, model.coef_[0])})
        print(f"AUC on {len(held_out):,} held-out NIH and MSH X-rays: "
              f"{roc_auc_score(held_out.pneumonia, held_out.risk):.3f}")
    '''),
    md("""
        The held-out AUC is 0.926, close to the paper's 0.931. By the usual
        standard of machine learning (an independent test set from the same
        source), the model is ready.

        Look at the coefficients, though. The laterality token, which has nothing
        to do with the lungs, gets a coefficient of 1.46, larger than the opacity
        score's 1.00: the model leans on the style of a letter in the corner of the
        image. Why would that help predict pneumonia, and will it help at a new
        hospital? A causal graph answers both.

        ## 4. The causal analysis

        ### 4.1 The causal graph

        Four variables, one per row of the data-generating story:

        * **Hospital**: NIH or MSH in the training data, IU at deployment;
        * **Pneumonia**: the label;
        * **Lung findings**: what pneumonia does to the image (`opacity`,
          `infiltration`);
        * **Site markers**: what the hospital does to the image (`token`,
          `contrast`): its equipment, its processing, its laterality tokens.

        The arrows. Hospitals differ in who they X-ray and how they label, so
        **Hospital → Pneumonia**. Each hospital's equipment leaves its marks, so
        **Hospital → Site markers**. Pneumonia changes the lungs, so
        **Pneumonia → Lung findings**. The slide version of this example (cut from
        the workshop) draws the two kinds of feature as a single node, *X-ray*;
        here we split it because the model reads both.
        There is no arrow between the markers and the lungs, and none from the
        hospital into the lungs: this graph, and the simulation, assume that
        pneumonia looks the same in every hospital.
    """),
    code('''
        world = DAG([("Hospital", "Pneumonia"), ("Hospital", "Site markers"),
                     ("Pneumonia", "Lung findings")])

        pos = {"Hospital": (0, 1.2), "Pneumonia": (0, 0), "Site markers": (2.6, 1.2), "Lung findings": (2.6, 0)}
        fig, ax = plt.subplots(figsize=(5, 2.2))
        box = {v: ax.text(*xy, v, ha="center", va="center", bbox=dict(boxstyle="round", fc="white", ec="grey"))
               for v, xy in pos.items()}
        for u, v in world.edges():  # red: through the hospital; green: the lungs
            ax.annotate("", xy=pos[v], xytext=pos[u], arrowprops=dict(
                arrowstyle="-|>", lw=1.5, color=GREEN if u == "Pneumonia" else RED, shrinkA=3, shrinkB=3,
                patchA=box[u].get_bbox_patch(), patchB=box[v].get_bbox_patch()))
        ax.set_xlim(-0.8, 3.5); ax.set_ylim(-0.4, 1.6); ax.axis("off")
        print("figure: the causal graph")
    '''),

    md("""
        ### 4.2 d-separation: when do the markers carry information?

        The site markers have no arrow to pneumonia, yet the model uses them. The
        graph says why: the path **Site markers ← Hospital → Pneumonia** is a fork
        through the hospital. A fork is open unless we condition on its middle,
        so in data that mix hospitals the markers are associated with pneumonia
        (**d-connected**). Fix the hospital, as happens when the model is used
        inside one hospital, and the path is blocked (**d-separated**). Reading
        the lungs as well does not block it. pgmpy's `is_dconnected` checks each
        case from the graph alone:
    """),
    code('''
        for given in [[], ["Hospital"], ["Lung findings"]]:
            print(f"Site markers, Pneumonia: d-connected given {given}: "
                  f"{world.is_dconnected('Site markers', 'Pneumonia', observed=given)}")
        print("Lung findings, Pneumonia: d-connected given ['Hospital']:",
              world.is_dconnected("Lung findings", "Pneumonia", observed=["Hospital"]))
    '''),
    md("""
        So the markers predict pneumonia in pooled data and are useless within a
        hospital, while the lung findings predict it in both. How much do the
        markers carry in the pooled test set? Three numbers: the AUC of a
        "model" that ignores the image and ranks each X-ray by its hospital's
        training rate of pneumonia (the paper's trivial model); how often a
        classifier reads the hospital off the markers; and the AUC of a pneumonia
        model that sees only the markers, pooled and within each hospital.
    """),
    code('''
        hospital_rate = held_out.site.map(train.groupby("site").pneumonia.mean())
        print("AUC of the hospital's pneumonia rate alone:",
              round(roc_auc_score(held_out.pneumonia, hospital_rate), 3))
        case = hospital_rate[held_out.pneumonia == 1].to_numpy()
        other = hospital_rate[held_out.pneumonia == 0].to_numpy()
        higher = np.mean([(c > other).mean() for c in case])  # share of (case, non-case) pairs
        tied = np.mean([(c == other).mean() for c in case])
        print(f"  case ranked higher in {higher:.1%} of the pairs, tied in {tied:.1%}: "
              f"{higher:.3f} + {tied:.3f} / 2 = {higher + tied / 2:.3f}")

        which = LogisticRegression().fit(train[MARKERS], train.site)
        right = (which.predict(held_out[MARKERS]) == held_out.site).groupby(held_out.site, sort=False).mean()
        print("hospital read off the markers:", right.map("{:.2%}".format).to_dict())

        markers_only = LogisticRegression().fit(train[MARKERS], train.pneumonia)
        held_out = held_out.assign(markers_risk=markers_only.predict_proba(held_out[MARKERS])[:, 1])
        aucs = {"pooled": roc_auc_score(held_out.pneumonia, held_out.markers_risk)}
        for site, g in held_out.groupby("site", sort=False):
            aucs[site] = roc_auc_score(g.pneumonia, g.markers_risk)
        print("markers-only model, AUC:", {k: round(v, 3) for k, v in aucs.items()})
    '''),
    md("""
        Ranking by hospital alone scores 0.857 (the paper: 0.861). It ties every
        pair from the same hospital, and a tie counts half: the case ranks higher in
        73.0% of the pairs and ties in 25.3%, and 0.730 + 0.253 / 2 = 0.857. The markers
        identify the hospital of 99.99% of NIH and 99.94% of MSH X-rays (the
        paper's CNN: 99.95% and 99.98%). And a model that sees only the markers
        scores 0.858 on the pooled test set but 0.537 within NIH and 0.496 within
        MSH, chance level up to noise: within a hospital it knows nothing. These
        are the d-separation statements, in numbers.

        ### 4.3 What the pooled AUC measures

        The AUC compares every X-ray with pneumonia against every X-ray without.
        In the pooled test set, most cases come from MSH and most non-cases from
        NIH, so most comparisons are **between** hospitals, where the markers
        decide. Split the comparisons by where the case and the non-case come from:
    """),
    code('''
        def pair_auc(t, col, case_site, other_site):
            """Number of (case, non-case) pairs, and the share in which the case scores higher
            (ties count half)."""
            a = t[(t.site == case_site) & (t.pneumonia == 1)][col]
            b = t[(t.site == other_site) & (t.pneumonia == 0)][col]
            return len(a) * len(b), roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], pd.concat([a, b]))


        rows = [(c, o, *pair_auc(held_out, "risk", c, o)) for c in ["MSH", "NIH"] for o in ["NIH", "MSH"]]
        pairs = pd.DataFrame(rows, columns=["case from", "non-case from", "pairs", "AUC"])
        pairs["share of pairs"] = pairs.pairs / pairs.pairs.sum()
        print(pairs.round(3).to_string(index=False))
        print(f"pooled AUC = sum of share x AUC = {(pairs['share of pairs'] * pairs.AUC).sum():.3f}")
    '''),
    md("""
        73.0% of the comparisons pit an MSH case against an NIH non-case, and the
        model wins 99.6% of them, mostly by recognising the hospital. Only 25.3%
        of the comparisons are within one hospital (18.5% at MSH, 6.7% at NIH),
        and there the model scores 0.771 and 0.786. The rare NIH case against an
        MSH non-case (1.7% of the pairs) is where the shortcut misleads: the model
        ranks the case higher in only 14.3% of them.

        The pooled AUC of 0.926 is a weighted average dominated by the question
        "is this X-ray from Mount Sinai?". Nobody deploying the model asks that
        question: inside one hospital the answer is always the same.

        ### 4.4 Evaluate where the model will be used

        A hospital that deploys the model uses it on its own patients, with the
        hospital fixed. The graph says the marker path is then closed, so the
        relevant number is the AUC **within** a hospital. For Indiana, the new
        hospital, the model has never seen a single X-ray. With the published
        numbers alongside:
    """),
    code('''
        def evaluate(col):
            """AUC of the score `col` on the pooled NIH + MSH test set and within each hospital."""
            t = test[test.site != "IU"]
            result = {"NIH + MSH pooled": roc_auc_score(t.pneumonia, t[col])}
            for site, g in test.groupby("site", sort=False):
                result[f"{site} alone"] = roc_auc_score(g.pneumonia, g[col])
            return pd.Series(result)


        table = pd.DataFrame({"all four features": evaluate("risk"),
                              "published CNN": [0.931, 0.733, 0.805, 0.815]})
        print(table.round(3).to_string())
    '''),
    md("""
        Within NIH the model scores 0.786, within MSH 0.771; at Indiana, 0.847. The
        pooled 0.926 is not reached anywhere the model could be used. As in the
        paper, the new hospital is not worse than the training hospitals; all
        three are worse than the pooled number.

        Indiana's AUC rests on few cases. How many X-rays with pneumonia does each
        test set hold, and how precise is Indiana's AUC? A bootstrap: resample each
        hospital's test X-rays with replacement 1,000 times and recompute the AUCs.
        To compare two hospitals, look at the *difference* of their AUCs in each
        resample: both AUCs are noisy, so comparing one hospital's interval with the
        other's point estimate is not enough.
    """),
    code('''
        print("test X-rays with pneumonia:", test.groupby("site", sort=False).pneumonia.sum().to_dict())
        sets = {site: (g.pneumonia.to_numpy(), g.risk.to_numpy()) for site, g in test.groupby("site", sort=False)}
        auc = {site: roc_auc_score(y, s) for site, (y, s) in sets.items()}
        rng = np.random.default_rng(0)
        boot = {site: [] for site in sets}
        for _ in range(1000):
            for site, (y, s) in sets.items():
                i = rng.integers(0, len(y), len(y))
                boot[site].append(roc_auc_score(y[i], s[i]))
        boot = pd.DataFrame(boot)
        lo, hi = boot.IU.quantile([0.025, 0.975])
        print(f"IU: AUC {auc['IU']:.3f}, 95% bootstrap interval {lo:.3f} to {hi:.3f}")
        for site in ["NIH", "MSH"]:
            lo, hi = (boot.IU - boot[site]).quantile([0.025, 0.975])
            print(f"IU minus {site}: {auc['IU'] - auc[site]:+.3f} (95% bootstrap interval {lo:+.3f} to {hi:+.3f})")
    '''),
    md("""
        Indiana has 40 X-rays with pneumonia (the paper's had 39), against 225 in
        the NIH and 2,441 in the MSH test set. Its AUC's interval runs from 0.785 to
        0.905 (the paper's: 0.745 to 0.885). Indiana scores 0.061 above NIH (95%
        interval −0.007 to +0.125) and 0.076 above MSH (+0.013 to +0.134). By that
        comparison Indiana is not worse than the training hospitals, and possibly
        better than MSH. In this simulation we know why, and it is not the hospital:
        the lungs have the same distribution everywhere by design, but Indiana's 40
        cases happen to have clearer lungs than the average case (section 2.2: mean
        opacity 1.26 against 1.0, infiltration in 55% against 42.3%). A 95% interval
        misses the truth in about one sample in twenty, and with 40 cases one
        unusual draw moves the AUC this much. The difference that matters is the one
        between every hospital and the pooled 0.926.

        ### 4.5 A model that reads only the lungs

        The graph suggests a fix: the lung findings are connected to pneumonia
        whether or not the hospital is fixed, so a model that uses only them
        should score the same everywhere. Fit it on the same training X-rays:
    """),
    code('''
        lungs_model = LogisticRegression().fit(train[LUNGS], train.pneumonia)
        test["lungs_risk"] = lungs_model.predict_proba(test[LUNGS])[:, 1]
        table.insert(1, "lung findings only", evaluate("lungs_risk"))
        print(table.round(3).to_string())

        iu = test[test.site == "IU"]
        print(f"\\nwith pneumonia: {train.pneumonia.mean():.1%} of the training X-rays, "
              f"{iu.pneumonia.mean():.2%} at IU")
        print(f"mean predicted risk at IU: {iu.risk.mean():.1%} (all four features), "
              f"{iu.lungs_risk.mean():.1%} (lungs only)")
    '''),
    code('''
        fig, ax = plt.subplots(figsize=(6, 2.6))
        y = np.arange(len(table))
        for col, colour, dy in [("all four features", RED, -0.12), ("lung findings only", GREEN, 0.12)]:
            ax.plot(table[col], y + dy, "o", color=colour, label=col)
        ax.plot(table["published CNN"], y, "x", color="grey", label="published CNN")
        ax.set_yticks(y, table.index); ax.invert_yaxis()
        ax.set_xlim(0.6, 1); ax.set_xlabel("AUC")
        ax.legend(loc="lower left", fontsize=8, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        print("figure: AUC by test set")
    '''),
    md("""
        The lungs-only model scores 0.793 on the pooled test set and 0.803 (NIH),
        0.787 (MSH) and 0.855 (IU) within each hospital: the same everywhere, up
        to noise, because nothing it reads depends on the hospital. Its pooled AUC
        is *lower* than the full model's (0.793 against 0.926), and its AUC within
        each hospital is *higher* (0.803 against 0.786 at NIH, 0.787 against 0.771
        at MSH). Inside a hospital the markers carry no information about
        pneumonia, only noise, and a model that uses them pays for it.

        Neither model's probabilities transfer, though. At Indiana 1.05% of the
        X-rays have pneumonia, but the full model predicts 12.2% on average and the
        lungs-only model 9.0%. Both learned the base rate of the training mix
        (10.3%); the arrow Hospital → Pneumonia changes at a new hospital,
        and so does any risk built on it. What transfers is the ranking (the AUC)
        of a model that reads only invariant features. A threshold has to be set
        again with local data. (The full model's 12.2% also depends on where
        Indiana's markers fall relative to NIH's and MSH's, a choice made in the
        simulation and in reality by nobody.)

        ### 4.6 A check before deploying

        With labelled X-rays from two or more hospitals, a developer can test
        whether a model reads the hospital. Add each model's score to the graph:
        it is computed from the features the model reads. Then ask whether the
        score is independent of the hospital among X-rays with the same label,
        $\\text{Score} \\perp \\text{Hospital} \\mid \\text{Pneumonia}$. The graph
        predicts the answer; a conditional independence test from
        `pgmpy.ci_tests` (a partial correlation, `Pearsonr`) checks it in the
        held-out data.
    """),
    code('''
        scores = world.copy()  # each model's score is computed from the features it reads
        scores.add_edges_from([("Site markers", "Score, all four"), ("Lung findings", "Score, all four"),
                               ("Lung findings", "Score, lungs only")])
        data = test[test.site != "IU"].assign(MSH=lambda t: (t.site == "MSH").astype(int))
        ci = Pearsonr(data=data[["risk", "lungs_risk", "MSH", "pneumonia"]])
        for node, col in [("Score, all four", "risk"), ("Score, lungs only", "lungs_risk")]:
            graph_says = not scores.is_dconnected(node, "Hospital", observed=["Pneumonia"])
            independent = ci(X=col, Y="MSH", Z=["pneumonia"], significance_level=0.05)
            p = f"p = {ci.p_value_:.2g}" if ci.p_value_ >= 1e-4 else "p < 0.0001"
            print(f"{node}: independent of the hospital given pneumonia? graph: {graph_says}; "
                  f"data: {independent} (partial r = {ci.statistic_:.3f}, {p})")
    '''),
    md("""
        The full model's score depends strongly on the hospital among X-rays with
        the same label (partial correlation 0.640, p < 0.0001); the lungs-only
        score does not (0.009, p = 0.17). A model that fails the check reads the
        hospital, a shortcut that will not hold in a new one. A model that passes
        has the same score distribution for cases, and for non-cases, in every
        hospital, so its *ranking* (the AUC) carries over.

        This check conditions on the label: score given pneumonia. **Invariant
        causal prediction** (Peters, Bühlmann and Meinshausen, *JRSS-B* 2016)
        conditions the other way: it looks for predictors given which the *outcome*
        has the same distribution in every environment. Here pneumonia is far more
        common at MSH (the arrow Hospital → Pneumonia), so no score can pass that
        test. The graph and the data agree:
    """),
    code('''
        for node, col in [("Score, all four", "risk"), ("Score, lungs only", "lungs_risk")]:
            graph_says = not scores.is_dconnected("Pneumonia", "Hospital", observed=[node])
            independent = ci(X="pneumonia", Y="MSH", Z=[col], significance_level=0.05)
            p = f"p = {ci.p_value_:.2g}" if ci.p_value_ >= 1e-4 else "p < 0.0001"
            print(f"{node}: pneumonia independent of the hospital given the score? graph: {graph_says}; "
                  f"data: {independent} (partial r = {ci.statistic_:.3f}, {p})")
        by_score = data.assign(fifth=pd.qcut(data.lungs_risk, 5, labels=range(1, 6)))
        print("\\nwith pneumonia (%), by fifth of the lungs-only score:")
        print((100 * by_score.groupby(["fifth", "site"], observed=True).pneumonia.mean().unstack()).round(1).to_string())
    '''),
    md("""
        Among X-rays with the same lungs-only score, those from MSH have pneumonia
        far more often than those from NIH (partial correlation 0.454): in the top
        fifth of the score, 64.0% against 4.1%. The same score means a different
        risk in each hospital. That is section 4.5's finding seen from the graph:
        the ranking within a hospital transfers, the probability (the calibration)
        does not, and has to be set again with local data.

        **What comes from the simulation, and what from data.** The pneumonia rates
        are real (NIH and IU label files) or published (MSH), and so is the
        infiltration rate behind one feature. Everything else about the features
        is assumed, and the conclusions inherit the assumptions:

        * *The lungs look the same in every hospital.* This is built in, so the
          lungs-only model's stable AUC and its clean pass of the check are
          consequences of the simulation, not findings. Real hospitals differ in
          their patients: MSH's were older (mean age 63.2 against 46.9 at NIH),
          and 31,838 of the 39,574 MSH X-rays with that information were taken
          with a portable machine; the labels themselves differ (section 2.1).
          That is an arrow Hospital → Lung findings, and then even a lungs-only
          score fails the check.
        * *The markers say nothing about the patient.* In reality they can: a
          portable X-ray marks a patient too sick to stand. A marker like that
          leaks information within a hospital too.
        * *A linear model on four numbers.* A CNN finds markers in far more places;
          in the paper, most small patches of an NIH X-ray (35.7 of 49 on
          average) identified the hospital on their own with at least 95%
          certainty.

        The real evidence for the shortcut is the paper's: ranking by hospital
        alone scored 0.861, a CNN identified the hospital for more than 99.9% of
        the X-rays, and in an experiment that varied only the pneumonia rates of
        the two training hospitals (5% overall), the pooled AUC rose with the
        imbalance, from 0.739 with both at 5% to 0.899 with MSH at 9.9% and NIH at
        0.1%, while the AUC at Indiana fell, from 0.732 to 0.641. The authors
        could not show which features the CNN used; the simulation shows a
        mechanism that produces their pattern.
    """),

    md("""
        ## 5. Take-home

        * **The pooled score measured the hospital.** When hospitals with
          different pneumonia rates are mixed, the path Site markers ← Hospital →
          Pneumonia is open, and most comparisons in the pooled AUC are between
          hospitals. In the simulation the pooled AUC is 0.926; within a hospital
          the same model scores 0.771 to 0.786.
        * **Inside one hospital the shortcut is closed**: fixing the hospital
          d-separates the markers from pneumonia. A new hospital, or a single
          training hospital, removes the shortcut, which is why the paper's 0.931
          was not reached at Indiana (0.815) or within NIH (0.733) and MSH (0.805).
        * **Evaluate where the model will be used**: within a hospital and at a
          new one, and test whether the score depends on the hospital given the
          label. Features that relate to the disease the same way everywhere
          transfer; their ranking does, not their probabilities.

        **Sources.** J. R. Zech, M. A. Badgeley, M. Liu, A. B. Costa, J. J. Titano
        and E. K. Oermann, *Variable generalization performance of a deep learning
        model to detect pneumonia in chest radiographs: a cross-sectional study*,
        PLOS Medicine 15(11): e1002683, 2018 (all published numbers: Tables 1 and
        2 and the Results section). X. Wang et al., *ChestX-ray8: hospital-scale
        chest X-ray database and benchmarks on weakly-supervised classification
        and localization of common thorax diseases*, IEEE CVPR 2017; data from
        the NIH Clinical Center,
        https://nihcc.app.box.com/v/ChestXray-NIHCC. D. Demner-Fushman et al.,
        *Preparing a collection of radiology examinations for distribution and
        retrieval*, JAMIA 23(2), 2016; data from Open-i,
        https://openi.nlm.nih.gov/ (CC BY-NC-ND 4.0). J. Peters, P. Bühlmann and
        N. Meinshausen, *Causal inference by using invariant prediction:
        identification and confidence intervals*, JRSS-B 78(5), 2016.
    """),
]
