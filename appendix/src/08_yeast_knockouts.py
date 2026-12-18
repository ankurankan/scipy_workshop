"""Appendix notebook 08: can observational data predict knockouts? (yeast gene deletions)

The cut frame "Example 8: Can Observational Data Predict Knockouts?"
(sections/cut_for_length.tex): Maathuis et al. (Nat. Methods 2010) ranked the
effects of gene deletions in yeast from wild-type expression data alone, with
Lasso, Elastic-net and IDA (PC, then adjustment for every possible parent set),
and checked the rankings against deletion mutants. Their data (Hughes et al.,
Cell 2000) cannot be redistributed, so this notebook repeats the comparison on
Kemmeren et al. (Cell 2014): 262 wild-type cultures and the deletion mutants of
60 genes (data/yeast_deletions.csv, built by data/yeast_deletions.py). pgmpy has
no IDA, so a local version is written out in one cell.
"""
from _cells import code, md

TITLE = "Can Observational Data Predict Knockouts? Gene Deletions in Yeast"
ABOUT = """
Deleting a gene and measuring every other gene is the direct way to learn what a
gene controls, and it is slow and costly. Wild-type cultures, left alone, also vary,
and their genes rise and fall together. Can that natural variation tell us which
deletions are worth making? Maathuis et al. (*Nat. Methods* 2010) compared two kinds
of answer on a yeast compendium: regression models that predict each gene from the
others, and IDA, which learns a causal graph first. This notebook repeats their
comparison on newer data, 262 wild-type cultures and 60 deletion strains (Kemmeren
et al., *Cell* 2014), with scikit-learn and pgmpy. Runs in under half a minute.
"""

CELLS = [
    md("""
        ## 1. The question: which deletions should we make?

        Yeast (*Saccharomyces cerevisiae*) has about 6,000 genes. Many of them regulate
        others: their products switch other genes on or off. To find out what a gene
        controls, delete it and measure the expression of every other gene in the mutant
        strain. That is an intervention, *doing*, and it answers the question directly.
        It also costs a strain, several cultures and several microarrays per gene.

        Wild-type cultures are cheaper. Grown in the same conditions, no two are quite
        alike, and their genes vary together. That is *seeing*. The decision: **using
        only wild-type data, rank the pairs (deleted gene X, measured gene Y) by how much
        deleting X will change Y, and make the deletions at the top of the list first.**

        Two ways to rank:

        - **Predictive.** Regress each gene Y on all the other genes (Lasso, Elastic-net)
          and rank the pairs by the size of X's coefficient: the change in Y per unit of X,
          *holding the other genes fixed*.
        - **Causal.** Learn the causal graph, up to its equivalence class, with the PC
          algorithm, then estimate the effect of setting X by adjusting for X's parents.
          Where PC cannot orient an edge there are several candidate parent sets: IDA
          (Maathuis, Kalisch and Bühlmann, *Ann. Stat.* 2009) computes an effect for each
          and keeps the smallest in absolute value.

        Maathuis et al. (*Nat. Methods* 2010) ran this comparison on the compendium of
        Hughes et al. (*Cell* 2000): 63 wild-type cultures as observational data, 234
        single-gene deletion mutants as ground truth, 5,361 genes. Of the 50 pairs that
        each method ranked highest, the number among the top 10% of the effects measured
        in the mutants was 33 for IDA, 10 for Lasso, 8 for Elastic-net, and 5 ± 2.1 for
        random guessing. The original files of that compendium were released under a
        licence that forbids redistribution, so this notebook uses a newer and larger
        compendium and asks whether the result holds there.
    """),
    code('''
        import itertools

        import matplotlib.pyplot as plt
        import networkx as nx
        import numpy as np
        import pandas as pd
        from scipy import stats
        from sklearn.linear_model import ElasticNetCV, LassoLarsCV

        from pgmpy.causal_discovery import PC
    '''),

    md("""
        ## 2. The data: the yeast deleteome

        Kemmeren et al. (*Cell* 2014) deleted 1,484 yeast genes, most of them involved in
        regulating gene expression, one per strain, and measured all genes in each
        mutant on two-colour microarrays. Every sample was hybridized against the same
        pool of wild-type RNA, so a value is a **log2 ratio against wild type**: 0 means
        "as in wild type", −1 half, +1 double. The data have two parts:

        - **Wild-type cultures** (observational): 262 cultures, 161 grown in flasks and
          101 in a plate reader. Each row is one culture's natural deviation from the pool.
        - **Deletion mutants** (interventional): for each mutant, the log2 ratio of every
          gene against wild type, estimated from replicate cultures. We use the 700
          "responsive" mutants, those with at least four significant changes (*p* < 0.05
          and a fold change above 1.7).

        `../data/yeast_deletions.csv` (built by `../data/yeast_deletions.py` from the
        Holstege lab's files) keeps 60 genes, chosen without looking at the wild-type data
        or at any method's output. Among the responsive mutants whose deletion visibly
        lowers the deleted gene (to at most half its wild-type level), draw a link X → Y
        whenever deleting X changes Y significantly, by the same criterion; keep the 60
        genes with the most links. Each of the 60 is deleted in one strain and measured in
        every row, so every ordered pair (X, Y) has a measured effect.

        The choice does use the deletions themselves, the results that serve as ground
        truth below. The panel is enriched for genes whose deletions have effects, so
        the comparison is **retrospective**: it scores the rankings on genes already
        known to matter, which a new screen would not have.
    """),
    code('''
        data = pd.read_csv("../data/yeast_deletions.csv")
        genes = [c for c in data.columns if c not in ("deleted", "culture")]
        wild = data[data.deleted == "none"]
        deletions = data[data.deleted != "none"].set_index("deleted").loc[genes, genes]  # row: deleted gene
        print(f"{len(genes)} genes; {len(wild)} wild-type cultures {wild.culture.value_counts().to_dict()}; "
              f"{len(deletions)} deletion strains")
        print()
        print("deleting TUP1 (log2 ratio against wild type):")
        print(deletions.loc["TUP1"].sort_values().iloc[[0, 1, 2, -3, -2, -1]].round(2).to_string())
        print(f"natural variation (SD over wild-type cultures): median {wild[genes].std().median():.2f}, "
              f"from {wild[genes].std().min():.2f} to {wild[genes].std().max():.2f}")
    '''),
    md("""
        Deleting TUP1 lowers TUP1 itself to about a fifth (log2 ratio −2.48; a deleted
        gene is not transcribed, and what remains is background), raises GSY1 16-fold
        (+3.98) and lowers TEC1 to a third (−1.59). In wild-type cultures the genes vary
        far less: a standard deviation of 0.10 log2 units for the median gene, 0.35 at
        most. A deletion moves genes far outside their natural range.

        **Observational data.** The two culture set-ups (flask or plate reader) are a
        common cause of every gene's measured level, so we remove each set-up's mean
        first. **Ground truth.** Following Maathuis et al., the effect of X on Y is the
        change in Y *per unit change in X* in the deletion mutant: Y's log2 ratio divided
        by X's. That is the quantity a regression coefficient or an adjusted effect
        estimates. (The paper measured both changes against the mean of the other mutants,
        in standardized units; here every mutant is already measured against wild type.)
        The **target set** is the top 10% of these effects in absolute value.
    """),
    code('''
        centered = wild[genes] - wild.groupby("culture")[genes].transform("mean")
        own = pd.Series(np.diag(deletions), index=genes)  # how far each deletion lowered its own gene
        truth = deletions.div(own, axis=0).abs()  # |change in Y| per unit change in X; row X, column Y
        off = [(x, y) for x in genes for y in genes if x != y]
        measured = truth.stack().loc[off]
        target = measured >= measured.quantile(0.9)
        print(f"{len(off):,} ordered pairs; target set: {target.sum()} pairs with an effect of at least "
              f"{measured.quantile(0.9):.2f}")
        per_gene = target.groupby(level=0).sum()
        print(f"deletions with no effect in the target set: {(per_gene == 0).sum()} of {len(genes)}")
        print("deletions with the most effects in the target set:", per_gene.nlargest(5).to_dict())
        print("genes changed by the most deletions:", target.groupby(level=1).sum().nlargest(5).to_dict())
        shift = wild.groupby("culture")[genes].mean().abs().to_numpy().max()
        print(f"largest difference of a set-up's mean from 0: {shift:.3f}")
    '''),
    md("""
        A pair is in the target set if deleting X changes Y by at least 0.30 log2 units
        per log2 unit that X fell. The effects are concentrated: 16 of the 60 deletions
        have none, a few (RAM1, INO4, THP1, TUP1, INO2) have 18 to 25 each, and a few
        genes (MSC1, TSL1, GPG1, GSY2, TPS2) respond to many different deletions. The
        set-up means barely differ from 0 (at most 0.014), so removing them changes little.

        ## 3. The predictive approach: Lasso and Elastic-net

        For each gene Y, regress Y on the other 59 genes in the wild-type cultures, with
        the penalty chosen by 10-fold cross-validation: **Lasso** (an L1 penalty, which
        sets most coefficients to exactly 0; fitted by least-angle regression, as with the
        R package lars in the paper) and **Elastic-net** (half L1, half L2; the paper also
        chose the L2 weight by cross-validation). The genes are standardized before
        fitting, as in the paper, and the coefficients are converted back to log2 units,
        the units of the ground truth. X's coefficient in the model for Y is the predicted
        effect of X on Y.

        First, how good are these models as *predictors*? Each fit stores its
        cross-validated error, which gives an $R^2$ for every gene. The same folds also
        chose the penalty, so this $R^2$ is a tuning estimate, slightly optimistic, not
        a clean out-of-sample test.
    """),
    code('''
        z = centered / centered.std()  # z-scores
        ratio = pd.DataFrame(np.outer(1 / centered.std(), centered.std()), index=genes, columns=genes)  # SD(Y) / SD(X)
        coef = {name: pd.DataFrame(0.0, index=genes, columns=genes) for name in ["Lasso", "Elastic-net"]}
        r2 = {}
        for y in genes:
            others = [g for g in genes if g != y]
            lasso = LassoLarsCV(cv=10).fit(z[others], z[y])
            coef["Lasso"].loc[others, y] = lasso.coef_
            coef["Elastic-net"].loc[others, y] = ElasticNetCV(cv=10, l1_ratio=0.5).fit(z[others], z[y]).coef_
            r2[y] = 1 - lasso.mse_path_.mean(axis=1).min() / z[y].var(ddof=0)
        predicted = {name: (c * ratio).abs() for name, c in coef.items()}  # in log2 units
        r2 = pd.Series(r2)
        print(f"Lasso, cross-validated R² (tuning estimate) over the 60 genes: median {r2.median():.2f} "
              f"(from {r2.min():.2f} to {r2.max():.2f})")
    '''),
    md("""
        As predictors the models are good: for the median gene, Lasso's cross-validated
        $R^2$ is 0.70.

        Now the test that matters for the decision. Take each method's 50 largest
        predicted effects and count how many are in the target set. Random guessing draws
        50 of the 3,540 pairs blindly; its count follows a hypergeometric distribution,
        which also gives a *p*-value for each method (the chance that random guessing
        does at least as well).
    """),
    code('''
        def hits(pred, q=50, effects=truth):
            """How many of the q largest predicted effects are in the top 10% of measured effects."""
            m = effects.stack().loc[off]
            top = pred.stack().loc[off].sort_values(ascending=False, kind="stable").index[:q]
            return int((m >= m.quantile(0.9))[top].sum())


        chance = stats.hypergeom(len(off), target.sum(), 50)
        print(f"random guessing: {chance.mean():.1f} ± {chance.std():.1f} of 50")
        for name in ["Lasso", "Elastic-net"]:
            k = hits(predicted[name])
            print(f"{name}: {k} of 50 (P = {chance.sf(k - 1):.3f})")
        top = predicted["Lasso"].stack().loc[off].nlargest(5)
        print(pd.DataFrame({"predicted": top, "measured": truth.stack()[top.index],
                            "in target": target[top.index]}).round(2).to_string())
    '''),
    md("""
        Lasso and Elastic-net find 10 true effects each among their top 50, twice as many
        as random guessing (5.0 ± 2.1), with *P* = 0.024: better than chance, but four in
        five of their top predictions are wrong, and so are all five of Lasso's
        strongest. Lasso predicts that deleting CMK2 changes HAP4 by 0.95 per unit; the
        deletion changes it by 0.02.

        A coefficient in a model of Y on all other genes answers a question about
        *seeing*: how Y differs between two cultures that differ by one unit in X but
        agree on the other 58 genes. Deleting X lets everything downstream of X respond.
        Holding the other genes fixed removes the effects that X has on Y *through* them,
        and conditioning on genes that Y affects, or that share a hidden cause with Y,
        can give X a large coefficient although X has no effect at all. Among several
        correlated genes, Lasso also keeps whichever predicts best, which is good for
        prediction and arbitrary as a guide to deletions.

        ## 4. The causal approach: PC, then IDA

        ### Step 1: learn the graph, up to its equivalence class

        The PC algorithm (workshop notebook *Causal Discovery*) removes the edge between
        two genes when a test finds them independent given some set of other genes, then
        orients the edges that the pattern of independences allows. With Gaussian data
        the test is a partial correlation (`pearsonr`); as in the paper, the significance
        level is 0.01. PC returns a PDAG: a directed edge where all graphs that fit the
        independences agree, an undirected one where they do not.
    """),
    code('''
        pdag = PC(ci_test="pearsonr", significance_level=0.01, show_progress=False).fit(centered).causal_graph_
        print(f"{len(pdag.directed_edges)} directed and {len(pdag.undirected_edges)} undirected edges "
              f"among {len(genes)} genes")
        for gene in ["CST6", "TUP1"]:
            print(f"{gene}: parents {sorted(pdag.get_parents(gene))}, children {sorted(pdag.get_children(gene))}, "
                  f"undirected {sorted(pdag.get_neighbors(gene, edge_types='--'))}")
    '''),
    md("""
        PC keeps 93 of the 1,770 possible edges and orients 81 of them. CST6 has three
        undirected edges, so its parents are uncertain. PC gives TUP1 four parents and no
        children, although deleting TUP1 changes 19 of the other genes strongly
        (Section 2): a first sign that some arrows are wrong. Step 4 checks every arrow
        this way.

        Is this PDAG a valid equivalence class (a CPDAG)? It is one if some DAG has
        exactly PC's arrows and its *colliders* (a → c ← b with a and b not adjacent),
        and orients each undirected edge one way or the other. With 12 undirected edges
        there are 4,096 orientations to try:
    """),
    code('''
        def colliders(arrows):
            """The unshielded colliders a -> c <- b of a list of arrows (a, b not adjacent in the PDAG)."""
            into = {}
            for a, c in arrows:
                into.setdefault(c, []).append(a)
            return {(a, c, b) for c, parents in into.items() for a, b in itertools.combinations(sorted(parents), 2)
                    if not (pdag.has_edge(a, b) or pdag.has_edge(b, a))}


        arrows, undirected = sorted(pdag.directed_edges), sorted(pdag.undirected_edges)
        extensions = 0
        for flips in itertools.product([False, True], repeat=len(undirected)):
            dag = arrows + [(v, u) if flip else (u, v) for (u, v), flip in zip(undirected, flips)]
            if nx.is_directed_acyclic_graph(nx.DiGraph(dag)) and colliders(dag) == colliders(arrows):
                extensions += 1
        print(f"{2 ** len(undirected):,} orientations; DAGs with PC's arrows and colliders: {extensions}")
        print("parents of REG1:", sorted(pdag.get_parents("REG1")), "| of CCR4:", sorted(pdag.get_parents("CCR4")))
        for a, b in [("KEM1", "CCR4"), ("RME1", "REG1")]:
            print(f"{a}, {b} adjacent: {pdag.has_edge(a, b) or pdag.has_edge(b, a)}")
    '''),
    md("""
        None. Every orientation either creates a cycle or adds a collider that PC did
        not find. One undirected edge shows why: CCR4 – REG1. Pointed into REG1, it
        meets KEM1 → REG1, and KEM1 and CCR4 are not adjacent: a new collider. Pointed
        into CCR4, it meets RME1 → CCR4, and RME1 and REG1 are not adjacent: again a
        new collider. So no DAG fits PC's output: the conditional independence tests
        contradict one another somewhere, as finite data and broken assumptions allow.
        (pgmpy's `PDAG.to_dag()` warns when this happens.)

        This matters for IDA below. Its **global** version enumerates the DAGs of the
        class, and here there are none. Its **local** version looks only at X's
        parents and undirected neighbours, so it runs on any PDAG; on a valid CPDAG it
        returns the same distinct values as the global version (Maathuis, Kalisch and
        Bühlmann 2009). Here there is no class for its estimates to range over: they
        give a **local ranking**, a heuristic, not the possible effects over a set of
        graphs.

        ### Step 2: IDA, the effect of X for every possible parent set

        If the graph were a known DAG, the total effect of X on Y in a linear Gaussian
        model is the coefficient of X when Y is regressed on X **and X's parents**: the
        parents block every back-door path from X to Y, and nothing on a causal path out
        of X is held fixed. The predictive models do the opposite: they adjust for *all*
        other genes, mediators and effects of Y included.

        PC leaves some edges undirected, so X's parents are known only in part. The
        **local** version of IDA tries every subset of X's undirected neighbours as extra
        parents, keeping a subset only if pointing it into X creates no new v-structure
        (two parents of X that are not adjacent). Each such parent set gives one
        estimate; on a valid CPDAG, together they are the possible effects of X, and
        here they are its local candidates. Ranking by the smallest absolute value is
        conservative: a pair ranks high only if every candidate parent set implies a
        large effect. A gene that is a parent of X gets effect 0, since X
        cannot change its own cause. pgmpy has no IDA, so here is the local version, using
        the PDAG's `get_parents`, `get_neighbors` and `has_edge`:
    """),
    code('''
        def possible_effects(x):
            """Local IDA: the effect of x on every gene (columns), one row per possible parent set of x."""
            parents, siblings = sorted(pdag.get_parents(x)), sorted(pdag.get_neighbors(x, edge_types="--"))
            rows = {}
            for k in range(len(siblings) + 1):
                for extra in itertools.combinations(siblings, k):
                    pa = parents + list(extra)
                    if all(pdag.has_edge(a, b) for a, b in itertools.combinations(pa, 2) if a in extra or b in extra):
                        design = np.column_stack([np.ones(len(centered)), centered[[x, *pa]]])
                        effect = pd.Series(np.linalg.lstsq(design, centered, rcond=None)[0][1], index=genes)
                        effect[pa] = 0  # x cannot change its own parents
                        rows[", ".join(pa) or "(none)"] = effect.drop(x)
            return pd.DataFrame(rows).T


        predicted["IDA"] = pd.DataFrame({x: possible_effects(x).abs().min() for x in genes}).T
    '''),
    code('''
        example = possible_effects("CST6")
        print(f"CST6: {len(example)} possible parent sets; possible effects (log2 per log2):")
        print(example[["HAP4", "GSY1", "YKL161C"]].round(2).to_string())
        print("IDA (smallest |effect|):", predicted["IDA"].loc["CST6", ["HAP4", "GSY1", "YKL161C"]].round(2).to_dict())
        print("measured in the CST6 deletion:", truth.loc["CST6", ["HAP4", "GSY1", "YKL161C"]].round(2).to_dict())
    '''),
    md("""
        No two of CST6's undirected neighbours are adjacent, so at most one of them can be
        a parent: four possible parent sets. Unless HAP4 is a parent of CST6, the effect
        of CST6 on HAP4 is 0.61 to 0.67; if it is, the effect is 0, and IDA keeps the 0.
        The same happens for GSY1 and YKL161C. Yet deleting CST6 does change HAP4 and
        GSY1 (0.33 and 0.40 per unit, both in the target set): the minimum is
        conservative, and the non-zero estimates are too large, about twice the measured
        effect for HAP4 and four times for GSY1.

        ### Step 3: check the rankings against the deletions
    """),
    code('''
        methods = ["Lasso", "Elastic-net", "IDA"]
        table = pd.DataFrame({name: {q: hits(predicted[name], q) for q in [50, 100, 250]} for name in methods})
        table["random"] = [stats.hypergeom(len(off), target.sum(), q).mean() for q in table.index]
        print("true effects among the top q predictions:")
        print(table.rename_axis("q").round(1).to_string())
        print(f"IDA, top 50: P = {chance.sf(hits(predicted['IDA']) - 1):.4f}")

        published = {"random": 5, "Elastic-net": 8, "Lasso": 10, "IDA": 33}
        here = {"random": chance.mean(), **{name: hits(predicted[name]) for name in methods}}
        ax = pd.DataFrame({"Hughes et al. data (published)": published, "Kemmeren et al. data (here)": here}).plot.bar(
            rot=0, color=["#c8c8c8", "#555555"], width=0.75, figsize=(6.5, 3.4))
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.0f", padding=2)
        ax.set(ylabel="true effects in the top 50", ylim=(0, 38))
        ax.spines[["top", "right"]].set_visible(False)
    '''),
    md("""
        The local IDA ranking finds 13 true effects among its top 50 (*P* = 0.0009),
        against 10 for Lasso and Elastic-net and 5.0 for random guessing, and it stays
        ahead at 100 (22 against 18 and 17) and 250 predictions (49 against 41 and 44).
        The order is the paper's, and the regressions and random guessing land close to
        where they did there, but IDA's lead is much smaller: 13 of 50 instead of 33.
        The settings differ (60 genes instead of 5,361, 262 wild-type cultures instead
        of 63, a different compendium, and a PDAG with no DAG behind it), so the
        numbers are not directly comparable; still, the threefold advantage does not
        carry over to these data. All of these counts are retrospective (Section 2):
        the panel was chosen with the deletion results that score them.

        ## 5. How robust is the comparison?

        Two checks on the same 60 genes. **A simpler baseline:** rank the pairs by the
        slope of Y on X alone in the wild-type cultures, adjusting for *nothing*: pure
        seeing. **Other units:** measure every gene in units of its natural variation (its
        SD over the wild-type cultures) instead of log2 units. This changes how pairs of
        different genes rank against each other, in the truth and in every method; the
        paper ranked its predictions in such standardized units.
    """),
    code('''
        predicted["no adjustment"] = centered.cov().div(centered.var(), axis=0).abs()  # slope of Y on X
        robust = pd.DataFrame({
            "log2 units": {name: hits(pred) for name, pred in predicted.items()},
            "SD units": {name: hits(pred / ratio, effects=truth / ratio) for name, pred in predicted.items()}})
        print("true effects among the top 50 predictions:")
        print(robust.to_string())
        r = centered.corr().where(np.triu(np.ones((len(genes),) * 2, dtype=bool), 1)).stack()
        print("most correlated pairs in wild-type cultures:", r.nlargest(4).round(2).to_dict())
    '''),
    md("""
        The plain slope, adjusted for nothing, finds 15 of the top 50, more than any
        method above. In SD units IDA falls to 10, level with Elastic-net, Lasso finds 8,
        and the plain slope still finds the most, 14. The ranking of the methods depends
        on such choices; so does the number of genes in the extract (the variable `GENES`
        in `../data/yeast_deletions.py`; results not shown here).

        Why does seeing do so well here? The genes that many deletions change (MSC1,
        TSL1, GPG1, GSY2, TPS2; Section 2) are also the genes that vary together most in
        wild-type cultures: the four most correlated pairs are among them and GSY1.
        Whatever couples them (plausibly a shared response to growth:
        O'Duibhir et al., *Mol. Syst. Biol.* 2014, describe a slow-growth expression
        signature common to many deletion mutants) makes "strongly associated" and
        "strongly affected" point to the same pairs, whatever the path between them. An
        adjustment helps only if it is the right one, and for IDA that depends on PC's
        arrows.

        ### Step 4: are PC's arrows right?

        The deletions test every edge of the PDAG directly: for an edge X → Y, is the
        effect of deleting X on Y in the target set, and the effect of deleting Y on X?
    """),
    code('''
        edges = [(u, v, "->") for u, v in pdag.directed_edges] + [(u, v, "--") for u, v in pdag.undirected_edges]
        check = pd.DataFrame([{"edge": kind, "X changes Y": bool(target[(u, v)]), "Y changes X": bool(target[(v, u)])}
                              for u, v, kind in edges])
        for kind, g in check.groupby("edge"):
            f, b = g["X changes Y"], g["Y changes X"]
            print(f"{kind}: {len(g)} edges X {kind} Y; deleting X changes Y: {(f & ~b).sum()}, "
                  f"deleting Y changes X: {(~f & b).sum()}, both: {(f & b).sum()}, neither: {(~f & ~b).sum()}")
        adjacent = check["X changes Y"] | check["Y changes X"]
        any_pair = pd.Series([target[(a, b)] or target[(b, a)] for a, b in itertools.combinations(genes, 2)])
        print(f"pairs with an effect in either direction: {adjacent.mean():.0%} of PC's {len(check)} edges, "
              f"{any_pair.mean():.0%} of all {len(any_pair):,} pairs")
    '''),
    md("""
        Of PC's 81 arrows X → Y, the deletions support 4 (deleting X changes Y, not the
        reverse), reverse 5, show an effect both ways for 1, and show no effect in the
        target set either way for 71. Of the 12 undirected edges, 3 have an effect in one
        direction. Only 14% of PC's edges join two genes with an effect in either
        direction, fewer than the 20% of all pairs: here, a direct dependence in wild-type
        cultures is no sign of a deletion effect, and an arrow is no better than a coin
        flip.

        Part of this is expected: a deletion's effect can run through genes outside the
        60, so a total effect need not be an edge. But PC's assumptions are strained:
        only 60 of about 6,000 genes are measured, so most common causes are hidden;
        gene regulation has feedback loops, which a DAG cannot represent; and a deletion
        moves a gene far outside the range seen in wild-type cultures, so a linear model
        fitted to small fluctuations is extrapolated a long way.
    """),
    md("""
        ## 6. Take-home

        - **Good predictors are not good guides to interventions.** Lasso predicts a
          gene with a median cross-validated $R^2$ of 0.70 (a tuning estimate), yet only
          10 of its 50 largest coefficients are real deletion effects, and none of its
          top five. A coefficient "holding the other genes fixed" answers a question
          about seeing.
        - **The causal ranking did better, but much less than published.** Local IDA
          found 13 of 50 (the paper, on other data: 33). In SD units it only tied
          Elastic-net, and the unadjusted slope beat both. IDA is only as good as its
          graph: PC's output here is not a valid equivalence class, so the ranking is
          local, and most of PC's arrows find no support in the deletions (hidden
          common causes, feedback, and 60 of about 6,000 genes). The comparison is
          retrospective: the genes were chosen with the deletion results.
        - **Predictions can choose experiments, not replace them.** In log2 units every
          ranking holds two to three times as many real effects among its top 50 as a
          random one, so it is a better way to decide which deletions to make first, as
          Maathuis et al. proposed. Only the deletions tell which predictions were right.

        Sources: Maathuis, Colombo, Kalisch and Bühlmann, *Predicting causal effects in
        large-scale systems from observational data*, *Nat. Methods* 7:247 (2010), and its
        Supplementary Methods (the published comparison and its protocol); Maathuis,
        Kalisch and Bühlmann, *Ann. Stat.* 37:3133 (2009) (IDA); Hughes et al., *Cell*
        102:109 (2000) (the compendium used in the paper); Kemmeren et al., *Cell*
        157:740 (2014), data from https://deleteome.holstegelab.nl and GEO (GSE42527,
        GSE42215, GSE42217); Meinshausen et al., *PNAS* 113:7361 (2016) (the same
        wild-type cultures used to validate causal inference methods); O'Duibhir et al.,
        *Mol. Syst. Biol.* 10:732 (2014) (the slow-growth signature).
    """),
]
