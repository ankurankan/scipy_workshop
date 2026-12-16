"""Notebook 04 (section 7, Causal Discovery: from data, and validating the graph).

About 30 minutes of hands-on (sections 8-10 are take-home). Follows the slides
of sections/7_causal_discovery.tex in order: the TPX2/NUF2 knockdown hook,
PC on unperturbed cells, what independences alone cannot determine (two
kidney-stone graphs, Markov equivalence), knowledge in discovery (time tiers on
the census, drug indicators on the Sachs proteins, an expert or a language model
in the loop), a hidden common cause (TPX2 and NUF2), and validation of the
learned gene network against held-out cells and knockdowns.
Take-home: the Sachs graphs against a reference graph (a note of "The Same Checks
for Any Graph"), discovery in a scikit-learn pipeline and faithfulness (slides in appendix/backup_slides.tex).
"""
from _cells import code, exercise, md, slide

SLIDE_SECTIONS = ["7_"]

TITLE = "Causal Discovery"
ABOUT = """
When no one can draw the graph, learn it from data. We start with the TPX2/NUF2
CRISPR knockdown puzzle, learn a 19-gene network from unperturbed cells, see what
data alone cannot decide (two graphs of the kidney-stone patients), and add
knowledge: time order on the census, drug indicators on the Sachs proteins, and an
expert (or a language model) in the loop. Two knockdowns then reveal a hidden
common cause that PC cannot represent, and we check the learned gene network
against held-out cells and against knockdowns. About 30 minutes: exercises marked
*live* are done in the session; those marked *take-home*, and sections 8-10, later.
"""

CELLS = [
    code('''
        from math import comb

        import matplotlib.pyplot as plt
        import networkx as nx
        import numpy as np
        import pandas as pd
        import statsmodels.formula.api as smf
        from scipy import stats
        from scipy.stats import ttest_ind
        from sklearn.model_selection import GridSearchCV, KFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import FunctionTransformer

        from pgmpy.base import DAG
        from pgmpy.causal_discovery import PC, ExpertInLoop, ExpertKnowledge, HillClimbSearch, LLMPairwise
        from pgmpy.ci_tests import Pearsonr
        from pgmpy.datasets import load_dataset
        from pgmpy.identification import Adjustment
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.metrics import (SHD, AdjacencyConfusionMatrix, CorrelationScore, FisherC,
                                   OrientationConfusionMatrix, StructureScore)
        from pgmpy.models import DiscreteBayesianNetwork
    '''),
    md("""
        ## 0. Biology hook: will knocking down TPX2 lower NUF2? *(run before section 1)*

        Unlike the 5-variable income graph, nobody can draw a 622-gene network by
        hand (193,131 pairs). Take one correlated pair from K562 Perturb-seq
        (Replogle et al., *Cell* 2022, via CausalBench): `TPX2` and `NUF2`. What
        does a predictive model on unperturbed cells say? (Code from the slide.)
    """),
    slide("7_", "Will Knocking Down TPX2 Lower NUF2?"),
    exercise(
        """*(take-home)* Test the prediction on the 212 cells where CRISPR silenced
        `TPX2`, and check the reverse direction on the 404 cells where `NUF2` was
        silenced.""",
        '''
        kd_tpx2 = g[g.knockdown == "TPX2"]
        print(f"TPX2 is zero in {(kd_tpx2.TPX2 == 0).mean():.0%} of these {len(kd_tpx2)} cells")
        # Exercise: compute % change in mean NUF2 for kd_tpx2 vs ctrl, and Welch t-test on log1p
        ''',
        '''
        kd_tpx2 = g[g.knockdown == "TPX2"]
        kd_nuf2 = g[g.knockdown == "NUF2"]
        chg_nuf2 = kd_tpx2.NUF2.mean() / ctrl.NUF2.mean() - 1
        t_nuf2 = ttest_ind(np.log1p(kd_tpx2.NUF2), np.log1p(ctrl.NUF2), equal_var=False).statistic
        chg_tpx2 = kd_nuf2.TPX2.mean() / ctrl.TPX2.mean() - 1
        print(f"TPX2 silenced -> NUF2: {chg_nuf2:+.0%} (Welch t = {t_nuf2:.1f}, log scale)")
        print(f"NUF2 silenced -> TPX2: {chg_tpx2:+.0%} ({len(kd_nuf2)} cells)")

        fig, ax = plt.subplots(figsize=(5.4, 2.5))
        bars = [100 * drop, 100 * chg_nuf2, 100 * chg_tpx2]
        labels = ["No TPX2 detected\\n(seeing)", "TPX2 silenced\\n(doing)", "NUF2 silenced\\n(reverse)"]
        ax.axhline(0, color="#334155", ls="--", lw=1)
        ax.bar(labels, bars, color=["#DC2626", "#0F766E", "#0F766E"], width=0.5)
        ax.set(ylabel="Change in partner gene (%)", ylim=(-55, 12))
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        ''',
        """Seeing predicted $-45\\%$, yet silencing TPX2 moves NUF2 by only $-2\\%$
        ($t = -0.7$) and silencing NUF2 moves TPX2 by $+3\\%$. Neither gene causes
        the other: both are mitotic genes driven by an unrecorded cell-cycle phase
        (section 6 revisits this with FCI; full study in `../appendix/07_gene_knockdowns.ipynb`)."""),
    md("""
        Now load the full 19-gene extract and the numeric census data used in the
        discovery sections below.
    """),
    code('''
        cells = pd.read_csv("../data/k562_genes.csv")
        genes = [c for c in cells.columns if c != "knockdown"]
        cell_cycle, ribosome = genes[:9], genes[9:]
        control = cells[cells.knockdown == "none"][genes]

        a = load_dataset("adult").data
        census = pd.DataFrame({
            "Age": a["age"], "Sex": (a["sex"] == "Female").astype(int),
            "Race": (a["race"] == "White").astype(int),
            "Native": (a["nat-count"] == "United-States").astype(int),
            "Education": a["educ-num"],
            "Married": (a["mar-stat"] == "Married-civ-spouse").astype(int),
            "Hours": a["hrs-wk"], "Income": (a["Income"] == ">50K").astype(int)})
        print(f"{len(control):,} control cells, {len(genes)} genes; {len(census):,} people in the census")
    '''),

    md("""
        ## 1. From data: a gene network from unperturbed cells

        For five census variables we could draw the graph by hand and check it. For
        the 622 genes of the Perturb-seq screen no one can (slide "Can the Data Draw
        the Graph?"); our extract keeps 19 of them. So we learn the network with the
        PC algorithm: start from the complete graph, delete every edge whose two genes
        are independent given some set of at most three other genes (Pearson
        partial-correlation test at $\\alpha = 0.001$), then orient the colliders and
        what follows from them. We use only the **control cells**; the knockdown cells
        are kept aside to check the graph in section 7. PC takes about a second on
        3,000 of the control cells.
    """),
    code('''
        sample = control.sample(3000, random_state=0)  # the other control cells are held out
        pdag = PC(ci_test="pearsonr", significance_level=0.001, max_cond_vars=3,
                  return_type="pdag", show_progress=False).fit(sample).causal_graph_


        def group(gene):
            return "cell cycle" if gene in cell_cycle else "ribosome"


        print(f"{len(pdag.edges())} edges among {len(genes)} genes, "
              f"{len(pdag.undirected_edges)} of them without a direction")
        print(pd.Series([" - ".join(sorted([group(u), group(v)])) for u, v in pdag.edges()])
              .value_counts().to_string())
    '''),
    md("""
        The graph splits into the two modules: cell-cycle genes connect to cell-cycle
        genes and ribosomal genes to ribosomal genes, with no edge between them. The
        data recover the coarse structure of the biology. 9 of the 59 edges stay
        undirected (bold on the slide "From Data: Causal Discovery"): they form a
        3-clique and a 4-clique in the ribosome, encoding $6 \\times 24 = 144$
        Markov-equivalent DAGs that share the same independences (section 2).
        `return_type="dag"` picks one arbitrary member of that class; predicted
        descendants within those cliques depend on which member is picked. That graph
        makes the knockdown predictions of section 7, and notebook 05 fits its
        parameters.
    """),
    code('''
        pc = PC(ci_test="pearsonr", significance_level=0.001, max_cond_vars=3,
                return_type="dag", show_progress=False)
        learned = pc.fit(sample).causal_graph_
        print(f"{len(learned.edges())} edges, all directed")
    '''),

    md("""
        ## 2. What independences alone cannot determine

        **Same data, two graphs** (slide "Same Data, Two Graphs, Two Answers"): three
        census variables, education, occupation and income (over \\$50K), with the
        arrow between education and occupation drawn both ways. Each graph has an
        arrow between every pair of variables, so each can fit any table. Fit both to
        the 30,718 people with a recorded occupation and ask a rung-2 question: if
        everyone had a professional job (or a service job), what share would earn
        over \\$50K?
    """),
    code('''
        has_job = a.dropna(subset=["occup"])
        jobs = pd.DataFrame({"Education": has_job["educ-num"], "Occupation": has_job["occup"].astype(str),
                             "Income": (has_job["Income"] == ">50K").astype(int)})
        graphs = {"Education -> Occupation": [("Education", "Occupation"), ("Education", "Income"),
                                              ("Occupation", "Income")],
                  "Occupation -> Education": [("Occupation", "Education"), ("Education", "Income"),
                                              ("Occupation", "Income")]}
        models = {}
        for name, edges in graphs.items():
            models[name] = DiscreteBayesianNetwork(edges)
            models[name].fit(jobs)
            ci = CausalInference(models[name])
            p = {job: ci.query(["Income"], do={"Occupation": job}, show_progress=False).get_value(Income=1)
                 for job in ["Prof-specialty", "Other-service"]}
            print(f"{name}: do(professional) = {p['Prof-specialty']:.3f}, "
                  f"do(service) = {p['Other-service']:.3f}, diff = {p['Prof-specialty'] - p['Other-service']:+.3f}")
        joints = [VariableElimination(m).query(["Education", "Occupation", "Income"], show_progress=False)
                  for m in models.values()]
        print(f"{len(jobs):,} people; largest difference in P(Education, Occupation, Income): "
              f"{abs(joints[0].values - joints[1].values).max():.3f}")
    '''),
    md("""
        The same joint distribution, two answers: a professional job raises the
        share of high earners by 22 points if education drives occupation, and by 41
        points (the raw gap, since occupation then has no parents) if occupation
        drove education. No test on these data can choose between the two graphs,
        and more people would not help. Domain knowledge can: schooling is finished
        before the job it leads to.

        **Which arrows can independences orient?** (slide "What Independences Alone
        Cannot Determine"). Graphs that imply the same independences are *Markov
        equivalent*, and no independence test can tell them apart (methods that assume
        a functional form, such as non-Gaussian noise, sometimes can). A chain, the
        reversed chain and a fork all imply $X \\perp Z \\mid Y$; a collider implies
        $X \\perp Z$ instead. `to_pdag()` returns the class a graph belongs to, as PC
        would report it: an edge is undirected where the members of the class
        disagree.
    """),
    code('''
        three = {"chain": [("X", "Y"), ("Y", "Z")], "reversed chain": [("Z", "Y"), ("Y", "X")],
                 "fork": [("Y", "X"), ("Y", "Z")], "collider": [("X", "Y"), ("Z", "Y")]}
        for name, edges in three.items():
            g = DAG(edges)
            members = g.to_pdag()
            print(f"{name:15s} implies {g.get_independencies()}; class: directed "
                  f"{sorted(members.directed_edges)}, undirected "
                  f"{sorted(tuple(sorted(e)) for e in members.undirected_edges)}")
        print("the two census graphs are equivalent:",
              DAG(graphs["Education -> Occupation"]).is_iequivalent(DAG(graphs["Occupation -> Education"])))
    '''),
    md("""
        Only the collider can be told apart, so PC orients the colliders and what
        follows from them, and leaves the rest undirected: the 9 undirected edges of
        the gene network. The remaining directions need knowledge or interventions.
        On real data discovery is harder still (slide "Discovery Is Hard on Real
        Data"): weak dependences mislead the tests, and benchmarks on simulated data
        overstate accuracy. Data alone rarely settle the graph: add what you know.
    """),

    md("""
        ## 3. Knowledge narrows the search: time order on the census

        pgmpy takes what we know as an `ExpertKnowledge` object, which PC, hill climbing,
        MMHC and `ExpertInLoop` accept (GES does not yet; slide "Expert Knowledge Narrows
        the Search"): tiers of time
        order (`temporal_order`; nothing causes what came before it), arrows that
        cannot or must exist (`forbidden_edges`, `required_edges`), and variables
        that nothing in the data causes (`root_nodes`). For the census we are sure of
        a time order: sex, race, country of birth and age come first; education comes
        before marriage and working hours; income comes last. (Note: `Pearsonr` is a
        fast linear approximation here—five of the eight columns are binary—and
        `temporal_order` constrains edges *between* tiers, not *within* a tier, so
        selection-induced edges like `Sex -> Age` can still appear unless blocked with
        `forbidden_edges` or `root_nodes`.) First, PC from the data alone:
    """),
    code('''
        tiers = [["Sex", "Race", "Native", "Age"], ["Education"], ["Married", "Hours"], ["Income"]]
        rank = {v: i for i, tier in enumerate(tiers) for v in tier}


        def against_time(graph):
            """Directed edges that point from a later tier to an earlier one."""
            return sorted((u, v) for u, v in graph.edges() if rank[u] > rank[v])


        data_only = PC(ci_test="pearsonr", significance_level=0.01, return_type="dag",
                       show_progress=False).fit(census).causal_graph_
        print(f"{len(data_only.edges())} edges; against time:", against_time(data_only))
    '''),
    exercise(
        """*(live, 5 min)* Give PC the tiers as `ExpertKnowledge(temporal_order=tiers)`.
        Which edges change?""",
        '''
        knowledge = None  # <- ExpertKnowledge(temporal_order=tiers)
        combined = PC(ci_test="pearsonr", significance_level=0.01, return_type="dag",
                      expert_knowledge=knowledge, show_progress=False).fit(census).causal_graph_
        print(f"{len(combined.edges())} edges; against time:", against_time(combined))
        ''',
        '''
        knowledge = ExpertKnowledge(temporal_order=tiers)
        combined = PC(ci_test="pearsonr", significance_level=0.01, return_type="dag",
                      expert_knowledge=knowledge, show_progress=False).fit(census).causal_graph_
        print(f"{len(combined.edges())} edges; against time:", against_time(combined))
        print("only with knowledge:", sorted(set(combined.edges()) - set(data_only.edges())))
        print("only from data:     ", sorted(set(data_only.edges()) - set(combined.edges())))
        ''',
        """From data alone, 4 of the 16 edges run backwards in time: working hours
        causing education and sex, income causing marriage and race. The data fix which
        variables are adjacent far better than which way the arrows point. With the
        tiers, none of the 19 edges points back in time (though edges *within* tier 0,
        such as `Sex -> Age` from sample selection, are still allowed unless forbidden
        explicitly). The knowledge also changes which variables PC conditions on, so
        the set of edges changes, not only their directions. Discovery proposes, the
        expert decides."""),
    exercise(
        """*(take-home)* Does the learned graph agree with the hand-drawn income
        graph about what to adjust for (slide "Identification From a Learned Graph" in
        `appendix/backup_slides.tex`)? Find the adjustment sets for the effect of Education on Income in
        `combined`.""",
        '''
        census_graph = DAG(list(combined.edges()), roles={"exposures": "Education", "outcomes": "Income"})
        print("parents of Education: ", sorted(census_graph.get_parents("Education")))
        print("children of Education:", sorted(census_graph.get_children("Education")))
        # Exercise: Adjustment(variant="all").identify(census_graph)
        ''',
        '''
        census_graph = DAG(list(combined.edges()), roles={"exposures": "Education", "outcomes": "Income"})
        print("parents of Education: ", sorted(census_graph.get_parents("Education")))
        print("children of Education:", sorted(census_graph.get_children("Education")))
        adjustment_sets, found = Adjustment(variant="all").identify(census_graph)
        print("adjustment sets:", [s.get_role("adjustment") for s in adjustment_sets])
        ''',
        """The learned graph gives {Age, Race, Native}, {Age, Sex, Race} and {Age, Sex,
        Race, Native}. Age is in every set, as in the revised hand-drawn income graph,
        whose one set is {Age, Sex} (notebook 06); race and country of birth, which the
        hand-drawn graph leaves out, are new. Working hours and marital status are
        children of education here (because the tiers put them after education, not
        because the data chose it), so no set contains them, for the same reason that
        occupation never appears in notebook 06: it is a descendant of education."""),

    md("""
        ## 4. Interventions are knowledge too: drugs on the Sachs proteins

        The second row of the slide "Expert Knowledge Narrows the Search". Sachs et
        al. (*Science* 2005) measured 11 signalling molecules (9 proteins, plus the
        lipids PIP2 and PIP3) in single T cells, some of them treated with a reagent
        aimed at one signalling molecule. The answer key is a reference network of 20
        edges: the 17 arcs Sachs et al. inferred plus 3 expected arcs they missed (the
        code calls it `consensus`). This
        version of the data has 7,466 cells from nine conditions: the standard
        stimulation (anti-CD3/CD28) alone or with a drug that inhibits or activates
        one signalling molecule, ICAM-2 co-stimulation, and PMA or β2cAMP given
        instead of the standard stimulation. (The full study has five more ICAM-2
        combinations.) pgmpy downloads the data the first time. First, PC on the
        unperturbed cells alone:
    """),
    code('''
        sachs = load_dataset("sachs_mixed")
        proteins = ["raf", "mek", "plc", "pip2", "pip3", "erk", "akt", "pka", "pkc", "p38", "jnk"]
        flags = sachs.interventions.astype(int)  # one indicator column per condition
        drugs = [c for c in flags.columns if c != "cd3_cd28"]  # cd3_cd28 = 1 - pma - b2camp: redundant
        unperturbed = flags[drugs].sum(axis=1) == 0
        consensus = sachs.ground_truth  # reference graph: Sachs et al.'s 17 arcs + 3 they missed

        seen = PC(ci_test="pearsonr", significance_level=0.01, show_progress=False).fit(
            sachs.data.loc[unperturbed, proteins]).causal_graph_
        print(f"{len(sachs.data):,} cells, {unperturbed.sum()} unperturbed; consensus graph: "
              f"{len(consensus.edges())} edges; cells per drug:", flags[drugs].sum().to_dict())
        print("directed:  ", sorted(seen.directed_edges))
        print("undirected:", sorted(seen.undirected_edges))
    '''),
    md("""
        **Joint Causal Inference** (Mooij, Magliacane and Claassen, *JMLR* 2020)
        pools all conditions and adds one indicator column per drug as a *context
        variable*. Nothing measured in a cell decides which drug it received, so the
        indicators have no parents; tiers (drugs first) enforce this. Every edge
        drug → protein is then causal, and the indicators help orient protein edges:
        if a drug moves A and B with `drug ⟂ B | A`, Meek's rule orients
        `drug → A → B`; if a drug moves A but not its neighbour B, then
        `B → A ← drug` is a v-structure. (The 8 drug indicators are mutually exclusive,
        so they are connected among themselves; those edges carry no information.) For
        a fair comparison, PC also runs on all cells *without* the indicators.
    """),
    code('''
        pooled = pd.concat([sachs.data[proteins], flags[drugs]], axis=1)
        drugs_first = ExpertKnowledge(temporal_order=[drugs, proteins])
        jci = PC(ci_test="pearsonr", significance_level=0.01, expert_knowledge=drugs_first,
                 show_progress=False).fit(pooled).causal_graph_  # a few seconds
        alone = PC(ci_test="pearsonr", significance_level=0.01, show_progress=False).fit(
            sachs.data[proteins]).causal_graph_  # all cells, data alone

        for name, graph in [("unperturbed cells", seen), ("all cells, data alone", alone),
                            ("all cells, drugs as knowledge", jci)]:
            arrows = [e for e in graph.directed_edges if set(e) <= set(proteins)]
            print(f"{name:30s} {len(arrows):2d} protein edges directed, "
                  f"{sum(consensus.has_edge(*e) for e in arrows)} as in the consensus")
    '''),
    md("""
        From all cells, data alone orient 15 protein edges, 4 of them as in the
        literature; with the drug indicators PC orients 8, again 4 as in the
        literature. The indicators remove wrong arrows more than they add right ones.
        (From the 853 unperturbed cells alone: 4 directed edges, none as in the
        literature.) The other 4 of the 8 are still wrong: JCI assumes that the
        context variables capture the interventions faithfully, and drugs that hit
        several proteins, nonlinear responses tested with a linear test, and a
        consensus graph that is itself debated all weaken the result. Interventions
        help discovery as far as their assumptions hold.
    """),
    exercise(
        """*(live, 5 min)* Which proteins does each drug move (edges drug → protein in
        `jci`)? Compare with what the drug is known to do.""",
        '''
        known = {"aktinhib": "inhibits Akt", "g0076": "inhibits PKC", "psitect": "inhibits PIP2",
                 "u0126": "inhibits MEK", "ly": "inhibits PI3K (makes PIP3)",
                 "pma": "activates PKC", "b2camp": "activates PKA", "icam2": "co-stimulation"}
        moved = {d: [] for d in drugs}  # <- proteins p with an edge (d, p) in jci.directed_edges
        for d in drugs:
            print(f"{d:9s} {known[d]:27s} moves {moved[d]}")
        ''',
        '''
        known = {"aktinhib": "inhibits Akt", "g0076": "inhibits PKC", "psitect": "inhibits PIP2",
                 "u0126": "inhibits MEK", "ly": "inhibits PI3K (makes PIP3)",
                 "pma": "activates PKC", "b2camp": "activates PKA", "icam2": "co-stimulation"}
        moved = {d: sorted(p for u, p in jci.directed_edges if u == d and p in proteins) for d in drugs}
        for d in drugs:
            print(f"{d:9s} {known[d]:27s} moves {moved[d]}")
        print("children of PKA in the consensus graph:", sorted(consensus.get_children("pka")))
        ''',
        """The drugs act on a molecule's *activity*, not its measured level, so their
        effects show up downstream: the MEK inhibitor U0126 moves Erk, MEK's
        substrate (and also Mek itself, Raf and PKC, plausibly through lost feedback
        from Erk); LY294002 moves Akt; the PKC activator PMA moves
        Raf and PKA, both children of PKC; the PKA activator β2cAMP moves Mek and Jnk,
        two of PKA's six children in the consensus graph (and PKC). The Akt inhibitor
        moves PIP3, not Akt. And Gö6976 (column `g0076`) moves 7 of the 11 molecules:
        real drugs are rarely surgical. Mooij et al. (JMLR 2020) use U0126's rise in
        Raf as evidence against the consensus graph itself."""),

    md("""
        ## 5. Expert in the loop

        PC took the knowledge up front, as tiers. `ExpertInLoop` asks for it only
        where the data need it, one pair at a time (slide "Expert in the Loop: Data
        Propose, an Expert Orients"; Ankan and Textor, UAI 2025). In each round it
        tests every pair of variables given the current graph, takes the strongest
        association the graph does not explain, and asks an expert which way the
        arrow points. It stops when the graph explains every association. The expert
        can answer "don't know"; the pair is then left out.

        Our expert knows only the time order, and does not know within a tier. The
        tests are Pearson's partial correlation, as for PC above, with a threshold of
        $|r| \\geq 0.1$ on the test's effect size, so negative associations count too
        (sex and marriage, $r = -0.42$).
    """),
    code('''
        class TimeOrderExpert:
            """Orients one pair the way an expert who knows only the tiers would."""

            def __init__(self, wrong=()):
                self.wrong = {frozenset(edge): edge for edge in wrong}  # answers the expert gets wrong
                self.answers = []

            def fit(self, X):
                u, v = X.columns
                answer = self.wrong.get(frozenset((u, v)))
                if answer is None and rank[u] != rank[v]:
                    answer = (u, v) if rank[u] < rank[v] else (v, u)
                self.answers.append((u, v, answer))
                self.causal_graph_ = DAG([answer] if answer else [])
                self.causal_graph_.add_nodes_from([u, v])
                return self


        def expert_in_loop(expert):
            return ExpertInLoop(pairwise_estimator=expert, ci_test="pearsonr",
                                effect_size_threshold=0.1, show_progress=False).fit(census).causal_graph_


        expert = TimeOrderExpert()
        loop_graph = expert_in_loop(expert)
        print(f"asked {len(expert.answers)} of {comb(census.shape[1], 2)} pairs:")
        for u, v, answer in expert.answers:
            print(f"  {u} - {v}: " + (f"{answer[0]} -> {answer[1]}" if answer else "don't know"))
        print(f"{len(loop_graph.edges())} edges; against time:", against_time(loop_graph))
    '''),
    md("""
        **A language model as the expert** *(optional: needs `pip install litellm` and
        an API key)*. pgmpy's `LLMPairwise` asks a language model, through LiteLLM,
        which of two variables causes the other (slide "A Language Model as the
        Expert"). It sees only the names and the descriptions below, never the data,
        and it always picks a direction: it cannot answer "don't know". Set
        `USE_LLM = True` with `litellm` installed and a provider key (for the default
        model, `GEMINI_API_KEY`; see the LiteLLM documentation for others), then
        compare its graph with `loop_graph`.
    """),
    code('''
        USE_LLM = False  # True sends the variable descriptions below to the language model
        descriptions = {
            "Age": "age in years", "Sex": "whether the person is female",
            "Race": "whether the person is white",
            "Native": "whether the person was born in the United States",
            "Education": "years of education", "Married": "whether the person is married",
            "Hours": "hours worked per week", "Income": "whether the person earns more than $50K a year"}
        if USE_LLM:
            llm = LLMPairwise(descriptions=descriptions, llm_kwargs={"temperature": 0})
            llm_graph = expert_in_loop(llm)
            print(f"{len(llm_graph.edges())} edges; against time:", against_time(llm_graph))
            print("only in the language model's graph:", sorted(set(llm_graph.edges()) - set(loop_graph.edges())))
        else:
            print("Set USE_LLM = True to ask a language model.")
    '''),
    exercise(
        """*(live, 5 min)* Make the expert give one wrong answer: income causes
        marriage (`("Income", "Married")`). Does the loop object? Which other
        arrows change? (slide "One Wrong Answer Changes the Graph")""",
        '''
        wrong = []  # <- [("Income", "Married")]
        wrong_graph = expert_in_loop(TimeOrderExpert(wrong=wrong))
        print("wrong:", ", ".join(f"{u} -> {v}" for u, v in wrong))
        print("only with the wrong answer:", [f"{u} -> {v}" for u, v in sorted(set(wrong_graph.edges()) - set(loop_graph.edges()))])
        print("only with the right answer:", [f"{u} -> {v}" for u, v in sorted(set(loop_graph.edges()) - set(wrong_graph.edges()))])
        ''',
        '''
        wrong = [("Income", "Married")]
        wrong_graph = expert_in_loop(TimeOrderExpert(wrong=wrong))
        print("wrong:", ", ".join(f"{u} -> {v}" for u, v in wrong))
        print("only with the wrong answer:", [f"{u} -> {v}" for u, v in sorted(set(wrong_graph.edges()) - set(loop_graph.edges()))])
        print("only with the right answer:", [f"{u} -> {v}" for u, v in sorted(set(loop_graph.edges()) - set(wrong_graph.edges()))])
        ''',
        """The loop accepts the wrong arrow: for the pair alone, either direction
        explains the association between marriage and income equally well. The wrong
        answer also changes the next rounds. With Married -> Income, the path Sex ->
        Married -> Income explained why sex and income are associated. With the arrow
        reversed, Married is a collider, Sex -> Married <- Income: the graph now claims
        that sex and income are independent, and the data reject that. The loop does
        not undo the wrong answer; it adds Sex -> Income to explain the association.
        A wrong direction can leave a trace in the data, but the loop repairs around
        it; an intervention can catch it: the next section."""),

    md("""
        ## 6. A hidden common cause: TPX2 and NUF2

        Notebook 01 found TPX2 and NUF2 correlated in the control cells, yet
        silencing either one leaves the other unchanged (slide "Two Knockdowns
        Disagree About One Arrow"). Both are G2/M cell-cycle genes (Tirosh et al.,
        *Science* 2016): they rise and fall with the phase of the cell cycle, which
        nobody measured. Treat each knockdown as a context variable, as in JCI, and
        look at four independences. (`../appendix/07_gene_knockdowns.ipynb` works
        through this pair with the knockdowns in more detail.)
    """),
    code('''
        pair = cells[cells.knockdown.isin(["none", "TPX2", "NUF2"])]
        print(pair.knockdown.value_counts().to_dict(),
              f"| r(TPX2, NUF2) in control cells = {control.TPX2.corr(control.NUF2):.2f}")
        kd_pair = pd.DataFrame({"silence_TPX2": (pair.knockdown == "TPX2").astype(int),
                                "silence_NUF2": (pair.knockdown == "NUF2").astype(int),
                                "TPX2": pair.TPX2, "NUF2": pair.NUF2})
        test = Pearsonr(data=kd_pair)
        for x, y, z in [("silence_TPX2", "NUF2", []), ("silence_TPX2", "NUF2", ["TPX2"]),
                        ("silence_NUF2", "TPX2", []), ("silence_NUF2", "TPX2", ["NUF2"])]:
            independent = test(X=x, Y=y, Z=z, significance_level=0.01)
            print(f"{x} ⟂ {y} | {z}: {independent} (r = {test.statistic_:+.3f}, p = {test.p_value_:.2g})")
    '''),
    md("""
        Silencing TPX2 leaves NUF2 alone, but given TPX2 the two are dependent:
        the pattern of a collider, silence_TPX2 → TPX2 ← NUF2. The NUF2 knockdown
        shows the mirror image, silence_NUF2 → NUF2 ← TPX2. (Strictly, because the two
        knockdown flags are mutually exclusive and weakly dependent, $r = -0.027,
        p = 0.005$, the marginal test `silence_TPX2 ⟂ NUF2` passes here only because
        the knockdown arms are a small share of the pooled cells; conditioning on
        `silence_NUF2` closes that design path.) The two conclusions point the
        TPX2-NUF2 edge in opposite directions.
    """),
    exercise(
        """*(live, 4 min)* Run PC with the knockdowns in the first tier. Which way
        does it orient the TPX2-NUF2 edge? Is that direction consistent with both
        knockdowns?""",
        '''
        knockdowns_first = None  # <- ExpertKnowledge(temporal_order=[[knockdowns], [genes]])
        found = PC(ci_test="pearsonr", significance_level=0.01, expert_knowledge=knockdowns_first,
                   show_progress=False).fit(kd_pair).causal_graph_
        print(sorted(found.directed_edges), sorted(found.undirected_edges))
        ''',
        '''
        knockdowns_first = ExpertKnowledge(temporal_order=[["silence_TPX2", "silence_NUF2"],
                                                           ["TPX2", "NUF2"]])
        found = PC(ci_test="pearsonr", significance_level=0.01, expert_knowledge=knockdowns_first,
                   show_progress=False).fit(kd_pair).causal_graph_
        print("directed:  ", sorted(found.directed_edges))
        print("undirected:", sorted(found.undirected_edges))
        ''',
        """PC keeps one of the two colliders and reports NUF2 → TPX2. But silencing
        NUF2 does not change TPX2 (silence_NUF2 ⟂ TPX2, p = 0.72 above), so that arrow
        is refuted by the experiment, and the opposite arrow is refuted by the TPX2
        knockdown (p = 0.81). No
        DAG over these four variables fits all four tests. (The undirected edge
        between the two knockdown flags reflects the design: a cell has at most one
        knockdown.)"""),
    md("""
        A hidden common cause fits all four tests: TPX2 ← cell-cycle phase → NUF2.
        PC assumes every common cause is measured. **FCI** (Fast Causal Inference;
        slide "FCI: Discovery That Allows Hidden Causes") does not: its output marks
        each edge end with what the data can say, and on these data (with randomized
        exogenous knockdowns) it would report TPX2 ↔ NUF2, "a hidden common cause, no
        effect either way", alongside the design edge between the two knockdown flags.
        FCI is not in pgmpy yet.
    """),

    md("""
        ## 7. Validating the learned graph

        Where a graph came from does not change how we check it (slide "The Same
        Checks for Any Graph"). Against data: the independences it implies, all at
        once with Fisher's C, and its score on held-out data. Notebook 03 ran these
        checks on the hand-drawn income graph (three implied independences fail, and
        Age → Occupation is missing). Here we check the learned gene network, next to
        the graph of **hill climbing**, a score-based learner that adds, removes and
        reverses edges as long as BIC improves, fitted to the same 3,000 cells. Both
        are scored on 3,000 held-out control cells: BIC (log-likelihood minus a
        penalty for the number of parameters; higher is better) and Fisher's C.
    """),
    code('''
        held_out = control.drop(sample.index).sample(3000, random_state=1)
        hill = HillClimbSearch(scoring_method="bic-g", return_type="dag", show_progress=False).fit(sample)
        climbed = hill.causal_graph_
        print(f"PC {len(learned.edges())} edges, hill climbing {len(climbed.edges())} edges")
        for name, est in [("PC", pc), ("hill climbing", hill)]:
            fisher = est.score(X=held_out, metric=FisherC(ci_test="pearsonr", show_progress=False))
            print(f"{name:14s} BIC {est.score(X=held_out, metric='structure_score'):,.0f}, "
                  f"Fisher's C p = {fisher:.3f}")
    '''),
    md("""
        BIC prefers hill climbing (-21,062 against -21,138 for PC), and Fisher's C
        rejects both graphs ($p < 0.001$), as expected with a hidden common cause
        such as the cell-cycle phase.
    """),
    exercise(
        """*(take-home)* pgmpy's default `score(X=...)` is the correlation score: the
        F1 of the pairs the graph marginally d-connects against the pairs correlated in
        the data, each pair tested on its own. Add the empty graph (no edges) as a
        baseline: what does each metric reward?""",
        '''
        candidates = {"PC": learned, "hill climbing": climbed}  # <- add an empty DAG on `genes`
        for name, g in candidates.items():
            print(f"{name:14s} correlation score {CorrelationScore().evaluate(X=held_out, causal_graph=g):.3f}, "
                  f"BIC {StructureScore('bic-g').evaluate(X=held_out, causal_graph=g):,.0f}")
        ''',
        '''
        empty = DAG()
        empty.add_nodes_from(genes)
        candidates = {"PC": learned, "hill climbing": climbed, "empty": empty}
        for name, g in candidates.items():
            print(f"{name:14s} correlation score {CorrelationScore().evaluate(X=held_out, causal_graph=g):.3f}, "
                  f"BIC {StructureScore('bic-g').evaluate(X=held_out, causal_graph=g):,.0f}")
        ''',
        """Both prefer hill climbing: BIC (it optimized BIC on similar cells) and the
        correlation score (0.87, PC 0.75). The empty graph scores 0: it connects no
        pair, so it finds none of the correlated ones. Because the correlation score
        tests each pair without conditioning, a dense graph that connects everything
        loses little; the independences that tell the graphs apart are never
        checked. Data metrics check fit, not causal direction; the knockdowns below
        do."""),
    md("""
        **Against interventions** (slide "Scores Can Disagree with Interventions").
        A learned graph makes a causal prediction: silencing gene A changes its
        **descendants**. The knockdown cells show what actually responds. We call a
        gene a responder if its mean log-expression in the knockdown cells differs
        from the control cells with a Welch t statistic beyond ±5.
    """),
    code('''
        observed = {}
        for kd in genes:
            t = stats.ttest_ind(cells[cells.knockdown == kd][genes], control, equal_var=False).statistic
            observed[kd] = {g for g, v in zip(genes, t) if g != kd and abs(v) > 5}
        predicted = {kd: nx.descendants(learned, kd) for kd in genes}
        predicted_hill = {kd: nx.descendants(climbed, kd) for kd in genes}


        def scorecard(pred):
            """Predicted responders confirmed by the knockdown cells, per group of knockdowns."""
            for name, kds in [("cell cycle", cell_cycle), ("ribosome", ribosome), ("all", genes)]:
                hits = sum(len(pred[k] & observed[k]) for k in kds)
                n_pred = sum(len(pred[k]) for k in kds)
                print(f"  {name:10s} knockdowns: {hits:3d} of {n_pred:3d} predicted responders confirmed"
                      + (f" ({hits / n_pred:.0%})" if n_pred else ""))


        base = sum(len(observed[k]) for k in genes) / (len(genes) * (len(genes) - 1))
        print(f"base rate: {base:.0%} of (knockdown, gene) pairs respond")
        print("PC graph:")
        scorecard(predicted)
        print("hill climbing:")
        scorecard(predicted_hill)
        print("TPX2 knockdown, predicted:", sorted(predicted["TPX2"]), "observed:", sorted(observed["TPX2"]))
    '''),
    md("""
        The knockdowns reverse the verdict of BIC: PC's predictions are confirmed for
        30 of 75 (40%, against a base rate of 26%), hill climbing's for 34 of 145
        (23%), below the base rate. None of PC's 32 predictions for cell-cycle
        knockdowns holds.
    """),
    exercise(
        """*(live, 5 min)* Compare with a non-causal baseline, the *seeing*
        prediction: genes correlated with A in the control cells ($|r| > 0.2$)
        respond when A is silenced. Which prediction does better, and where does each
        fail?""",
        '''
        r = control.corr()
        correlated = {kd: set() for kd in genes}  # <- genes with |r| > 0.2, excluding kd itself
        print("correlation:")
        scorecard(correlated)
        ''',
        '''
        r = control.corr()
        correlated = {kd: {g for g in genes if g != kd and abs(r.loc[kd, g]) > 0.2} for kd in genes}
        print("correlation:")
        scorecard(correlated)
        within = {k: len(observed[k] & set(ribosome)) for k in ribosome}
        print(f"ribosome knockdowns: {sum(within.values())} of {len(ribosome) * (len(ribosome) - 1)} "
              f"ribosomal pairs respond; per knockdown: {within}")
        ''',
        """Correlation beats both graphs: 55 of 104 (53%). It and the PC graph both
        fail completely on the cell-cycle genes: each predicts 32 responders to
        cell-cycle knockdowns, and none of them responds. These genes rise and fall
        together with the phase of the cell cycle, a hidden common cause that is not
        in the data, so PC turns their correlations into edges (the TPX2-NUF2 pair of
        section 6). On the ribosome both do well (graph: 30 of 43; correlation: 55 of
        72), but so would a guess: 65 of the 90 ribosomal pairs respond, because
        silencing any small-subunit protein (RPS) lowers all nine other ribosomal
        genes. That means at least $65 - 45 = 20$ pairs respond in *both* directions
        (cyclic co-dependence in ribosome assembly). No 10-node DAG can have more than
        $\\binom{10}{2} = 45$ ancestor–descendant pairs (and PC's 43 depends slightly
        on which of its 144 equivalent DAGs `return_type="dag"` chose), whereas
        symmetric correlation predicts both directions. A better
        score is not a more accurate graph, and causal methods need not beat
        non-causal ones on real data: check against interventions, not only
        scores."""),

    md("""
        ## 8. With a reference graph: the Sachs proteins *(take-home)*

        When a trusted reference graph exists (a simulation, or here the Sachs
        consensus), compare edges as well (a note of the slide "The Same Checks for
        Any Graph"): the structural Hamming distance (SHD: edge insertions,
        deletions and reversals) and confusion matrices for adjacencies and
        orientations. Every pgmpy discovery estimator has both kinds of check:
        `.score(true_graph=...)` against a reference graph and `.score(X=...)`
        against data (section 7), each with a `metric` argument.
    """),
    code('''
        observational = PC(ci_test="pearsonr", significance_level=0.01, return_type="dag",
                           show_progress=False).fit(sachs.data.loc[unperturbed, proteins])
        print("SHD to the consensus graph:", observational.score(true_graph=consensus))  # default metric
        adjacency = observational.score(true_graph=consensus, metric="adjacency_confusion_matrix")
        print(adjacency["cm"].to_string())
    '''),
    md("""
        `score(true_graph=...)` needs the same nodes in both graphs, and
        `OrientationConfusionMatrix` needs DAGs (SHD accepts PDAGs too in pgmpy dev).
        For the three graphs of section 4 we keep the protein part and orient their
        undirected edges arbitrarily with `to_dag()` (note that for DAGs, orientation
        precision and recall are equal because both restrict to shared adjacencies):
    """),
    code('''
        def protein_dag(pdag):
            dag = pdag.to_dag()
            sub = DAG(dag.subgraph(proteins).edges())
            sub.add_nodes_from(proteins)
            return sub


        rows = {}
        for name, graph in [("unperturbed cells", seen), ("all cells, data alone", alone),
                            ("all cells, drugs as knowledge", jci)]:
            g = protein_dag(graph)
            adj = AdjacencyConfusionMatrix().evaluate(true_causal_graph=consensus, est_causal_graph=g)
            ori = OrientationConfusionMatrix().evaluate(true_causal_graph=consensus, est_causal_graph=g)
            rows[name] = {"SHD": SHD().evaluate(true_causal_graph=consensus, est_causal_graph=g),
                          "adj. precision": adj["precision"], "adj. recall": adj["recall"],
                          "orient. precision": ori["precision"], "orient. recall": ori["recall"]}
        print(pd.DataFrame(rows).T.round(2).astype({"SHD": int}).to_string())
    '''),
    md("""
        The graphs from the unperturbed cells and from JCI find 6-7 of the 20
        consensus edges with few false ones; pooling all cells without the indicators
        finds 8, but at an adjacency precision of 0.47. The orientation scores count
        only the edges a graph shares with the consensus. Of those, the graph with the
        drug indicators points 0.67 the consensus way, the graph from all cells
        without them 0.50, and the graph from the unperturbed cells 0.29 (after
        `to_dag()` has oriented its 3 undirected edges arbitrarily): as in section 4,
        the indicators remove wrong arrows.
    """),

    md("""
        ## 9. Discovery in a scikit-learn pipeline *(take-home)*

        pgmpy's discovery algorithms are scikit-learn estimators (slide
        "Discovery Inside a scikit-learn Pipeline" in `appendix/backup_slides.tex`): `fit`, `score`,
        `get_params`/`set_params`, `clone`. They can be the last step of a
        `Pipeline` and be tuned with `GridSearchCV`, which scores each candidate on
        held-out folds. The raw Sachs intensities (`sachs_continuous`, same cells before
        the pre-jittering/scaling of `sachs_mixed`, so edge counts at a given $\\alpha$
        differ slightly) are skewed, so the pipeline log-transforms them before PC.
    """),
    code('''
        raw = load_dataset("sachs_continuous").data.loc[unperturbed.values]
        pipe = Pipeline([("log", FunctionTransformer(np.log)),
                         ("pc", PC(ci_test="pearsonr", return_type="dag", show_progress=False))])
        search = GridSearchCV(pipe, {"pc__significance_level": [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2]},
                              cv=KFold(5, shuffle=True, random_state=0))  # default score: correlation score
        search.fit(raw)
        for alpha, mean_score in zip(search.cv_results_["param_pc__significance_level"],
                                     search.cv_results_["mean_test_score"]):
            print(f"alpha {alpha:<7} mean held-out correlation score {mean_score:.3f}")
        print("selected:", search.best_params_,
              "| SHD to consensus:", search.best_estimator_[-1].score(true_graph=consensus))
    '''),
    exercise(
        """*(take-home)* Tune with held-out BIC instead (a custom scorer using
        `StructureScore('bic-g')`; unlike a goodness-of-fit p-value such as Fisher's C,
        BIC is a proper penalized log-likelihood score for model selection), and
        compute the SHD to the consensus graph for every significance level. Does the
        data metric pick the graph closest to the consensus? (`Pipeline.score` does not
        pass a `metric` on to PC, so call the last step directly.)""",
        '''
        def bic_scorer(estimator, X, y=None):
            Xt = estimator[:-1].transform(X)  # everything before PC
            return estimator[-1].score(X=Xt)  # <- metric="structure_score"

        search_b = GridSearchCV(pipe, {"pc__significance_level": [1e-4, 1e-2, 0.2]},
                                cv=KFold(5, shuffle=True, random_state=0), scoring=bic_scorer).fit(raw)
        print("selected:", search_b.best_params_)
        ''',
        '''
        def bic_scorer(estimator, X, y=None):
            Xt = estimator[:-1].transform(X)  # everything before PC
            return estimator[-1].score(X=Xt, metric="structure_score")

        levels = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2]
        search_b = GridSearchCV(pipe, {"pc__significance_level": levels},
                                cv=KFold(5, shuffle=True, random_state=0), scoring=bic_scorer).fit(raw)
        print("selected:", search_b.best_params_)
        for alpha, mean_bic in zip(levels, search_b.cv_results_["mean_test_score"]):
            fitted = pipe.set_params(pc__significance_level=alpha).fit(raw)
            print(f"alpha {alpha:<7} mean held-out BIC {mean_bic:8,.1f}, "
                  f"{len(fitted[-1].causal_graph_.edges())} edges, "
                  f"SHD {fitted[-1].score(true_graph=consensus)}")
        ''',
        """Both scorers select the smallest significance level (0.0001; it ties with
        0.001, and `GridSearchCV` keeps the first), the sparsest graph. The SHD to the
        consensus graph hardly changes along the grid (16 to 19): held-out data
        metrics can tune *how many* edges to keep, but they cannot tell which way the
        arrows point. The same lesson as in section 7."""),

    md("""
        ## 10. When the data hide an arrow: faithfulness *(take-home)*

        PC removes an edge when the test finds independence. That assumes a real arrow
        always shows up as a dependence (*faithfulness*). It can fail: the pill raises
        the risk of thrombosis directly, and lowers it by preventing pregnancy, which
        itself raises the risk (G. Hesslow, *Philosophy of Science* 1976; slide "No
        Correlation Does Not Mean No Arrow" in `appendix/backup_slides.tex`). The numbers below are made up so that
        the two paths cancel.
    """),
    exercise(
        """*(take-home)* Is pill use associated with thrombosis overall? And among women
        who are not pregnant?""",
        '''
        rng = np.random.default_rng(2)
        n = 2_000_000
        pill = rng.random(n) < 0.5
        pregnant = rng.random(n) < 0.40 - 0.35*pill                 # the pill prevents pregnancy
        thrombosis = rng.random(n) < 0.010 + 0.014*pill + 0.040*pregnant

        print(f"overall: {thrombosis[pill].mean():.4f} vs {thrombosis[~pill].mean():.4f}")
        # Exercise: the same comparison among women who are not pregnant
        ''',
        '''
        rng = np.random.default_rng(2)
        n = 2_000_000
        pill = rng.random(n) < 0.5
        pregnant = rng.random(n) < 0.40 - 0.35*pill                 # the pill prevents pregnancy
        thrombosis = rng.random(n) < 0.010 + 0.014*pill + 0.040*pregnant

        print(f"overall: {thrombosis[pill].mean():.4f} vs {thrombosis[~pill].mean():.4f}")
        print(f"not pregnant: {thrombosis[pill & ~pregnant].mean():.4f} "
              f"vs {thrombosis[~pill & ~pregnant].mean():.4f}")
        ''',
        """Overall the risks are equal (about 0.026): the direct effect (+0.014) and the
        effect through pregnancy ($-0.35 \\times 0.04 = -0.014$) cancel, so PC would
        drop the edge Pill → Thrombosis (and because `Pregnancy` is not in the
        separating set `{}`, PC would even orient a false collider
        `Pill → Pregnancy ← Thrombosis`!). Among non-pregnant women the pill more than
        doubles the risk (0.024 vs 0.010). Exact cancellations are rare, but near
        cancellations with small samples are not: a missing edge in a learned graph
        is a claim to check, like any other."""),

    md("""
        ## Take-home

        * Data alone give a class of graphs: which variables are linked, not always
          which way. Graphs that fit the data equally well can answer a "what if?"
          question differently.
        * Knowledge orients what the data cannot: time order, interventions as
          context variables, an expert in the loop. The loop does not reject a wrong
          direction from the expert; it adds arrows to fit around it.
        * Two knockdowns that orient one edge both ways point to a hidden common
          cause; PC must pick a direction, FCI would report the hidden cause.
        * Check any graph, learned or drawn by hand, against data and, when we have
          them, against interventions: the better score need not be the better
          causal graph.

        Next, notebook 05 gives the learned gene network its parameters (one
        regression per gene) and tests its knockdown predictions.
    """),
]
