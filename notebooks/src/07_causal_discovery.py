"""Notebook 07 (section 7, Causal Discovery).

About 30 minutes of hands-on (sections 6 and 8 are take-home). The second and
third routes to a causal graph: from data (PC on unperturbed cells) and
combined with knowledge (temporal tiers on the census data, and an expert, or a
language model, in the loop). Then interventional
data in discovery (Joint Causal Inference on the Sachs conditions), a hidden
common cause that PC cannot represent (TPX2 and NUF2), validation metrics with
and without a reference graph, the knockdown check of the learned gene network,
and discovery inside a scikit-learn pipeline.
"""
from _cells import code, exercise, md

TITLE = "Causal Discovery"
ABOUT = """
When no one can draw the graph, learn it from data. We learn a gene network from
unperturbed cells, add domain knowledge and interventional data to causal
discovery (two graphs of the Whickham women show why data alone are not
enough), put an expert (or a language model) in the loop, meet a hidden
common cause that discovery must allow for, validate
graphs with pgmpy's metrics, check the gene network against knockdown
cells, and tune discovery in a scikit-learn pipeline. About 30 minutes:
exercises marked *live* are done in the session, *take-home* ones (including
sections 6 and 8) later.
"""

CELLS = [
    code('''
        import networkx as nx
        import numpy as np
        import pandas as pd
        from scipy import stats

        from pgmpy.base import DAG
        from pgmpy.causal_discovery import PC, ExpertInLoop, ExpertKnowledge, HillClimbSearch, LLMPairwise
        from pgmpy.ci_tests import Pearsonr
        from pgmpy.datasets import load_dataset
        from pgmpy.metrics import (SHD, AdjacencyConfusionMatrix, CorrelationScore, FisherC,
                                   OrientationConfusionMatrix, StructureScore)
    '''),
    md("The census and knockdown data, prepared as in notebook 05:"),
    code('''
        a = load_dataset("adult").data
        income = pd.DataFrame({
            "Age": a["age"], "Sex": (a["sex"] == "Female").astype(int),
            "Race": (a["race"] == "White").astype(int),
            "Native": (a["nat-count"] == "United-States").astype(int),
            "Education": a["educ-num"],
            "Married": (a["mar-stat"] == "Married-civ-spouse").astype(int),
            "Hours": a["hrs-wk"], "Income": (a["Income"] == ">50K").astype(int)})

        cells = pd.read_csv("../data/k562_genes.csv")
        genes = [c for c in cells.columns if c != "knockdown"]
        cell_cycle, ribosome = genes[:9], genes[9:]
        control = cells[cells.knockdown == "none"][genes]
        print(len(income), len(control))
    '''),

    md("""
        ## 1. From data: a gene network from unperturbed cells

        No one can draw the gene network by hand, so we learn it with the PC
        algorithm: start from a complete graph, delete every edge whose endpoints
        are independent given some set of other genes, then orient what the
        independences allow. We use only the **control cells**; the knockdown cells
        are kept aside to check the result. PC takes about a second on 3,000 of the
        10,691 control cells (a few seconds on all of them, where even very weak
        dependences pass the test and the graph gets denser).
    """),
    code('''
        sample = control.sample(3000, random_state=0)
        pc = PC(ci_test="pearsonr", significance_level=0.001, max_cond_vars=3,
                return_type="dag", show_progress=False)
        learned = pc.fit(sample).causal_graph_


        def group(gene):
            return "cell cycle" if gene in cell_cycle else "ribosome"


        print(f"{len(learned.edges())} edges among {len(genes)} genes")
        print(pd.Series([f"{group(u)} -> {group(v)}" for u, v in learned.edges()])
              .value_counts().to_string())
    '''),
    md("""
        The learned graph splits into the two groups: cell-cycle genes connect to
        cell-cycle genes and ribosomal genes to ribosomal genes, with no edge between
        them. `return_type="dag"` picks one graph of the Markov equivalence class;
        `return_type="pdag"` leaves undirected the edges whose direction the data
        cannot determine (the slide "From Data: Causal Discovery" draws this PDAG).
        Section 6 compares this graph with one learned by a different algorithm.
    """),
    code('''
        pdag = PC(ci_test="pearsonr", significance_level=0.001, max_cond_vars=3,
                  return_type="pdag", show_progress=False).fit(sample).causal_graph_
        print(f"{len(pdag.undirected_edges)} of {len(learned.edges())} edges undirected")
    '''),
    md("""
        **Two graphs, one table** (the slide "Same
        Data, Two Graphs, Two Answers"): the Whickham women of notebook 03, with the
        arrow between age and smoking drawn both ways. Every pair of variables is
        joined in both graphs, so both fit the data equally well. Ask both a rung-2
        question: if every woman smoked, what share would die?
    """),
    code('''
        from pgmpy.inference import CausalInference, VariableElimination
        from pgmpy.models import DiscreteBayesianNetwork

        w = pd.read_csv("../data/whickham.csv")  # counts by smoker, age group, died
        women = w.loc[w.index.repeat(w.n)].drop(columns="n").reset_index(drop=True)
        graphs = {"age -> smoker": [("age", "smoker"), ("age", "died"), ("smoker", "died")],
                  "smoker -> age": [("smoker", "age"), ("age", "died"), ("smoker", "died")]}
        models = {}
        for name, edges in graphs.items():
            models[name] = DiscreteBayesianNetwork(edges)
            models[name].fit(women)
            q = CausalInference(models[name]).query(["died"], do={"smoker": 1}, show_progress=False)
            print(f"{name}: P(died | do(smoker = 1)) = {q.get_value(died=1):.3f}")
        joints = [VariableElimination(m).query(["age", "smoker", "died"], show_progress=False)
                  for m in models.values()]
        print(f"largest difference in P(age, smoker, died): "
              f"{abs(joints[0].values - joints[1].values).max():.3f}")
    '''),
    md("""
        The same joint distribution, two answers: 0.31 if age decides who smokes,
        0.24 if smoking decided age. No amount of data can choose between the two
        graphs; knowledge can, since smoking does not change a woman's age. Section 2
        adds knowledge of this kind to discovery.
    """),
    md("""
        ## 2. Combining knowledge and data: the census

        Causal discovery on the census variables, first from data alone. Domain
        knowledge we are sure of: sex, race, country of birth and age come first;
        education comes before marriage and working hours; income comes last.
        (Occupation is left out here: the linear CI test needs numeric columns.)
    """),
    code('''
        numeric = income
        tiers = [["Sex", "Race", "Native", "Age"], ["Education"], ["Married", "Hours"], ["Income"]]
        rank = {v: i for i, tier in enumerate(tiers) for v in tier}


        def against_time(graph):
            """Directed edges that point from a later tier to an earlier one."""
            return sorted((u, v) for u, v in graph.edges() if rank[u] > rank[v])


        data_only = PC(ci_test="pearsonr", significance_level=0.01, return_type="dag",
                       show_progress=False).fit(numeric).causal_graph_
        print(f"{len(data_only.edges())} edges; against time:", against_time(data_only))
    '''),
    exercise(
        """*(live, 5 min)* Give PC the tiers as `ExpertKnowledge(temporal_order=tiers)`.
        Which edges change?""",
        '''
        knowledge = None  # <- ExpertKnowledge(temporal_order=tiers)
        combined = PC(ci_test="pearsonr", significance_level=0.01, return_type="dag",
                      expert_knowledge=knowledge, show_progress=False).fit(numeric).causal_graph_
        print(f"{len(combined.edges())} edges; against time:", against_time(combined))
        ''',
        '''
        knowledge = ExpertKnowledge(temporal_order=tiers)
        combined = PC(ci_test="pearsonr", significance_level=0.01, return_type="dag",
                      expert_knowledge=knowledge, show_progress=False).fit(numeric).causal_graph_
        print(f"{len(combined.edges())} edges; against time:", against_time(combined))
        print("only with knowledge:", sorted(set(combined.edges()) - set(data_only.edges())))
        print("only from data:     ", sorted(set(data_only.edges()) - set(combined.edges())))
        ''',
        """From data alone, 4 of the 16 edges run backwards in time: working hours
        causing education and sex, income causing marriage and race. The data fix which
        variables are adjacent far better than which way the arrows point. With the
        tiers, none of the 19 edges points back in time. The knowledge also changes which
        variables PC conditions on, so the set of edges changes, not only their
        directions. Discovery proposes, the expert decides."""),
    exercise(
        """*(take-home)* Does the learned graph agree with the hand-drawn income
        graph about what to adjust for? Find the adjustment sets for the effect of
        Education on Income in `combined`.""",
        '''
        from pgmpy.identification import Adjustment

        census_graph = DAG(list(combined.edges()), roles={"exposures": "Education", "outcomes": "Income"})
        print("parents of Education: ", sorted(census_graph.get_parents("Education")))
        print("children of Education:", sorted(census_graph.get_children("Education")))
        # Exercise: Adjustment(variant="all").identify(census_graph)
        ''',
        '''
        from pgmpy.identification import Adjustment

        census_graph = DAG(list(combined.edges()), roles={"exposures": "Education", "outcomes": "Income"})
        print("parents of Education: ", sorted(census_graph.get_parents("Education")))
        print("children of Education:", sorted(census_graph.get_children("Education")))
        adjustment_sets, _ = Adjustment(variant="all").identify(census_graph)
        print("adjustment sets:", [s.get_role("adjustment") for s in adjustment_sets])
        ''',
        """The learned graph gives {Age, Race, Native}, {Age, Sex, Race} and {Age, Sex,
        Race, Native}: age, as in the hand-drawn graph of notebook 06, plus race and
        country of birth, which that graph left out. Working hours and marital status
        are children of education here (because the tiers put them after education,
        not because the data chose it), so no set contains them: the same rule that
        keeps occupation out in notebook 09. Notebook 10 estimates the effect with
        {Age, Sex, Race, Native}. (Occupation is categorical and not in this numeric
        extract.)"""),

    md("""
        ## 3. Expert in the loop

        PC asked for the time order up front. `ExpertInLoop` asks one pair at a
        time instead (Ankan and Textor, UAI 2025). In each round it tests every
        pair of variables given the current graph, takes the strongest association
        the graph does not explain, and asks an expert which way the arrow points.
        It stops when the graph explains every association. The expert can answer
        "don't know"; the pair is then left out.

        Our expert knows only the time order, and does not know within a tier. The
        tests are Pillai's trace, as in notebook 06; for two variables it is the
        squared correlation, so a threshold of 0.01 means |r| of at least 0.1. Each
        run takes about a minute.
    """),
    code('''
        from math import comb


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
            return ExpertInLoop(pairwise_estimator=expert, ci_test="pillai", effect_size_threshold=0.01,
                                show_progress=False).fit(numeric).causal_graph_


        expert = TimeOrderExpert()
        loop_graph = expert_in_loop(expert)
        print(f"asked {len(expert.answers)} of {comb(numeric.shape[1], 2)} pairs:")
        for u, v, answer in expert.answers:
            print(f"  {u} - {v}: " + (f"{answer[0]} -> {answer[1]}" if answer else "don't know"))
        print(f"{len(loop_graph.edges())} edges; against time:", against_time(loop_graph))
    '''),
    exercise(
        """*(live, 5 min)* Make the expert give one wrong answer: income causes
        marriage (`("Income", "Married")`). Does the loop object? Which other
        arrows change?""",
        '''
        wrong = []  # <- [("Income", "Married")]
        wrong_graph = expert_in_loop(TimeOrderExpert(wrong=wrong))
        print("wrong:", ", ".join(f"{u} -> {v}" for u, v in wrong))
        ''',
        '''
        wrong = [("Income", "Married")]
        wrong_graph = expert_in_loop(TimeOrderExpert(wrong=wrong))
        print("wrong:", ", ".join(f"{u} -> {v}" for u, v in wrong))
        print("only with the wrong answer:", [f"{u} -> {v}" for u, v in sorted(set(wrong_graph.edges()) - set(loop_graph.edges()))])
        print("only with the right answer:", [f"{u} -> {v}" for u, v in sorted(set(loop_graph.edges()) - set(wrong_graph.edges()))])
        ''',
        """The loop accepts the wrong arrow: either direction explains the
        association between marriage and income equally well, so the data cannot
        object. The wrong answer also changes the next rounds. With Married ->
        Income, the path Sex -> Married -> Income explained why sex and income are
        associated. With the arrow reversed, Married is a common effect of sex and
        income and passes nothing on, so the loop adds Sex -> Income. The data check
        which pairs are linked; the expert alone decides the directions, so wrong
        answers stay until an intervention or another expert catches them."""),

    md("""
        **A language model as the expert** *(optional: needs an API key)*. pgmpy's
        `LLMPairwise` asks a language model, through LiteLLM, which of two
        variables causes the other. It sees only the names and the descriptions
        below, never the data, and it always picks a direction: it cannot answer
        "don't know". Set `USE_LLM = True` with a provider key (for the default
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
            llm_graph = ExpertInLoop(pairwise_estimator=llm, ci_test="pillai", effect_size_threshold=0.01,
                                     show_progress=False).fit(numeric).causal_graph_
            print(f"{len(llm_graph.edges())} edges; against time:", against_time(llm_graph))
            print("only in the language model's graph:", sorted(set(llm_graph.edges()) - set(loop_graph.edges())))
        else:
            print("Set USE_LLM = True to ask a language model.")
    '''),

    md("""
        ## 4. Interventional data in discovery

        Notebook 02 showed that correlations among the 11 signalling molecules of
        Sachs et al. (*Science* 2005) reveal little in the 853 unperturbed cells. This
        version of the data has 7,466 cells from nine conditions: the standard
        stimulation (anti-CD3/CD28) alone or with a drug that inhibits or activates one
        signalling molecule, ICAM-2 co-stimulation, and PMA or β2cAMP given instead of
        the standard stimulation. (The full study has five more ICAM-2 combinations.)
        First, PC on the unperturbed cells alone:
    """),
    code('''
        sachs = load_dataset("sachs_mixed")
        proteins = ["raf", "mek", "plc", "pip2", "pip3", "erk", "akt", "pka", "pkc", "p38", "jnk"]
        flags = sachs.interventions.astype(int)  # one indicator column per condition
        drugs = [c for c in flags.columns if c != "cd3_cd28"]  # cd3_cd28 = 1 - pma - b2camp: redundant
        unperturbed = flags[drugs].sum(axis=1) == 0
        consensus = sachs.ground_truth  # 20 edges assembled from the literature

        seen = PC(ci_test="pearsonr", significance_level=0.01, show_progress=False).fit(
            sachs.data.loc[unperturbed, proteins]).causal_graph_
        print(f"{unperturbed.sum()} unperturbed cells; cells per drug:", flags[drugs].sum().to_dict())
        print("directed:  ", sorted(seen.directed_edges))
        print("undirected:", sorted(seen.undirected_edges))
    '''),
    md("""
        **Joint Causal Inference** (Mooij, Magliacane and Claassen, *JMLR* 2020)
        pools all conditions and adds one indicator column per drug as a *context
        variable*. Nothing measured in a cell decides which drug it received, so the
        indicators have no parents; tiers (drugs first) enforce this. Every edge
        drug → protein is then causal, and the indicators help orient protein edges:
        if a drug moves A but not its neighbour B, then B → A ← drug is a
        v-structure. (The 8 drug indicators are mutually exclusive, so they are
        connected among themselves; those edges carry no information.)
    """),
    code('''
        pooled = pd.concat([sachs.data[proteins], flags[drugs]], axis=1)
        drugs_first = ExpertKnowledge(temporal_order=[drugs, proteins])
        jci = PC(ci_test="pearsonr", significance_level=0.01, expert_knowledge=drugs_first,
                 show_progress=False).fit(pooled).causal_graph_  # a few seconds
        print("protein edges, directed:  ", sorted(e for e in jci.directed_edges if e[0] in proteins))
        print("protein edges, undirected:", sorted(e for e in jci.undirected_edges if set(e) <= set(proteins)))
    '''),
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
        Raf as evidence against the consensus graph itself. With the drugs, PC orients all 8 protein edges it
        finds, against 4 of 7 from the unperturbed cells. Whether those orientations
        are right is the question of section 6."""),

    md("""
        ## 5. A hidden common cause: TPX2 and NUF2

        Notebook 02 found TPX2 and NUF2 correlated in the control cells, yet
        silencing TPX2 left NUF2 unchanged. Both are G2/M cell-cycle genes (Tirosh
        et al., *Science* 2016): they rise and fall with the phase of the cell
        cycle, which nobody measured. Treat each knockdown as a context variable, as
        in JCI, and look at four independences.
    """),
    code('''
        pair = cells[cells.knockdown.isin(["none", "TPX2", "NUF2"])]
        kd = pd.DataFrame({"silence_TPX2": (pair.knockdown == "TPX2").astype(int),
                           "silence_NUF2": (pair.knockdown == "NUF2").astype(int),
                           "TPX2": pair.TPX2, "NUF2": pair.NUF2})
        test = Pearsonr(data=kd)
        for x, y, z in [("silence_TPX2", "NUF2", []), ("silence_TPX2", "NUF2", ["TPX2"]),
                        ("silence_NUF2", "TPX2", []), ("silence_NUF2", "TPX2", ["NUF2"])]:
            independent = test(X=x, Y=y, Z=z, significance_level=0.01)
            print(f"{x} ⟂ {y} | {z}: {independent} (r = {test.statistic_:+.3f}, p = {test.p_value_:.2g})")
    '''),
    md("""
        Silencing TPX2 leaves NUF2 alone, but given TPX2 the two are dependent:
        the pattern of a collider, silence_TPX2 → TPX2 ← NUF2. The NUF2 knockdown
        shows the mirror image, silence_NUF2 → NUF2 ← TPX2. The two conclusions
        point the TPX2-NUF2 edge in opposite directions.
    """),
    exercise(
        """*(live, 4 min)* Run PC with the knockdowns in the first tier. Which way
        does it orient the TPX2-NUF2 edge? Is that direction consistent with both
        knockdowns?""",
        '''
        knockdowns_first = None  # <- ExpertKnowledge(temporal_order=[[knockdowns], [genes]])
        found = PC(ci_test="pearsonr", significance_level=0.01, expert_knowledge=knockdowns_first,
                   show_progress=False).fit(kd).causal_graph_
        print(sorted(found.directed_edges), sorted(found.undirected_edges))
        ''',
        '''
        knockdowns_first = ExpertKnowledge(temporal_order=[["silence_TPX2", "silence_NUF2"],
                                                           ["TPX2", "NUF2"]])
        found = PC(ci_test="pearsonr", significance_level=0.01, expert_knowledge=knockdowns_first,
                   show_progress=False).fit(kd).causal_graph_
        print("directed:  ", sorted(found.directed_edges))
        print("undirected:", sorted(found.undirected_edges))
        ''',
        """PC keeps one of the two colliders and reports NUF2 → TPX2. But silencing
        NUF2 does not change TPX2 (notebook 02: +3%), so that arrow is refuted by
        the experiment, and the opposite arrow is refuted by the TPX2 knockdown. No
        DAG over these four variables fits all four tests. A hidden common cause
        does: TPX2 ← cell-cycle phase → NUF2. PC assumes every common cause is
        measured; FCI does not, and would report TPX2 ↔ NUF2, "a hidden common
        cause, no effect either way". (FCI is not in pgmpy yet. The undirected
        edge between the two knockdown flags reflects the design: a cell has at most
        one knockdown.)"""),

    md("""
        ## 6. Validating a graph *(take-home)*

        These checks work for any graph, learned or drawn by hand: notebook 06
        tested the hand-drawn marketing and income graphs against data with
        `ImpliedCIs` and Fisher's C. Two situations. With a trusted reference graph (here the Sachs consensus;
        often a simulation), compare graphs: the structural Hamming distance (SHD:
        edge insertions, deletions and reversals) and confusion matrices for
        adjacencies and orientations. Without one, the usual case, compare the graph
        with held-out data. Every pgmpy discovery estimator has both:
        `.score(true_graph=...)` and `.score(X=...)`, with a `metric` argument.
    """),
    code('''
        observational = PC(ci_test="pearsonr", significance_level=0.01, return_type="dag",
                           show_progress=False).fit(sachs.data.loc[unperturbed, proteins])
        print("SHD to the consensus graph:", observational.score(true_graph=consensus))  # default metric
        adjacency = observational.score(true_graph=consensus, metric="adjacency_confusion_matrix")
        print(adjacency["cm"].to_string())
    '''),
    md("""
        `score(true_graph=...)` needs the same nodes in both graphs, and SHD and the
        orientation matrix need DAGs. For the JCI graph we therefore keep the protein
        part and orient its undirected edge arbitrarily with `to_dag()`:
    """),
    code('''
        def protein_dag(pdag):
            dag = pdag.to_dag()
            sub = DAG(dag.subgraph(proteins).edges())
            sub.add_nodes_from(proteins)
            return sub


        alone = PC(ci_test="pearsonr", significance_level=0.01, show_progress=False).fit(
            sachs.data[proteins]).causal_graph_  # all cells, without the drug indicators
        rows = {}
        for name, pdag in [("unperturbed cells", seen), ("all cells, no indicators", alone),
                           ("JCI, all conditions", jci)]:
            g = protein_dag(pdag)
            adj = AdjacencyConfusionMatrix().evaluate(true_causal_graph=consensus, est_causal_graph=g)
            ori = OrientationConfusionMatrix().evaluate(true_causal_graph=consensus, est_causal_graph=g)
            directed = [e for e in pdag.directed_edges if set(e) <= set(proteins)]
            rows[name] = {"SHD": SHD().evaluate(true_causal_graph=consensus, est_causal_graph=g),
                          "adj. precision": adj["precision"], "adj. recall": adj["recall"],
                          "directed": len(directed),
                          "directed as consensus": sum(consensus.has_edge(*e) for e in directed)}
        print(pd.DataFrame(rows).T.round(2).astype({"SHD": int, "directed": int,
                                                    "directed as consensus": int}).to_string())
    '''),
    md("""
        The graphs from the unperturbed cells and from JCI find 6-7 of the 20
        consensus edges with few false ones; pooling all cells without the indicators
        finds 8, but at an adjacency precision of 0.47. The
        directions differ: none of the 4 directed edges from the unperturbed cells
        agrees with the consensus, but 4 of the 8 learned with the drugs do. The
        fair comparison uses the same cells: pooling all of them *without* the
        indicators also orients 4 edges as in the consensus, but among 15 directed
        edges. The indicators remove wrong arrows more than they add right ones. The
        other 4 of the 8 are still wrong: JCI assumes that the context variables capture the
        interventions faithfully, and drugs that hit several proteins, nonlinear
        responses tested with a linear test, and a consensus graph that is itself
        debated all weaken the result. Interventions help discovery as far as their
        assumptions hold.

        **Without a reference graph**, score the learned gene network on held-out
        control cells, and compare it with hill climbing (BIC score) fitted to the
        same cells. Data metrics: the correlation score (F1 of the independences the
        graph implies vs. those found in data, pgmpy's default), the BIC of the graph
        (`structure_score`), and Fisher's C.
    """),
    code('''
        held_out = control.drop(sample.index).sample(3000, random_state=1)
        hill = HillClimbSearch(scoring_method="bic-g", return_type="dag", show_progress=False).fit(sample)
        climbed = hill.causal_graph_
        print(f"PC {len(learned.edges())} edges, hill climbing {len(climbed.edges())} edges, "
              f"SHD between them {SHD().evaluate(true_causal_graph=learned, est_causal_graph=climbed)}")
        for name, est in [("PC", pc), ("hill climbing", hill)]:
            fisher = est.score(X=held_out, metric=FisherC(ci_test="pearsonr", show_progress=False))
            print(f"{name:14s} correlation score {est.score(X=held_out):.3f}, "
                  f"BIC {est.score(X=held_out, metric='structure_score'):,.0f}, Fisher's C p = {fisher:.3f}")
    '''),
    exercise(
        """*(take-home)* The metrics disagree. Add the empty graph (no edges) as a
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
        """BIC prefers hill climbing (it optimized BIC on similar cells); the
        correlation score prefers PC (0.61), and ranks even the empty graph (0.38)
        above hill climbing (0.00), whose dense graph implies almost no
        independences. Fisher's C rejects both learned graphs (p < 0.001), as
        expected with a hidden common cause such as the cell-cycle phase. Data
        metrics check fit, not causal direction; the knockdowns in the next section
        do."""),

    md("""
        ## 7. Checking the learned gene network with knockdowns

        The learned graph makes a causal prediction: silencing gene A changes its
        **descendants**. The knockdown cells show what actually responds. We call a
        gene a responder if its mean log-expression in the knockdown cells differs
        from the control cells with a Welch t statistic beyond ±5.
    """),
    code('''
        climbed = HillClimbSearch(scoring_method="bic-g", return_type="dag",
                                  show_progress=False).fit(sample).causal_graph_  # as in section 6
        observed = {}
        for kd in genes:
            t = stats.ttest_ind(cells[cells.knockdown == kd][genes], control, equal_var=False).statistic
            observed[kd] = {g for g, v in zip(genes, t) if g != kd and abs(v) > 5}
        predicted = {kd: nx.descendants(learned, kd) for kd in genes}
        predicted_hill = {kd: nx.descendants(climbed, kd) for kd in genes}


        def score(pred, knocked_down):
            hits = sum(len(pred[k] & observed[k]) for k in knocked_down)
            n_pred = sum(len(pred[k]) for k in knocked_down)
            n_obs = sum(len(observed[k]) for k in knocked_down)
            return f"{n_pred:3d} predicted, {n_obs:3d} observed, {hits:3d} correct"


        base = sum(len(observed[k]) for k in genes) / (len(genes) * (len(genes) - 1))
        print(f"base rate: {base:.0%} of (knockdown, gene) pairs respond")
        for name, kds in [("cell-cycle knockdowns", cell_cycle), ("ribosome knockdowns", ribosome)]:
            print(f"{name:22s} PC graph:      {score(predicted, kds)}")
            print(f"{name:22s} hill climbing: {score(predicted_hill, kds)}")
        print("TPX2 knockdown, predicted:", sorted(predicted["TPX2"]), "observed:", sorted(observed["TPX2"]))
    '''),
    exercise(
        """*(live, 5 min)* Compare with the *seeing* prediction: genes correlated with
        A in the control cells ($|r| > 0.2$) respond when A is silenced. Which
        prediction does better, and where does each fail?""",
        '''
        r = control.corr()
        correlated = {kd: set() for kd in genes}  # <- genes with |r| > 0.2, excluding kd itself
        for name, kds in [("cell-cycle knockdowns", cell_cycle), ("ribosome knockdowns", ribosome)]:
            print(f"{name:22s} correlation: {score(correlated, kds)}")
        ''',
        '''
        r = control.corr()
        correlated = {kd: {g for g in genes if g != kd and abs(r.loc[kd, g]) > 0.2} for kd in genes}
        for name, kds in [("cell-cycle knockdowns", cell_cycle), ("ribosome knockdowns", ribosome)]:
            print(f"{name:22s} correlation: {score(correlated, kds)}")
        ''',
        """Both fail completely on the cell-cycle genes: the graph predicts 32
        responders to cell-cycle knockdowns and none of them responds. These genes
        rise and fall together with the phase of the cell cycle, a hidden common
        cause that is not in the data, so PC turns their correlations into edges
        (the TPX2-NUF2 pair from the deck). On the ribosome both do well (graph:
        30 of 43 correct; correlation: 55 of 72), but so would a guess: 65 of the
        90 ribosomal pairs (72%) respond, because silencing a small-subunit protein
        (RPS) lowers all nine other ribosomal genes. Overall
        the PC graph is right 40% of the time against a base rate of 26%: better
        than chance, far from reliable. Hill climbing, which BIC preferred in
        section 6, is right 23% of the time (34 of 145), below the base rate.
        Observational discovery proposes; experiments decide."""),

    md("""
        ## 8. Discovery in a scikit-learn pipeline *(take-home)*

        pgmpy's discovery algorithms are scikit-learn estimators: `fit`, `score`,
        `get_params`/`set_params`, `clone`. They can be the last step of a
        `Pipeline` and be tuned with `GridSearchCV`, which scores each candidate on
        held-out folds. The raw Sachs intensities (`sachs_continuous`, same cells)
        are skewed, so the pipeline log-transforms them before PC.
    """),
    code('''
        from sklearn.model_selection import GridSearchCV, KFold
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import FunctionTransformer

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
        """*(take-home)* Tune with Fisher's C instead (a custom scorer), and compute
        the SHD to the consensus graph for every significance level. Does the data
        metric pick the graph closest to the consensus? (`Pipeline.score` does not
        pass a `metric` on to PC, so call the last step directly.)""",
        '''
        def fisher_c(estimator, X, y=None):
            Xt = estimator[:-1].transform(X)  # everything before PC
            return estimator[-1].score(X=Xt)  # <- metric=FisherC(ci_test="pearsonr", show_progress=False)

        search_c = GridSearchCV(pipe, {"pc__significance_level": [1e-4, 1e-2, 0.2]},
                                cv=KFold(5, shuffle=True, random_state=0), scoring=fisher_c).fit(raw)
        print("selected:", search_c.best_params_)
        ''',
        '''
        def fisher_c(estimator, X, y=None):
            Xt = estimator[:-1].transform(X)  # everything before PC
            return estimator[-1].score(X=Xt, metric=FisherC(ci_test="pearsonr", show_progress=False))

        levels = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2]
        search_c = GridSearchCV(pipe, {"pc__significance_level": levels},
                                cv=KFold(5, shuffle=True, random_state=0), scoring=fisher_c).fit(raw)
        print("selected:", search_c.best_params_)
        for alpha, mean_p in zip(levels, search_c.cv_results_["mean_test_score"]):
            fitted = pipe.set_params(pc__significance_level=alpha).fit(raw)
            print(f"alpha {alpha:<7} mean Fisher's C p {mean_p:.3f}, "
                  f"{len(fitted[-1].causal_graph_.edges())} edges, "
                  f"SHD {fitted[-1].score(true_graph=consensus)}")
        ''',
        """Both scorers select the smallest significance level (0.0001; it ties with
        0.001, and `GridSearchCV` keeps the first), the sparsest graph. The SHD to the consensus graph hardly changes along the grid (16 to 19):
        held-out data metrics can tune *how many* edges to keep, but they cannot tell
        which way the arrows point. The same pattern as in section 6."""),

    md("""
        ## Take-home

        * Causal discovery recovers structure, not certainty: directions need time
          order or other knowledge, and hidden common causes create false edges.
        * A pattern no DAG can fit (two knockdowns orienting one edge both ways)
          is evidence of a hidden common cause; discovery that allows for hidden
          variables reports it instead of picking a direction.
        * Interventional data help twice: as context variables in discovery (as far
          as the interventions are targeted), and as the referee for a learned graph.
        * Metrics against data check fit, not direction; only a reference graph or
          experiments check the arrows.

        Next, notebook 08 gives the learned gene network its parameters (one
        regression per gene) and tests its knockdown predictions.
    """),
]
