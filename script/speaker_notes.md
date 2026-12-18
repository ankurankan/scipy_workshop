# Speaker Notes: Asking “What If?”: Hands-on Causal Analysis with pgmpy

Condensed from `speaker_script.md` (SciPy India 2026) on 2026-12-18; re-derive it if the script changes.

0:00 Section 1 · 0:20 Section 2 · 0:45 Part 1 · 1:55 Break · 2:10 Part 2 · 2:50 Wrap-up · 3:00 end

## Opening

### — · Asking “What If?”: Hands-on Causal Analysis with pgmpy

- Welcome; introduce Ankur Ankan, Aryaman Bahl, Avinash and Mridul Jain.
- "what happens if we act?", answered with data, causal graphs and Python.

### 2 · Setup

- If not set up: scan the code or type the address, and start now.
- Run notebook 01's first cell now: it checks the environment, downloads the datasets.

### 3 · Workshop Schedule

- 15-minute break; slides, then a notebook. Section 1 until 0:20.

## Section 1 · When Prediction Misleads (0:00–0:20)

### 4 · What Predictive ML Does

*2 clicks*

- `model.fit(X, y)` learns P of Y given X, scored on held-out data.
- [click] Red: new inputs from the same joint distribution. A decision sets X: "same answer when we act?"
- [click] Spam, weather: we never set X. → next: What happens when our decision changes it?

### 5 · Example 1: Should We Switch Patients to Puncture?

- Habit under test: taking the overall comparison at face value.
- 700 patients: puncture cleared 289, open surgery 273.
- Question: "Should we switch patients to puncture?"

### 6 · Example 1: The Model Says Switch to Puncture

*1 click*

- 78.0 percent open surgery, 82.6 puncture: a 4.6-point edge.
- [click] We assign: "same answer when we act?" The model says switch everyone.

### 7 · Example 1: Open Surgery Got the Harder Cases

*3 clicks*

- [click] Open surgery wins both stone sizes: 93 vs 87, 73 vs 69. Simpson's paradox.
- [click] Large stones: 75 percent of open surgery, 23 of puncture. "same answer when we act?" No.
- [click] "Should we switch patients to puncture?" No. With stone size: plus 4.6 flips to minus 5.4 points.

### 8 · Example 2: Do the Panels Discriminate Against Women?

- Habit under test: reading one gap as one effect.
- Berkeley 1973: 1,198 of 2,691 men admitted, 557 of 1,835 women.
- Question: "Do the panels discriminate against women?"

### 9 · Example 2: The Model Says the Panels Discriminate

*1 click*

- 44.52 vs 30.35 percent: a gap of 14.2 points.
- [click] Same department, only gender changed: "same answer when we act?"

### 10 · Example 2: Women Applied to Harder Departments

*3 clicks*

- [click] Women ahead in four of six departments; 93 percent of women applied to C to F.
- [click] "same answer when we act?" No: within department, women 1.8 points ahead.
- [click] "Do the panels discriminate against women?" No evidence; the gap came from where they applied.

### 11 · Example 3: Does Smoking Harm Babies?

- Habit: so why not always compare like with like?
- 3.0 million US births, 1991: smokers' babies underweight 11.4 vs 6.4 percent.
- Look only at low-weight babies. The question: "Does smoking harm babies?"

### 12 · Example 3: The Model Says Smoking Protects Small Babies

*1 click*

- Low-weight only: smokers' 60.14 vs 74.85 deaths per thousand.
- [click] Mothers quit: "same answer when we act?" Would the small babies in that world be the same babies?

### 13 · Example 3: Low Weight Has Causes Deadlier Than Smoking

*3 clicks*

- All babies: 11.9 vs 7.7 per thousand. [click] Low-weight only: 60.1 vs 74.9.
- [click] A small baby needs a reason; other causes, often deadlier. "same answer when we act?" No.
- [click] "Does smoking harm babies?" Yes. Low weight is a collider.

### 14 · Each Model Answered a Different Question

*2 clicks*

- Grey: the question each model answered, correctly. No bugs.
- [click] Black: the question we asked, about acting; three times no.
- [click] A third variable removed the bias, changed the question, or created it. → next: hands-on.

### 15 · Hands-On: When Prediction Misleads

- About 3 min. Notebook 01: section 0, then section 1 (adds `size`).
- Stop after section 1; sections 2 to 5 are for home.
- Debrief: `treatment[T.B]`, plus 0.046 to minus 0.054; open surgery wins by 5.4 points.

## Section 2 · Answering “What If?” with Causal Graphs (0:20–0:45)

### 16 · Workshop Schedule

- Next 25 minutes: "what if?" with causal graphs.

### 17 · The Ladder of Causation

*3 clicks*

- Rung one, seeing: does puncture succeed more often? 83 vs 78 percent.
- [click] Rung two, doing: what if everyone got open surgery? [click] Rung three, imagining.
- [click] Prediction stops on the bottom rung. → next: What do we need to know to climb it?

### 18 · Answering “What If?” Needs the Data-Generating Mechanism

*4 clicks*

- Questions as actions. [click] Each needs the data-generating mechanism.
- [click] Its shape is the causal graph. [click] Rung three needs each individual's noise.
- [click] So: rung two, a causal graph plus data.

### 19 · Answering “What If?” with Causal Graphs

- First: what a causal graph is.

### 20 · What Is a Causal Graph?

*2 clicks*

- Node = variable; arrow X to Y: Y listens to X.
- [click] Each variable: a function of its parents and noise U. [click] A structural causal model.

### 21 · Every Missing Arrow Is a Claim

*3 clicks*

- Three pairs, two arrows. [click] The missing arrow, Gender to Admitted, is the claim.
- [click] p equals 0.005, all from department A; without A, 0.85. [click] Part 1 tests each one.

### 22 · Quantifying the Arrows: One Table per Node

*1 click*

- Small stones: 24 percent got open surgery; large: 77 percent.
- [click] Multiply the tables: the joint distribution. → next: the same tables in pgmpy.

### 23 · In pgmpy, Each Table Is a TabularCPD

- `TabularCPD`: each column sums to one; 0.931, 0.867, 0.730, 0.688.

### 24 · A Causal Graph Is a Simulator

*1 click*

- `simulate` runs in causal order.
- [click] 78 percent open surgery, 83 puncture. An intervention replaces one table.

### 25 · Seeing Filters, Doing Rewrites

*2 clicks*

- Seeing filters: 78 percent. Doing, "A for everyone": 83 percent.
- [click] Large stones: 75 percent among open-surgery patients, 49 under do.
- [click] Seeing picks a group; doing keeps everyone. → next: What does doing look like on the graph?

### 26 · An Intervention Is Graph Surgery

*4 clicks*

- [click] do of T equals A cuts every arrow into Treatment. [click] 0.833 vs 0.779.
- [click] Open surgery 5.4 points better. [click] A randomized trial: the same surgery, with a coin.

### 27 · Answering “What If?” with Causal Graphs

- Second: chains, forks and colliders.

### 28 · One Move, Three Verdicts

*3 clicks*

- Within stone size: removed the bias. [click] Within department: changed the question.
- [click] Within low weight: risk ratio 1.54 into 0.80.
- [click] The numbers look alike; the arrows decide.

### 29 · Chain: Why Adjusting for Department Changed the Question

*2 clicks*

- Middle nodes are valves. Open: the 14.2-point gap.
- [click] Condition on department: shut; 1.8 points remain.
- [click] Mediator: total effect becomes direct effect.

### 30 · Fork: Why Adjusting for Stone Size Was Right

*6 clicks*

- Green: causal. [click] Red: back door through stone size. [click] Seeing: 0.78 vs 0.83.
- [click] Doing: 0.83 vs 0.78. [click] Condition on stone size: recovers doing.
- [click] Back door: an arrow into the treatment. [click] Conditioning on a confounder shuts it.

### 31 · Collider: Why Restricting to Small Babies Was Wrong

*3 clicks*

- Smoking and defects both make babies small: low weight is a collider.
- [click] Restrict to low weight: defects flip, 44.5 vs 48.0.
- [click] Defects are deadlier: 284 vs 60 per thousand. [click] Conditioning on a collider opens a path.

### 32 · Three Valves, One Rule

*2 clicks*

- Chains, forks: open until conditioned. Colliders: shut until conditioned.
- [click] d-separation: the rule written down. [click] d-separated means independent.

### 33 · What a Causal Graph Gives Us

*4 clicks*

- "Should we switch patients to puncture?" No: fork, 5.4 points.
- [click] "Do the panels discriminate against women?" No evidence: mediator, plus 1.8.
- [click] "Does smoking harm babies?" Yes: collider, 11.9 vs 7.7.
- [click] Nothing hidden drives both ends. [click] → next: where graphs come from.

### 34 · Hands-On: Answering “What If?” with Causal Graphs

- About 5 min. Notebook 02: imports, then sections 1, 2, 3 and 5.
- Stop after section 5; the rest is for home.
- Debrief: Admitted independent of Gender given Department; 0.833 vs 0.779.

## Part 1 · Building the Causal Model (0:45–1:55)

### 35 · Workshop Schedule

- It is 0:45. Part 1 until the break at 1:55.

### 36 · Three Causal Questions

*1 click*

- Marketing: "If we email everyone, do more customers visit the website?" A coin assigned the emails: true effect known.
- Biology: "If a gene is silenced, which other genes respond?" Silencing a gene is an intervention.
- Society: "Does education raise income, or do graduates differ in other ways?" Ability (dashed purple) may drive both.
- [click] A coin, a knockdown, an unrecorded common cause.

### 37 · The Datasets

- Hillstrom, 64,000 customers; Perturb-seq in K562; 1994 US census.
- Ground truth (green) for two; the census has none.

### 38 · Where Does the Model Come From?

*3 clicks*

- By hand: few variables, clear time order. [click] 622 genes: causal discovery.
- [click] Then parameters, and checks. [click] Every later answer is only as good as this model.

### 39 · Part 1: Building the Causal Model

- Five steps; first, a graph by hand.

### 40 · By Hand: Encoding Domain Knowledge

*3 clicks*

- Time order: age and sex, education, occupation, income.
- [click] Arrows point forward; knowledge picks which. [click] `DAG`: a list of edges.
- [click] Three missing arrows, three claims. → next: Can we test them?

### 41 · Missing Arrows Are Testable

*3 clicks*

- Claim: age affects occupation only through education.
- [click] Graph 2: age and occupation independent given education. [click] A test can check it.
- [click] A test can reject a graph, never prove it.

### 42 · Checking a Graph Against Data

*2 clicks*

- `ImpliedCIs`: one independence per missing arrow, tested.
- [click] All three fail, but 32,561 people make tiny dependences significant. Effect sizes: 0.028, 0.008, 0.0002.
- [click] which of these three failures is a missing arrow? And what could explain the other two?

### 43 · Hands-On: Building and Checking Graphs

- About 10 min. Notebook 03, sections 1 to 6.
- Stop after section 6. About halfway, poll the room on section 6.
- Debrief: the next slide answers the income question.

### 44 · Checking a Graph Against Data

*2 clicks*

- Age and occupation, 0.028: experience. Add Age to Occupation.
- [click] Age and sex: hypothesis, selection on working opens a collider.
- [click] Education and sex: means differ by only 0.07 levels. → next: What about 622 genes?

### 45 · Part 1: Building the Causal Model

- Next: causal discovery.

### 46 · Can the Data Draw the Graph?

*1 click*

- Income: drawn by hand. 622 genes: nobody can draw them.
- [click] Causal discovery learns the graph. → next: PC on three variables.

### 47 · How PC Learns a Graph

*4 clicks*

- PC starts with every pair linked. [click] Email and past spending: p-value 0.75, removed.
- [click] Empty separating set: arrows into Visit. [click] `PC(ci_test="pearsonr").fit(data)`.
- [click] Assumes no hidden common cause, no cycles, faithfulness.

### 48 · Biology: Which Gene Regulates Which?

*1 click*

- TPX2 and NUF2: correlation 0.27; three graphs fit equally.
- [click] For most gene pairs nobody knows. → next: what predictive machine learning would do.

### 49 · Will Knocking Down TPX2 Lower NUF2?

*3 clicks*

- Seeing: no TPX2 detected, 45 percent less NUF2.
- [click] Knockdown, 212 cells: NUF2 minus 2 percent. [click] Hidden cause: cell-cycle phase.
- [click] Predicts, but not a lever. → next: PC on all 19 genes.

### 50 · PC Finds Two Gene Modules, Leaves Nine Edges Undirected

*2 clicks*

- 19 genes: two modules, cell cycle and ribosome.
- [click] 9 of the 59 edges undirected; 144 DAGs. [click] PC drew TPX2 to NUF2.
- → next: why did 9 edges stay undirected?

### 51 · What Independences Alone Cannot Determine

*3 clicks*

- Chain, reversed chain, fork: same independence. [click] Markov equivalent: the CPDAG.
- [click] The rest: knowledge, interventions or functional form.
- [click] Genes: 15 of 50 in a collider, 35 forced. → next: two census graphs.

### 52 · Same Data, Two Graphs, Two Answers

*3 clicks*

- One arrow reversed: the same joint distribution. [click] 22 points vs 41 points.
- [click] A job cannot change finished schooling. [click] Knowledge picks the right one.
- → next: how do we give pgmpy what we know?

### 53 · Expert in the Loop: Data Propose, an Expert Orients

*2 clicks*

- `ExpertKnowledge` up front; `ExpertInLoop` on demand.
- [click] Expert asked about 12 of 28 pairs; 9 arrows, none back in time.
- [click] Data choose the pairs; the expert, the direction.

### 54 · Part 1: Building the Causal Model

- Next: validating the graph.

### 55 · Scores Can Disagree with Interventions

*5 clicks*

- PC vs hill climbing. [click] BIC prefers hill climbing.
- [click] Knockdowns: PC 40 percent, hill climbing 23, base rate 26. [click] Correlation: 53 percent.
- [click] Failed assumptions: hidden phase, cycles. [click] Check against interventions, not only scores.

### 56 · Hands-On: Causal Discovery

- About 12 min. Notebook 04, sections 0 to 2.
- Stop after section 2; the rest is for home.
- Debrief: 59 gene edges, 9 undirected; census graphs plus 22 and plus 41 points.

### 57 · Part 1: Building the Causal Model

- Next: fitting the parameters.

### 58 · Counting Recovers the Tables

- Counting: 2,359 of 12,198, 0.193.
- Sparse cells: a prior. → next: more than describing the data.

### 59 · Part 1: Building the Causal Model

- Last step: the model as a simulator.

### 60 · The Learned Model Is a Simulator

- Level 9: 16.3 percent in both; level 13: 40.3 vs 42.0.
- Missing arrows make simulation a check. → next: all 16 levels.

### 61 · Simulated Data Should Look Like Real Data

*2 clicks*

- Worst at level 15: 0.68 vs 0.74.
- [click] Add Sex to Education: within 0.01. [click] The misfit exposed a missing arrow.

### 62 · A Learned Model Is Only as Good as Its Graph

*2 clicks*

- RPS12 knockdown: right direction, wrong sizes.
- [click] TPX2 knockdown: NUF2 predicted minus 0.18, observed minus 0.02.
- [click] Parameters cannot fix a wrong graph. Biology stops here.

### 63 · Hands-On: Fitting and Simulating

- About 8 min. Notebook 05: section 1, then sections 5 and 6.
- Stop after section 6; the rest is for home.
- Debrief: 0.193 by hand; with Sex to Education, within 0.01.

## Break (1:55–2:10)

### — · Break

- Fifteen minutes. Say the return time, 2:10 on the schedule, and write it on the board.

## Part 2 · Inference (2:10–2:50)

### 65 · Workshop Schedule

- Welcome back: Part 2, about 40 minutes.

### 66 · The Model Answers. When Can We Trust It?

*3 clicks*

- Model, identification, estimation. [click] With hidden Ability: not identified.
- [click] Estimation: every table right. [click] Ability assumed away.
- Running question: how much would income change if we changed someone's education?

### 67 · Part 2: Inference

- First, identification: can the variables we recorded answer the question at all?

### 68 · Experiments Measure Doing Directly

*3 clicks*

- A coin chose. [click] No back door. [click] 16.7 vs 10.6 percent: 6.1 points.
- [click] Experiments are the exception. → next: So how do we get doing from seeing?

### 69 · Identification: From Seeing to Doing

*3 clicks*

- P of I equals 1 given do E equals 13. [click] Observed probabilities only.
- [click] Adjusted 0.394; seeing 42.0 percent. About 2 of the 2.6 points: age and sex mix (0.399); the rest: the network's age and sex independence.
- [click] Identifiable: the same data cannot give two answers.

### 70 · With Everything Observed, Adjust for the Parents

*3 clicks*

- All recorded: adjust for the treatment's parents.
- [click] Marketing: past spending, recency. [click] Income: age, sex.
- [click] Every parent observed; positivity. → next: Which recorded variables may we adjust for, and which not?

### 71 · Which Variables Should We Adjust For?

*3 clicks*

- [click] Confounder: adjust. [click] Mediator: do not; adding occupation shrinks it 30 percent.
- [click] Collider: do not. Controlling for everything: 38 percent.

### 72 · The Back-Door Criterion

*2 clicks*

- Back doors (red) through age and sex. [click] Condition on age and sex: blocked.
- [click] Occupation never in Z. → next: the computer can apply the rule.

### 73 · pgmpy Finds Adjustment Sets

*1 click*

- `Adjustment` with variant all. [click] Exactly one set: age and sex.
- Valid only with no hidden common cause.

### 74 · A Targeted Campaign With a Known Answer

*3 clicks*

- Truth: 6.1 points. [click] Targeted subsample: 32,034 customers, 356 vs 131 dollars.
- [click] Naive should miss. [click] Data world: the team chose whom to email.

### 75 · Marketing: Identification With and Without Randomization

*3 clicks*

- Experiment: adjust for nothing. [click] Targeted: back doors via past spending, recency.
- [click] Naive 0.106, 74 percent too high. [click] Adjusted: 0.060.

### 76 · Hands-On: Identification

- About 8 min. Notebook 06, sections 1 to 5.
- Stop at the first adjusted estimate, 0.0598, before "A bad control: the mediator"; keep it running.
- Debrief: naive 0.106, adjusted 0.060, experiment 0.061.

### 77 · Part 2: Inference

- Next: the formula into a number.

### 78 · From a Formula to a Number

*4 clicks*

- Every term an ordinary probability. [click] A prediction problem. [click] Average over z.
- [click] A missed hidden cause biases it. [click] → next: the two ways to estimate it.

### 79 · Two Routes From a Model to a Number

*2 clicks*

- Route 1: `query` with `do`; trusts almost the whole graph.
- [click] Route 2: only Age and Sex. The routes land close: 0.048 vs 0.051 per level.
- [click] Both fail with a hidden common cause.

### 80 · Querying the Fitted Model

- `query` with `do`: level 9, 16%; level 13, 39%.
- Trusts every fitted table. → next: Route 2 is a family of estimators. What do they differ in?

### 81 · Estimators

*3 clicks*

- Regression: `NaiveAdjustmentRegressor`. [click] G-computation; IPW needs overlap.
- [click] Double ML: `DoubleMLRegressor`. [click] → next: a dataset where we know the answer.

### 82 · Estimates With and Without a Ground Truth

*1 click*

- Emails: naive 0.106; regression 0.060, IPW 0.058, double ML 0.060, network 0.057; truth 0.061.
- Education: regression 0.054, double ML 0.051, network 0.048; no green line.
- [click] Agreement: a shared graph, not a right one.

### 83 · Hands-On: Estimation

- About 8 min. Notebook 06, sections 8 to 10.
- Skip section 10's ten-seed check; it is for home.
- Debrief: every estimator within 0.01 of 0.061; education 0.054 per level.

## Wrap-up (2:50–3:00)

### 84 · Workshop Schedule

- Wrap-up: the questions, the tools, the key messages.

### 85 · Answers to the Three Questions

*4 clicks*

- [click] Marketing: yes, 6.1 points. [click] Biology: partly, 40 percent; correlation 53.
- [click] Society: not identified with ability, so assumed away (arrows fade); about 5 points per level, if no hidden cause.
- [click] Each answer rests on an assumption. → next: How did we get there?

### 86 · The Three Steps in pgmpy

*3 clicks*

- Model: `DAG`, `PC`, `ImpliedCIs`, `DiscreteBayesianNetwork`. [click] `Adjustment`.
- [click] `CausalInference`, `DoubleMLRegressor`. [click] → next: for your own question, where do you start?

### 87 · Choosing an Approach

*3 clicks*

- First: can you run an experiment? Then run it. [click] Few variables: draw and test.
- [click] Otherwise learn; check against interventions. [click] Not identified: no estimator can fix that.
- → next: Where do analyses like these go wrong?

### 88 · Common Pitfalls

*4 clicks*

- Bad controls: occupation 30%, everything 38%. [click] Trusting a learned graph blindly: 40% and 23%.
- [click] Ignoring unmeasured confounding. [click] Predictive fit for causal validity.
- [click] State your assumptions and test what the data can reject.

### 89 · Key Messages

*2 clicks*

- Should we switch patients to puncture? Do the panels discriminate against women? Does smoking harm babies?
- Prediction says what we will see; a decision needs what happens if we act.
- [click] A causal graph writes down the assumptions; data can reject some, never prove it.
- [click] Part 1 builds the model; Part 2: can the data answer this, and what is the number?

### 90 · Resources & Next Steps

- Repository via the QR code; requirements install pgmpy's development branch.
- Reading: What If; The Book of Why; Causality.
- Thank NLnet, Open Science NL, FLOSS/fund, the Netherlands eScience Center and Google. Open the floor for questions.
