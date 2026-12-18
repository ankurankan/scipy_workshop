# Speaker Script: Asking “What If?”: Hands-on Causal Analysis with pgmpy

SciPy India 2026 workshop. The words to say, slide by slide, written from the slides and
their `\note{}`s (2026-12-17; re-timed 2026-12-18 after the second round of cuts). The notes in the deck stay the source; when a slide changes,
change its entry here.

- **[click]**: advance one overlay step. Each entry has exactly as many clicks as the
  slide has steps.
- *If asked*: background for questions, not to be said unprompted.
- *While they work* / *Debrief*: on hands-on slides, notes for you while participants run
  the notebook, then the wrap-up to say.
- Times assume 130 spoken words a minute. Spoken in total: about 95 min, plus
  about 3 min of debriefs (432 words, not in the per-entry times); hands-on: about
  54 min; with the 15-minute break, 167 min of a 3 h 00 min schedule. At 120 words
  a minute it is 176 min. Part 1 then fits its 70 minutes (about 66, after the break
  moved to 1:55); Section 2 (25.4 of 25) and Part 2 (40.8 of 40) run slightly over,
  which the wrap-up's spare 1.5 minutes absorbs. Nothing here allows for questions or
  switching screens.

## Opening

*Spoken about 2 min.*

### — · Asking “What If?”: Hands-on Causal Analysis with pgmpy

*≈ 0.4 min spoken*

Welcome, and thank you for joining us. This is "Asking What If?", a hands-on workshop on causal analysis with pgmpy. *[Introduce yourself and your co-presenters: Ankur Ankan, Aryaman Bahl, Avinash and Mridul Jain.]* Over the next three hours we take questions of one kind, "what happens if we act?", and answer them with data, causal graphs and Python. First, let us make sure your environment is ready.

### 2 · Setup

*≈ 0.8 min spoken*

The setup instructions went out before the workshop. If you have not run them yet, scan the code on the right or type the address, and start now. Four steps, one comment each: clone the repository, create and activate a Python environment, 3.10 or newer, install the requirements, and start JupyterLab from the repository folder, then open `notebooks/01_when_prediction_misleads.ipynb`. `notebooks` holds the six notebooks for today, `appendix` has worked case studies, and `data` has the datasets, with their sources in the README. The first cell of notebook 01 checks your environment and downloads the pgmpy datasets we use later, so run it as soon as you can.

*If asked:* On Windows, step 2 is `py -m venv .venv`, then `.venv\Scripts\activate`; on Ubuntu without the venv module, run `sudo apt install python3-venv` first.

*If asked:* pgmpy installs from its development branch, so git must be on the path; if the clone worked, it is.

### 3 · Workshop Schedule

*≈ 0.3 min spoken*

Three hours, with a 15-minute break; each section is a few slides and then a notebook of worked examples, where you run the cells, read the output and change the inputs. We start with when prediction misleads, until 0:20.


## Section 1 · When Prediction Misleads (0:00–0:20)

*Spoken about 13 min, plus hands-on about 3 min.*

### 4 · What Predictive ML Does

*≈ 1.5 min spoken, 2 clicks*

A quick recap of supervised learning. We take past data, features x and outcomes y. We fit a model, `model.fit(X, y)` in scikit-learn, and it learns P of Y given X. A new input arrives from the same world, and we predict y-hat. We score the model on held-out data: R squared, mean squared error, AUC.

**[click]** Three habits make this work. Features are statistical clues: anything that correlates with the outcome helps. The goal is the held-out score. And new inputs come from the same joint distribution as the training data, in red: for prediction, the right assumption. Hold on to that line. In each example of this section, this pipeline splits into two worlds: where the data came from, and where the decision acts. A decision does not just meet new inputs: it sets X. So where the two worlds meet, a red question mark will ask: same answer when we act?

**[click]** For spam filtering, weather forecasts or next-token prediction we never set X, and predictive ML works very well. It estimates P of Y given X when the world stays put. What happens when our decision changes it?

### 5 · Example 1: Should We Switch Patients to Puncture?

*≈ 0.6 min spoken*

Our first example is a treatment decision. The habit under test, in the subtitle, is taking the overall comparison at face value. Between 1972 and 1985, 700 kidney-stone patients were treated: 350 with open surgery, procedure A, and 350 with a small-puncture procedure, B. Success means the patient was stone-free three months later. In the table, puncture cleared 289 patients and open surgery 273. The question for the hospital: should new patients get puncture instead of open surgery?

*If asked:* The two procedures come from different periods: open surgery from 1972 to 1980, puncture from 1980 to 1985.

### 6 · Example 1: The Model Says Switch to Puncture

*≈ 0.9 min spoken, 1 click*

Here is slide four's pipeline, filled in. A linear probability model on these counts, which you will run in notebook 01, gives 78.0 percent success for open surgery and 82.6 for puncture: a 4.6-point edge for puncture. Under the arrow is the data world: doctors chose who got which procedure. As an answer to "did puncture succeed more in past charts?", the model is exactly right.

**[click]** But the decision acts in a new world, where we assign the procedure. The red question mark at the crossing asks: same answer when we act? Will puncture still succeed 82.6 percent of the time once we, not the doctors, choose who gets it? The model's reasoning assumes it will, and then says: switch everyone to puncture.

### 7 · Example 1: Open Surgery Got the Harder Cases

*≈ 1.7 min spoken, 3 clicks*

Start with the comparison the model made: 78 percent for open surgery, 82.6 for puncture, puncture ahead by 4.6 points.

**[click]** Now split the same 700 patients by stone size. For small stones, open surgery wins, 93 percent against 87. For large stones, open surgery also wins, 73 against 69. Open surgery is better in each group, yet worse overall. That reversal is Simpson's paradox.

**[click]** The bars at the bottom explain it. 75 percent of open-surgery patients had large stones, against 23 percent of puncture patients: open surgery got the harder cases. The graph on the right is informal for now; Section 2 makes it precise. Stone size affects which treatment a patient got and whether it succeeded. So, same answer when we act? No. In the data world, the case mix followed the procedure: seeing puncture mostly meant a small stone. In the new world we assign the procedure, and both arms get the whole population's mix, 49 percent large stones.

**[click]** Should we switch patients to puncture? No. Puncture's edge came from its easier cases; at each stone size, open surgery succeeds more often. And the ML instinct, comparing like with like by adding stone size as a feature, works here: puncture's coefficient flips from plus 4.6 to minus 5.4 points. Remember that instinct. Example 3 compares like with like again, and gets the wrong sign.

*If asked:* The whiskers are 95 percent intervals, and they overlap for both stone sizes; for large stones only 80 patients had puncture. The reversal holds at the point estimates in both groups.

*If asked:* If stone size is the only difference between the arms, assigning puncture to everyone gives about 77.9 percent success, and open surgery 83.3: seeing puncture, 82.6, is not assigning it.

*If asked:* Comparing within stone size is right because stone size was known before the treatment was chosen; Section 2 makes that precise.

### 8 · Example 2: Do the Panels Discriminate Against Women?

*≈ 0.6 min spoken*

Example 2 asks about a mechanism: not only whether a gap exists, but how it arises. The habit under test is reading one gap as one effect. These are graduate admissions at UC Berkeley in 1973, in the six largest departments. In the table, 1,198 of 2,691 men were admitted, and 557 of 1,835 women. When the campus-wide numbers came out, the associate dean feared a sex-bias lawsuit. The question for the university, about its admissions panels: do the panels discriminate against women?

*If asked:* Campus-wide, 44 percent of men and 35 percent of women were admitted; the original study analysed all 12,763 applications.

### 9 · Example 2: The Model Says the Panels Discriminate

*≈ 0.6 min spoken, 1 click*

The same pipeline. A regression of admission on gender: 44.52 percent of men admitted, 30.35 percent of women, a gap of 14.2 points. As a summary of who got in, that number is exact. The data world: each applicant chose a department.

**[click]** Now read the gap as a verdict on the panels. That verdict is about a new world: the same applicant, applying to the same department, with only the gender changed. Same answer when we act? Do the panels discriminate in that world?

### 10 · Example 2: Women Applied to Harder Departments

*≈ 1.6 min spoken, 3 clicks*

The top row is the overall gap from the model: 44.52 against 30.35 percent.

**[click]** Now department by department. In four of the six, women were admitted more often; in department A, 82 percent against 62. The right panel shows where people applied. 93 percent of women applied to departments C to F, which admit 37 percent or fewer; 49 percent of men did. That is the data world: the department followed gender.

**[click]** The graph: gender affects which department someone applies to, and the department affects admission. Unlike stone size, the department sits between gender and admission. The arrow labelled "direct?" is our question. The new world holds the department fixed and changes only gender, so the link from gender to department is gone. Same answer when we act? No: seeing an applicant's gender also tells us where she likely applied, and changing only the gender does not move the application. Within the same department, women come out 1.8 points ahead. The overall gap, minus 14.2 points, is the total, including where people applied. Both numbers answer real causal questions, but different ones.

**[click]** Do the panels discriminate against women? The data give no evidence of it. Within departments, women were admitted slightly more often; the gap came from where they applied.

*If asked:* The 1.8 points is the regression's weighted average of the six department gaps; weighting by all applicants' department mix gives plus 4.3, and by women's mix plus 0.1. All are small next to minus 14.2. Each assumes men and women applying to the same department are equally qualified, as Bickel and colleagues did.

*If asked:* Women minus men, department by department: A plus 20.3 points, B plus 5.0, C minus 2.9, D plus 1.8, E minus 3.8, F plus 1.1.

### 11 · Example 3: Does Smoking Harm Babies?

*≈ 0.7 min spoken*

Example 3 pushes the habit that just worked. Adding stone size fixed Example 1, so why not always compare like with like? These are 3.0 million US births from 1991, with the mother's smoking recorded. Low birth weight means under 2,500 grams, and the outcome is death in the first year. In the right column, smokers' babies are born underweight almost twice as often, 11.4 percent against 6.4. Low-weight babies die far more often. So, to compare like with like, look only at the low-weight babies. The question: does smoking harm babies?

### 12 · Example 3: The Model Says Smoking Protects Small Babies

*≈ 0.6 min spoken, 1 click*

Keep only the low-weight babies, which is our data world, and regress death on smoking. Among them, smokers' babies die less often: 60.14 deaths per thousand against 74.85, which is 14.7 fewer.

**[click]** Read as an answer to our question: smoking does not harm these babies, it protects them. That is a claim about a new world: what if these mothers quit smoking? Same answer when we act? Would the small babies in that world be the same babies?

### 13 · Example 3: Low Weight Has Causes Deadlier Than Smoking

*≈ 1.7 min spoken, 3 clicks*

First, all babies, the middle column. Across all 3 million, smokers' babies die far more often: 11.9 against 7.7 per thousand.

**[click]** Among low-weight babies only, the red numbers, the sign flips: 60.1 against 74.9. Restricting to small babies did not fix the comparison. It created the paradox.

**[click]** Here is why, informally. Smoking harms babies directly, and by making them small. But a baby can also be small for other reasons, the purple dashed node: birth defects, malnutrition, infection, mostly not recorded. A small baby needs a reason. If the mother did not smoke, one of these other causes is likelier, and they are often deadlier. So, same answer when we act? No. The data world is the small babies, a group defined by a consequence of smoking. If mothers quit, fewer babies are small, and the small ones are small for other reasons: the group itself changes. Comparing smokers' small babies with non-smokers' small babies does not measure what quitting does.

**[click]** Does smoking harm babies? Yes. The crude comparison on the left is not the whole evidence: studies that adjust for the mother's age, education and other risk factors agree. Comparing like with like, the habit that worked in Example 1, created this reversal. Section 2 shows why: low weight is what we will call a collider.

*If asked:* As risk ratios, smoking raises deaths 1.54-fold across all babies and appears to cut them to 0.80 among low-weight babies. The 1.54 is crude, not adjusted for the mother's age, education or other risk factors; the US Surgeon General's 2004 report judges smoking in pregnancy a cause of low birth weight and of sudden infant death.

*If asked:* Birth defects are one of these causes that the records do capture: among low-weight babies they are slightly commoner for non-smokers and very deadly, 284 against 60 deaths per thousand, but they explain only a small part of the gap.

### 14 · Each Model Answered a Different Question

*≈ 1.3 min spoken, 2 clicks*

Let us put the three side by side. The grey column is the question each model answered, and each answered it correctly. None of these models has a bug: each estimates P of Y given X accurately for the data it was trained on.

**[click]** The black column is the question we actually asked. Each one is about acting: we assign the procedure, we hold the department fixed, mothers quit smoking. Three times we asked "same answer when we act?", and three times the answer was no.

**[click]** The models summarized associations correctly; the questions asked about acting. Causal inference does not replace prediction; it answers the questions where P of Y given X stops being enough. To carry an umbrella, you do not need to cause rain. One more thread. Comparing within a third variable removed the bias, changed the question, or created the bias. Which one depends on where that variable sits, and Section 2's graphs make it precise. First, a short hands-on.

### 15 · Hands-On: When Prediction Misleads

*≈ 1.4 min spoken; hands-on about 3 min*

Open notebook 01, "When Prediction Misleads": in JupyterLab, `notebooks/01_when_prediction_misleads.ipynb`. Run section 0 first: it checks your environment and caches the pgmpy datasets we use later. Then section 1, kidney stones. Its first regression reproduces the model from the slides. The worked example then makes a one-line change: it adds stone size, `size`, to the regression formula. Run it and see which procedure wins. You have about three minutes. Sections 2 and 3 make a similar one-line change for Berkeley and birth weight, and sections 4 and 5 add two more studies; work through them at home. The appendix has more worked examples if you want to go further.

*While they work:*

- Section 0 should print the versions and "Cached pgmpy datasets". "pgmpy is too old" means pgmpy did not install from requirements.txt; a data-path error means the notebook is not running from `notebooks/`, for example because it was moved or downloaded on its own.
- The change is already in the notebook, the formula `"success ~ treatment + size"`; read only `fit.params`, since on 8 count rows the standard errors count rows, not patients.
- The notebook reports B minus A: `treatment[T.B]` is puncture's success rate minus open surgery's, so a positive value favours puncture.
- Help anyone still on setup first; section 1 can wait.
- If someone asks about sections 2 to 5: the changes are add department, drop the weight filter, drop the risks for the crude ratio, and compare the drug-treated cells.

*Debrief (say after):*

Adding stone size flips the sign. The coefficient on puncture, `treatment[T.B]`, goes from plus 0.046 to minus 0.054: open surgery wins by 5.4 points, as the split on the slide showed. Here adding a feature fixed the answer. In section 3 of the notebook, the like-with-like move on birth weight, restricting to low-weight babies, creates the wrong sign. Telling the two apart is what the next section is about.

*If asked:* Adding low weight as a feature, instead of restricting to it, shrinks smoking's coefficient from plus 4.2 to plus 0.8 deaths per thousand but does not flip it; restricting to low-weight babies flips it to minus 14.7.


## Section 2 · Answering “What If?” with Causal Graphs (0:20–0:45)

*Spoken about 18 min, plus hands-on about 5 min.*

### 16 · Workshop Schedule

*≈ 0.2 min spoken*

That closes section 1. For the next 25 minutes we answer "what if?" with causal graphs, and we finish with a short hands-on.

### 17 · The Ladder of Causation

*≈ 1.2 min spoken, 3 clicks*

Judea Pearl sorts causal questions into three rungs, each harder than the one below. We stay with the kidney stones. Rung one is seeing: does puncture succeed more often? That is the probability of success given the procedure. In the records it did, 83 against 78 percent, and every predictive model in section 1 stood on this rung. **[click]** Rung two is doing: what if everyone got open surgery? We write the probability of success given do of T, where "do" means we set the procedure ourselves instead of observing who got it. Every decision in section 1 was a rung-two question. **[click]** Rung three is imagining, about one patient we have already seen. She got puncture and it failed; would open surgery have worked for her? Blame, regret and individual treatment live here. **[click]** Prediction stops on the bottom rung; a causal model lets us climb the ladder. What do we need to know to climb it?

*If asked:* rung three needs the full mechanism, noise terms included; the backup slide "Would They Have Bought Anyway?" in the appendix works one through.

### 18 · Answering “What If?” Needs the Data-Generating Mechanism

*≈ 1.1 min spoken, 4 clicks*

Section 1's three questions, as actions: assign open surgery; change only an applicant's gender, same department; get mothers to quit smoking. **[click]** Each one needs the data-generating mechanism: the cause-effect relationships between the variables. Section 1's models learned associations, and associations do not tell us what an action does. **[click]** For the kidney stones, the mechanism has a shape. Puncture came later and was tried mostly on smaller stones, so stone size shaped who got which procedure, and size and procedure together shaped success. That shape is the causal graph. For rung two, the graph plus data on all its variables is enough: the graph says what causes what, and the data supply the strengths. **[click]** Rung three needs the full mechanism, down to each individual's unobserved noise, which is rarely known. **[click]** So this workshop stays on rung two: a causal graph plus data.

*If asked:* rung two from a graph plus data needs three things: the graph is right, with no common cause left out (our graph assumes nothing else, such as the treatment era, affected both the procedure and success); every variable in it is recorded; and both procedures were given within each stone size.

### 19 · Answering “What If?” with Causal Graphs

*≈ 0.1 min spoken*

First: what a causal graph is, and how it answers a what-if question.

### 20 · What Is a Causal Graph?

*≈ 1.2 min spoken, 2 clicks*

In section 1 we drew a graph for each example, informally. Now we make them precise, starting with Example 1's. A node is a variable. An arrow from X to Y says Y listens to X: its value is set, in part, by X. Stone size affects which treatment the surgeon picks and whether it succeeds; treatment also affects success. **[click]** The same graph as equations. Each variable is a function of its parents, the variables it listens to, and of its own noise term U: everything that sets it that we do not model. Stone size has no parents, only noise. **[click]** In general this is a structural causal model: each variable is set by its parents in a directed acyclic graph, with mutually independent noise; such a model is called Markovian. Acyclic means no variable listens to itself, even indirectly. The graph fixes which variables enter each function, not what the function is, and for rung two that is all we need.

*If asked:* mutually independent noise means no common cause is left out of the graph. A cause nobody recorded still belongs in it, as its own node; we draw such a node dashed and purple.

### 21 · Every Missing Arrow Is a Claim

*≈ 1.3 min spoken, 3 clicks*

What does a graph assume? Look at what it leaves out. The kidney-stone graph links every pair, so it has nothing to test; we turn to Example 2. An arrow is cheap: it only says an effect may exist, of any size, including zero. Example 2's graph has three pairs and two arrows. **[click]** The missing third arrow is the claim. In section 1 we drew Gender to Admitted with a question mark. Leaving it out says that within a department the panels treat men and women alike. **[click]** And a claim can be checked. With no direct arrow, men and women must be admitted at equal rates in every department. The test rejects exact equality, p equals 0.005, entirely because department A admitted women more often, 82 against 62 percent. Without A, p is 0.85. So: no sign of bias against women, but "no direct effect at all" is not exactly true. **[click]** The missing arrows carry the assumptions, and Part 1 turns each one into a test like this.

*If asked:* the test is a chi-square of 18.3 on 6 degrees of freedom: the sum of six continuity-corrected two-by-two tests, one per department. Without the correction it is 19.9, p equals 0.003.
*If asked:* leaving out a hidden common cause, such as ability driving both department choice and admission, is a claim too; Part 1 returns to ability.

### 22 · Quantifying the Arrows: One Table per Node

*≈ 0.9 min spoken, 1 click*

The shape of the graph is not enough to compute what an action does; we also need how strong each arrow is. That sits in one table per node: its distribution given its parents. *[point to the left table]* 24 percent of small stones got open surgery, against 77 percent of large ones: stone size driving the choice. *[point to the right table]* Within each stone size, open surgery beats puncture by 4 to 6 points, and large stones succeed less often under both. Every number comes from the 700 patients. **[click]** Multiply the three tables and you get back the whole joint distribution. That is the causal Markov condition: given its parents, each variable is independent of everything that is not its descendant. Next, the same tables in pgmpy.

*If asked:* for example, 263 of the 343 large-stone patients got open surgery, which gives 0.767.
*If asked:* in Part 1 pgmpy learns tables like these from data.

### 23 · In pgmpy, Each Table Is a TabularCPD

*≈ 0.6 min spoken*

The same graph and tables in pgmpy. The graph is its list of arrows. Each table is a `TabularCPD`: the variable, its number of states, the probabilities, then its parents and their numbers of states. *[point to the grey line]* Each column is one state of the parents and sums to one; for success the columns run small A, small B, large A, large B, so the second row is the 0.931, 0.867, 0.730, 0.688 of the previous slide. `state_names` lets us say "A" instead of 0.

### 24 · A Causal Graph Is a Simulator

*≈ 0.7 min spoken, 1 click*

The graph with its tables is a recipe. `simulate` runs it in causal order, parents first: a stone size, then a treatment for that size, then a success given both. Here are the first three of a million simulated patients. **[click]** The simulated rates match the real ones: 78 percent for open surgery, 83 for puncture. Simpson's paradox again, although nothing in the model is paradoxical: open surgery simply got mostly large stones. We come back to this simulator when we intervene, because an intervention replaces one table.

### 25 · Seeing Filters, Doing Rewrites

*≈ 0.9 min spoken, 2 clicks*

Every decision in our examples was about acting, so here are two different questions about open surgery. Seeing asks: how did the patients who got open surgery do? We filter the rows: 78 percent. Doing asks: how would patients do if everyone got open surgery? We filter nothing. `do` replaces the treatment table with "A for everyone", and the rest of the model runs unchanged: 83 percent. **[click]** Why the difference? The stone sizes. Of the patients who actually got open surgery, 75 percent had large stones. Under the intervention the mix is the whole population's: 49 percent. **[click]** Seeing picks a group; doing keeps everyone. What does doing look like on the graph?

*If asked:* doing "everyone gets puncture" gives 78 percent, so open surgery wins by 5.4 points, roughly the mirror image of seeing.

### 26 · An Intervention Is Graph Surgery

*≈ 1.2 min spoken, 4 clicks*

On the left, section 1's data world: doctors chose, so stone size has an arrow into treatment. **[click]** On the right, the new world: we assign, do of T equals A. That cuts every arrow into Treatment, the red cross. Stone sizes and how patients respond stay as they were. **[click]** In the factorization, the treatment table is struck out and every other table is reused. Average open surgery's success over the population's stone sizes and you get 0.833; for puncture, 0.779. **[click]** An intervention cuts the arrows into the treatment; every other table stays. This confirms Example 1's answer: open surgery is 5.4 points better, the same as comparing within stone size, but now the answer rests on a stated graph, not on a choice of covariates. **[click]** A randomized trial does this same surgery with a coin: the green coin becomes the only parent of Treatment. The marketing emails we meet in Part 1 were assigned by a coin like this.

*If asked:* the 5.4 comes from the exact counts, 5.37; it equals the adjusted regression's 0.054 from section 1 to three decimals, which coincide here, not in general. The three-decimal tables on the slide give 5.32, so pgmpy prints 0.053 in notebook 02.
*If asked:* do of T equals A sets one value for everyone; a trial randomizes T, and comparing its two arms estimates the difference of the two do-queries.

### 27 · Answering “What If?” with Causal Graphs

*≈ 0.1 min spoken*

Second: chains, forks and colliders, and why one move gave three different verdicts.

### 28 · One Move, Three Verdicts

*≈ 1.4 min spoken, 3 clicks*

Graph surgery needed every table. In practice we compare within groups, and in section 1 that one move gave three verdicts. Here are the graphs side by side; grey marks what we compared within. Example 1: comparing within stone size was right; it removed the bias. **[click]** Example 2: comparing within department changed the question, from the total gap, minus 14.2 points, to the direct one, plus 1.8; the arrow marked "direct?" is section 1's question. **[click]** Example 3: comparing within low-weight babies was wrong; it turned a risk ratio of 1.54 into 0.80. The dashed purple node is a cause nobody recorded, as in section 1; it keeps that meaning for the rest of the day. In the numbers the three look alike: an association that changes when you split by a third variable. **[click]** What differs is where the middle variable sits, in red. Stone size drives the choice. Department is caused by gender. Low weight is caused by smoking, and by other causes. The numbers look alike; the arrows decide. To see why: association flows along paths. We start with the simplest, Example 2's chain.

*If asked:* that no statistic separates them is Pearl's point in "Understanding Simpson's Paradox", The American Statistician, 2014.

### 29 · Chain: Why Adjusting for Department Changed the Question

*≈ 1.2 min spoken, 2 clicks*

Association flows along the paths of a graph, like water through pipes, and every middle node is a valve. Example 2 is a chain: gender influences which department someone applies to, and the department sets the admission rate. This graph assumes fair panels, so there is no direct arrow. The valve at Department is open, the hollow symbol, so gender and admission are associated: the 14.2-point gap. **[click]** Now compare within the same department. Department turns grey: we condition on it. The valve shuts, the path is blocked, and with fair panels gender and admission become independent given department. In Berkeley's data what remains is small: 1.8 points, in women's favour. **[click]** Conditioning on a mediator changes the question: from total effect to direct effect. If you want the total effect, conditioning on a mediator destroys part of it. One assumption sits under the direct-effect reading: nothing hidden, such as qualifications, drives both the department and admission.

*If asked:* the only clear department-level gap is department A, and it favours women, 82 against 62 percent.
*If asked:* if qualifications did drive both, department would also be a collider, Gender to Department from Qualifications to Admitted, and comparing within departments would open that path; the collider comes two slides on. Bickel and colleagues assumed equally qualified applicants within a department.

### 30 · Fork: Why Adjusting for Stone Size Was Right

*≈ 1.1 min spoken, 6 clicks*

Example 1: why did adjusting for stone size fix the answer? Two paths connect Treatment and Success. The green one is the causal path. **[click]** The red one leaves through Treatment's back door, through stone size, the middle of a fork. Its valve is open. **[click]** Seeing measures both paths: open surgery looks worse, 0.78 against 0.83. **[click]** Doing cuts the arrow into Treatment, and the back door is gone: 0.83 against 0.78. **[click]** But we can shut the back door without intervening. Condition on stone size: it turns grey, its valve shuts, and the red path fades. Comparing within stone size, observational data recover the doing answer. **[click]** A back-door path starts with an arrow into the treatment. A common cause like stone size opens one; that is what confounding means. **[click]** Conditioning on a common cause, a confounder, shuts the back door. Under this graph, comparing within stone size was right.

*If asked:* the two procedures come from different years, and if the era also changed success, that is a second back door this graph leaves out.
*If asked:* without open surgery's 43 small ureteric stones, all cleared, the gap shrinks to about 2 points; that is a sensitivity check, not a correction.

### 31 · Collider: Why Restricting to Small Babies Was Wrong

*≈ 1.7 min spoken, 3 clicks*

Example 3: why was comparing only small babies wrong? Here is section 1's graph with one other cause recorded: birth defects. Smoking and defects both make babies small, so low weight is a collider, two arrows pointing in, and its valve is shut on its own. *[point to the chart]* The chart counts birth defects, not deaths, in the 2.87 million births that record every anomaly box. Smokers' babies have slightly more defects, 20.6 against 18.2 per thousand. **[click]** Now restrict to low-weight babies. Low weight turns grey, and the valve opens the red path, from smoking through low weight and defects to death. Among small babies the defect rate flips: 44.5 against 48.0. **[click]** This is section 1's "a small baby needs a reason", now as a valve. Once we know a baby is small, learning that the mother smoked makes the other causes less likely. And they are deadlier: among low-weight babies, 284 deaths per thousand with a defect, against 60 without. Low weight plays two roles: on smoking, low weight, death it is a mediator, and conditioning shuts that path; on the red path it is a collider, and conditioning opens it. **[click]** Conditioning on a collider opens a path: selection alone can produce the "protection". It is the exact opposite of Example 1, where conditioning on a fork shut a path.

*If asked:* defects explain only a small part of the death gap; most of it comes from causes nobody recorded.
*If asked:* because low weight shuts one path and opens another, the chain rule does not give smoking's direct effect here.
*If asked:* the 2.87 million are section 1's 3.0 million births minus the 131,153 whose certificates left an anomaly box not stated.

### 32 · Three Valves, One Rule

*≈ 1.1 min spoken, 2 clicks*

The three valves on one slide: not conditioned on the left, conditioned, in grey, on the right. Chains and forks are open until you condition on the middle; colliders are shut until you do. A long path is a series of valves, and one shut valve blocks it. **[click]** d-separation is this rule written down. A set Z blocks a path if the path has a chain or fork whose middle is in Z, or a collider that is not in Z and has no descendant in Z. X and Y are d-separated by Z if Z blocks every path between them. **[click]** The payoff: if the graph says d-separated, the data must show independence, in every distribution that factorizes over the graph. We read independences off the graph with no data and no numbers, and pgmpy applies this rule to any graph.

*If asked:* the descendants matter because conditioning on a child of a collider, such as a hospital record of low weight, also opens it.

### 33 · What a Causal Graph Gives Us

*≈ 1.4 min spoken, 4 clicks*

Section 1 ended with three questions; here they are, in the same words, answered through one lens. Should we switch patients to puncture? No. Stone size is a fork, so we compare within it: open surgery is 5.4 points better. **[click]** Do the panels discriminate against women? No evidence of it. Department is a mediator: within it, the direct gap is plus 1.8 points, in women's favour; the minus 14.2 is the total. **[click]** Does smoking harm babies? Yes. Low weight is a collider, so we do not condition on it: across all babies, 11.9 against 7.7 deaths per thousand. **[click]** Every answer rests on one assumption: nothing hidden drives both ends of each comparison: treatment and success, department and admission, smoking and death. Every common cause must be in the graph, or the answer can be wrong. We come back to this limit in Parts 1 and 2. **[click]** The graph picks the comparison, if no common cause is missing from it. But all three graphs were given to us, three variables each, drawn from domain knowledge. So Part 1 asks where graphs come from. First, notebook 02.

*If asked:* the birth-weight comparison is crude; studies that adjust for the mother's age, education and other risk factors also find that smoking raises infant deaths.
*If asked:* Part 1 meets a cause nobody recorded, ability behind education and income; Part 2 assumes there is none, and every answer holds only under that assumption.

### 34 · Hands-On: Answering “What If?” with Causal Graphs

*≈ 0.7 min spoken; hands-on about 5 min*

Open notebook 02, `02_what_if_causal_graphs`. These are the first pgmpy calls of the workshop, and you have about 5 minutes. Run the imports cell at the top first. Section 1: `get_independencies` prints the Berkeley graph's one claim. Sections 2, 3 and 5, in order: enter the kidney-stone tables, run the simulator, and answer Example 1's what-if with a do-query. Sections 4, 6, 7 and 8 follow the slides one by one, and they are for home; section 8 checks the three valves with `is_dconnected`. Sections 9 and 10 are two more examples for home.

*While they work:*
- Section 5 needs section 2 run first; it uses the `kidney` model built there, and its randomized-trial exercise simulates it with a coin for treatment.
- If someone gets `NameError: name 'DAG' is not defined`, they skipped the imports cell.
- The worked exercises inside sections 2 and 5 (multiply the tables, the truncated factorization by hand, a trial in code) can wait for home.
- If someone asks why pgmpy prints a difference of 0.053, not 0.054: the tables are rounded to three decimals; the exact counts give 5.4 (notebook 01, section 1).
- Check that `get_independencies` prints one line: Admitted independent of Gender given Department.

*Debrief (say after):* The Berkeley graph has exactly one claim, Admitted independent of Gender given Department: the missing arrow. The do-query gave 0.833 for open surgery against 0.779 for puncture, Example 1's answer from a stated graph. At home, section 8 reproduces the three valves with `is_dconnected`, and the remaining sections redo each slide in code, from the truncated factorization by hand to the collider in the 1991 birth defects. Sections 9 and 10 add two examples not on the slides: a hidden cause that recorded proxies cannot remove, and the direction of an arrow.


## Part 1 · Building the Causal Model (0:45–1:55)

*Spoken about 32 min, plus hands-on about 30 min.*

### 35 · Workshop Schedule

*≈ 0.2 min spoken*

It is 0:45. Part 1 runs from now until the break at 1:55, and in it we build the causal model ourselves, for three questions.

### 36 · Three Causal Questions

*≈ 1.7 min spoken, 1 click*

We now have the language: graphs, seeing and doing, back doors. For the rest of the workshop we apply it to three questions with real data. On the left, marketing. A retailer emailed some of its customers. If it emailed everyone, with either of its two emails, rather than no one, would more of them visit the website? A coin assigned the emails, hence Email's red border, so we know the true effect and can check our methods against it. In the middle, biology. Silencing a gene is an intervention. Which other genes respond, and can we predict that from cells nobody touched? On the right, society. Nobody assigned education, and people who studied longer differ in other ways too. Ability, dashed in purple, is a hidden cause: it may drive both education and income, and the census does not record it. From here on, purple always marks a cause nobody recorded. Three fields, one question: what happens if we intervene? **[click]** Each connects to what we saw earlier. The coin is a randomized trial, the same cut as graph surgery. A knockdown is graph surgery done in the lab. And ability is a common cause like stone size in Example 1, except that nobody recorded it, so we cannot adjust for it. We come back to it in Part 2. Let's meet the data.

### 37 · The Datasets

*≈ 1.3 min spoken*

Marketing is the Hillstrom email data: 64,000 customers, randomly sent a men's email, a women's email, or no email, and followed for two weeks. The treatment is either email against none. We mostly use the website visit as the outcome. Purchases are rare, about 1 percent, so their effect is noisy. Biology is a Perturb-seq screen in K562 cells. Each cell has one gene knocked down, and 10,691 control cells have none. The notebooks use an extract of 19 genes and about 15,000 cells. Society is the 1994 US census extract: education, occupation, demographics, and whether income exceeds 50,000 dollars. Now look at the ground-truth row. Marketing and biology carry their own answer key, in green: the experiment and the knockdowns. The census has none. We use the first two to check the methods we then have to trust on the third: marketing is our benchmark in both parts. Part 1's first hands-on starts by loading all three. To ask what-if questions of these data, we need a model. Where does it come from?

### 38 · Where Does the Model Come From?

*≈ 1.2 min spoken, 3 clicks*

So far every model was simply given: the kidney-stone graph with its tables, and the graphs of Examples 2 and 3. Part 1 asks where such a model comes from, starting with the graph. One route is by hand, from domain knowledge. That works with a handful of variables and a clear time order, as for income. **[click]** When nobody can draw the graph, as for 622 genes, we learn it from data: causal discovery. In between, knowledge constrains what the data may say: an expert's time order on the census. **[click]** Then the parameters: one table or regression per node, fitted from data. And checks throughout. Does the graph pass its independence tests? Does data simulated from the model look like the real data? Do its predictions hold up when we intervene? **[click]** Why spend an hour here? This is where knowledge and data enter the analysis. Every later answer is only as good as this model.

### 39 · Part 1: Building the Causal Model

*≈ 0.1 min spoken*

Part 1 has these five steps, in this order. We start with a graph drawn by hand.

### 40 · By Hand: Encoding Domain Knowledge

*≈ 1.5 min spoken, 3 clicks*

Drawing by hand starts with time. Lay the variables out by when they are settled. Age, which in a 1994 snapshot means birth year, and sex are fixed at birth. Education is settled at school, occupation at work, and income comes last. **[click]** An arrow can only point forward in time, so the time order fixes the direction of every arrow between tiers. Which arrows exist is knowledge. Education shapes the job and the pay. Sex affects occupation and pay. Age affects schooling, through cohorts, and pay, through experience. The caption says what the graph assumes: no hidden cause. Ability, from the three questions, is not in it; we assume nothing unrecorded drives two of these variables. Nothing in the census can test that; only knowledge or an experiment can rule it out. **[click]** In pgmpy, a `DAG` is just the list of its edges. Notebook 03 builds this graph, and the marketing graph, the same way. **[click]** Time order sets each arrow's direction; knowledge decides which arrows exist. But the arrows we leave out are claims too. This graph makes three: age and sex are unrelated, sex does not affect education, and age affects occupation only through education. Can we test them?

### 41 · Missing Arrows Are Testable

*≈ 1.2 min spoken, 3 clicks*

Take the third claim: age changes occupation only through education. Graph 1, at the top, has every arrow. It is compatible with any data, so it makes no prediction we could check. **[click]** Graph 2 drops the arrow from age to occupation, the dashed grey line. By d-separation, the valve rule, it now predicts something: age and occupation are independent among people with the same education. The claim at the bottom is a statement about data. **[click]** So a conditional independence test can check it. If the test rejects it, the graph is wrong somewhere. **[click]** If it does not, the graph survives, but it is not proven. Another graph may imply the same independences. Some hidden causes change none of them: a hidden cause of education and income, such as ability, leaves all three of ours unchanged. Or the test may lack power. A test can reject a graph, never prove it. Next, this test and the other two, on the census.

*If asked:* A rejection can also come from the test's own model, such as an assumption of linearity, rather than from the graph.

### 42 · Checking a Graph Against Data

*≈ 1.1 min spoken, 2 clicks*

Here is the income graph, with its three missing arrows dashed. pgmpy's `ImpliedCIs` turns each missing arrow into one independence, one row of the table. These are selected checks, not every implication of the graph. Then it tests each row on the census. **[click]** All three fail at the 5 percent level. But we have 32,561 people, and with that many, even negligible dependences are significant. So read the right column too: the effect size, partial eta squared. It measures how strong the dependence is; it is not a causal effect. And the three sizes are far apart: 0.028, 0.008 and 0.0002. **[click]** Here is your question for the hands-on: which of these three failures is a missing arrow? And what could explain the other two? Hold your answer. You will work it out in notebook 03, and we come back to this slide afterwards.

*If asked:* These are three tests at once. With a Bonferroni correction, 0.05 over 3, about 0.017, education and sex, at 0.027, would no longer be rejected; the other two fail at any conventional level.

### 43 · Hands-On: Building and Checking Graphs

*≈ 0.7 min spoken; hands-on about 10 min*

Open notebook 03, building the graph. We have about 10 minutes. Run sections 1 to 3 first: they load the three datasets. Sections 4 to 6 build the income graph by hand, list its testable claims and test them. Section 6 is the question from the slide: which of the three failed tests is a missing arrow? Decide before you read the notebook's answer. Section 7 repeats the steps on the marketing graph; it is for home.

*While they work:*

- A `NameError` on `income` or `mkt` means sections 1 to 3 were skipped: run all cells above section 4.
- About halfway through, poll the room on section 6: hands up for each of the three rows as the missing arrow.
- If someone reaches section 7 and asks why marketing's weakest test (p = 0.011) and Fisher's C (p = 0.070) differ: Fisher's C tests its own basis, conditioning on parents, rather than pooling the seven rows.

*Debrief (say after):*

The next slide answers the income question I asked you.

### 44 · Checking a Graph Against Data

*≈ 1.5 min spoken, 2 clicks*

The largest dependence by far is age and occupation given education: 0.028, in red. Size alone does not add an arrow; a reason does. People move into other jobs with experience. So Age to Occupation belongs in the graph, the green arrow, and we carry this revised graph through Part 1. **[click]** Age and sex are not a missing arrow: neither causes the other. Women in this extract are younger, 36.9 against 39.4 years. Our hypothesis is selection: the extract keeps only people who worked and reported some income. Working is a common effect of age and sex, and selecting on it opens the collider, as with the small babies. The data cannot confirm this, and the revised graph still fails this test. **[click]** Education and sex: mean education differs by only 0.07 levels between women and men. Tiny on average, so we keep the graph for now. Notebook 05 treats education as 16 categories, and its simulation check shows where the difference hides. Passing every test would still not prove the graph, but a failed test tells us where to look. Drawing and checking by hand worked for five variables. What about 622 genes?

*If asked:* Education is coded numerically here, so Pillai's trace tests only the difference in means.

### 45 · Part 1: Building the Causal Model

*≈ 0.1 min spoken*

Next step: learning the graph from data, causal discovery.

### 46 · Can the Data Draw the Graph?

*≈ 0.8 min spoken, 1 click*

Where do we get a graph when there are too many variables to draw? On the left, income: five variables and a clear time order. We drew it by hand and checked it against data. On the right, the Perturb-seq data: 622 genes. Nobody knows that wiring, and nobody can draw it. **[click]** Causal discovery learns the graph from data, adding knowledge where we have it. In this block we look at what the data can and cannot decide, how knowledge and interventions help, and how to check any graph. First, how a discovery algorithm works, on three variables where we know the answer.

### 47 · How PC Learns a Graph

*≈ 1.8 min spoken, 4 clicks*

Before 19 genes, the smallest case where we know the answer: three variables from the marketing question, where a coin assigned the emails. PC is the algorithm we will run on the genes. It starts with every pair linked, with no directions. **[click]** Then it tests each pair, alone and given the third variable. Email and past spending are independent, with a p-value of 0.75: the coin ignored spending. So PC removes that link. The other two pairs stay dependent, with p-values below ten to the minus 60. **[click]** Then it orients. PC records what separated email and past spending: nothing, the empty set, so Visit was not needed. In a chain or a fork through Visit, we would need Visit to separate them; only a collider leaves them independent on their own. So both arrows point into Visit. **[click]** Those are the arrows we expect: the coin set the email, and past spending comes before the visit. In pgmpy it is one call, `PC(ci_test="pearsonr").fit(data)`, and it returns exactly this graph; notebook 04, section 1, shows the tests. **[click]** Read causally, this graph rests on three assumptions. No hidden common cause: every common cause of two variables is in the data. No cycles. And faithfulness: every independence comes from a missing arrow, not from two paths that happen to cancel. Hold on to the first one: the genes are about to test it.

*If asked:* A collider should also make email and past spending dependent given Visit. Here that dependence is too weak to detect, a p-value of 0.27, because each arrow is weak. PC does not need that test: it orients from the separating set.

### 48 · Biology: Which Gene Regulates Which?

*≈ 0.7 min spoken, 1 click*

The data come from a Perturb-seq screen in K562, a leukemia cell line. In each cell, CRISPR interference represses one gene, and then the whole transcriptome is read. These are the 622 genes nobody can draw. Take one correlated pair, TPX2 and NUF2. In the 10,691 unperturbed cells, their correlation is 0.27. On the left are three graphs: TPX2 causes NUF2, NUF2 causes TPX2, or a hidden common cause drives both. All three fit that correlation equally well. **[click]** For most gene pairs, nobody knows which graph is true. So let's do what predictive machine learning would do.

### 49 · Will Knocking Down TPX2 Lower NUF2?

*≈ 1.6 min spoken, 3 clicks*

On the left, TPX2 against NUF2 in 10,691 unperturbed cells, shaded by a mitosis score from seven other marker genes. Cells with high TPX2 tend to be in mitosis, the darker purple, and to have high NUF2. A predictive model trained on these cells says: where no TPX2 is detected, there is 45 percent less NUF2 than in the average cell. That is the seeing answer, the red dot. Read as a recipe: target TPX2 to lower NUF2. This time we can check it. **[click]** The doing answers, the green dots. When CRISPR knocks TPX2 down to zero, in 212 cells, NUF2 moves by minus 2 percent, and the interval easily covers zero. The reverse, knocking down NUF2, moves TPX2 by plus 3 percent. **[click]** Why did they look linked? Both are mitosis genes. They rise and fall with the cell-cycle phase, and no column records the phase. It is a hidden common cause, purple and dashed like Ability, but here we can see what it does. **[click]** No detectable drop: a hidden common cause makes TPX2 predict NUF2, without making it a lever. It also breaks PC's first assumption. We run PC on all 19 genes anyway, 9 cell-cycle and 10 ribosomal, and see what it gets right and wrong.

*If asked:* The two comparisons have different baselines. The minus 45 percent is against all control cells; against cells with TPX2 detected the gap is 49 percent, with a regression t statistic of 13.7. The knockdown interval runs from about minus 22 to plus 20 percent, so a smaller effect remains possible.

### 50 · PC Finds Two Gene Modules, Leaves Nine Edges Undirected

*≈ 1.6 min spoken, 2 clicks*

Here is the gene network no one could draw, learned by PC as on the three marketing variables, now with 19 of the 622 genes. It deletes an edge whenever two genes are independent given some set of at most three others, using a partial correlation test. Then it orients the colliders and whatever follows from them. We ran it on 3,000 unperturbed cells and kept the knockdown cells aside to check the graph later. It took about a second. The result splits into two modules, cell cycle on the left and ribosome on the right, with no edge between them. The data recover the coarse structure of the biology. **[click]** But 9 of the 59 edges stay undirected, in red. They form a group of three and a group of four ribosomal genes, all linked to each other, and 144 different DAGs fit them equally well. PC returns a class of graphs, not one graph. **[click]** If there is no hidden cause, the data show which genes are linked, but not always which way. Here there is one: among the cell-cycle genes PC drew TPX2 to NUF2, the arrow the knockdown just contradicted. We check every arrow against the knockdowns later. First, why did 9 edges stay undirected?

*If asked:* `return_type="dag"` picks one arbitrary member of that class, as notebook 04 does.

### 51 · What Independences Alone Cannot Determine

*≈ 1.6 min spoken, 3 clicks*

Why did 9 gene edges stay undirected? On the left are a chain, the reversed chain and a fork. All three imply exactly the same independence: X and Z are independent given Y. On the right, the collider implies the opposite: X and Z are independent on their own, and dependent given Y. **[click]** Graphs that imply the same independences are called Markov equivalent, and no test on observational data can tell them apart. The data identify a class of graphs, the CPDAG. The collider whose two parents are not adjacent, an unshielded collider, is the one pattern the data can see, so PC orients those colliders first. Then Meek's rules orient any edge whose other direction would create a new collider or a cycle. **[click]** The remaining directions need something beyond independences: knowledge, interventions, or assumptions about the functional form, such as non-Gaussian noise. **[click]** Independences fix the skeleton, the colliders and the arrows they force; the rest stays undirected. On the gene graph, only 15 of the 50 directed edges sit in a collider; the other 35, TPX2 to NUF2 among them, were forced by the rules. Does an undirected edge matter for a question? Two census graphs the data cannot tell apart.

### 52 · Same Data, Two Graphs, Two Answers

*≈ 1.4 min spoken, 3 clicks*

Here is one, on the census. Two graphs over education, occupation and income. They differ in one arrow: on the left, education causes occupation; on the right, occupation causes education. Each has an arrow between every pair, so each can fit any table. pgmpy fits both to the 30,718 people with an occupation, and their joint distributions agree to every decimal. **[click]** Now ask both a rung-2 question: if everyone had a professional job, what share would earn over 50K, against everyone in a service job? On the left, education is a common cause, so doing removes it: 30 percent against 8, a 22-point effect. On the right, occupation has no parents, so doing equals seeing: 45 percent against 4, a 41-point effect, almost twice as large. **[click]** No test on these data can choose between the two graphs, and more people would not help. Knowledge can: a job cannot change finished schooling, so the right-hand arrow turns red. **[click]** Both graphs fit the data; knowledge picks the right one. So how do we give pgmpy what we know?

*If asked:* Adult education exists, but the census records the highest degree, which is mostly settled before work.

*If asked:* Equal fit is not equal precision. Only one doctorate holder works in a service job, and that one person contributes 0.013 of the left graph's 0.076; notebook 05, section 2, shows what a prior does to such cells.

### 53 · Expert in the Loop: Data Propose, an Expert Orients

*≈ 1.6 min spoken, 2 clicks*

pgmpy takes knowledge in two ways. Up front, as an `ExpertKnowledge` object: time tiers, forbidden or required arrows; notebook 04, section 3. Or on demand: `ExpertInLoop` asks only where the data need it. Follow the loop from the top left. Test every pair given the current graph. Take the strongest association the graph does not yet explain. Ask the expert, the bold box, which way the arrow points. Add it, and test again; arrows the data no longer support are removed. A "don't know" skips the pair, and the loop stops when every association is explained or skipped. **[click]** On the census: eight variables, 28 pairs, and the expert was asked about only 12. Our expert knows only the time order, so it said "don't know" for three pairs within one tier, such as sex and race. The result: 9 arrows, none pointing back in time; PC without knowledge points 4 of its 16 back in time. **[click]** The data choose which pairs to ask about; the expert chooses the direction. The expert can be a person, a rule like our time order, or a language model; the notebook shows one, and what one wrong answer does. Either way, the expert alone decides the directions. To check a direction, we need an intervention.

*If asked:* "Explained" here means no remaining partial correlation of at least 0.1 in absolute value. The three skipped pairs stay above it, at 0.10, 0.11 and 0.20, because the expert declined to orient them.

### 54 · Part 1: Building the Causal Model

*≈ 0.1 min spoken*

Next: validating the graph, wherever it came from.

### 55 · Scores Can Disagree with Interventions

*≈ 2.3 min spoken, 5 clicks*

A graph drawn by an expert is as much an assumption as one learned by PC, and we check both the same way. The census has no experiments, so the income graph got only checks against data; the gene graphs can get both. Next to PC we put score-based search, here hill climbing: start from an empty graph, and add, remove or reverse one arrow at a time while a score improves. Against data, Fisher's C, which tests all the implied independences at once, rejects both graphs. The second row is the score, BIC, on 3,000 held-out control cells: log-likelihood minus a penalty for the number of parameters. **[click]** Higher is better, so the score prefers hill climbing. **[click]** Now the knockdowns. Each graph predicts that silencing a gene changes its descendants. The row is precision, the share of predicted responses that happen. PC: 30 of 75, 40 percent. Hill climbing: 34 of 145, 23 percent, below the base rate: 26 percent of all pairs respond anyway. The knockdowns prefer PC, the opposite of the score. **[click]** And a non-causal baseline, "genes correlated with the target respond", beats both: 53 percent. **[click]** Why so poor? Two of PC's assumptions fail. Cell cycle: the hidden phase. Only 1 of the 72 cell-cycle pairs responds, yet PC predicts 32 responses there and none holds; its arrows are the phase's correlations, like TPX2 to NUF2. Ribosome: cycles. 65 of the 90 ordered pairs respond, at least 20 in both directions, and a DAG can predict at most one direction per pair. Correlation is symmetric and predicts both. So this is not seeing beating doing: the real system has cycles, which a DAG cannot represent. **[click]** Hand-drawn or learned: check against interventions, not only scores. A better score is not a more accurate graph, and only interventions tell which method wins on real data.

*If asked:* A gene counts as responding when its Welch t statistic on log expression is beyond 5; the correlation baseline predicts the genes with an absolute correlation above 0.2. It used all 10,691 control cells, the graphs 3,000; on the same 3,000 it gets 55 of 106, 52 percent.

*If asked:* With a known reference graph, as for the protein network in notebook 04, section 8, we can also compare edges directly, with SHD and confusion matrices.

*If asked:* PC's numbers use one arbitrary DAG from its 144-graph equivalence class; across the class its precision runs from 36 to 41 percent.

*If asked:* Hill climbing finds more true responses than PC, 34 against 30, but predicts many more, including 67 across the two modules, of which 4 hold.

*If asked:* On yeast deletions, a causal method found three times as many true effects as Lasso (Maathuis and colleagues, 2010), though a rerun on newer yeast data finds a smaller gap.

### 56 · Hands-On: Causal Discovery

*≈ 1.2 min spoken; hands-on about 12 min*

Open notebook 04, causal discovery. About 12 minutes, for sections 0 to 2. Section 0 is the TPX2 and NUF2 hook. Section 1 runs PC, first on email, past spending and visit, then on the 19 genes. Section 2 fits the two census graphs and asks both the same what-if question. Each run takes well under a second. The rest, listed on the slide, is for home: knowledge up front, the expert in the loop, and the scores against the knockdowns.

*While they work:*

- Sections build on each other: a `NameError` means a skipped section, so run the cells above it.
- Section 1 should print the separating set `()` for email and past spending, and the edges email to visit and log_history to visit.
- On the genes, PC finds 59 edges, 9 of them without a direction.
- For home: the language-model cell in section 5 is off by default (`USE_LLM = False`); turning it on needs `litellm` and a provider key (`GEMINI_API_KEY` for the default model), and it sends only the variable descriptions.

*Debrief (say after):*

On email, past spending and visit, PC removed the one link between independent variables and found the collider at visit. On the genes it found 59 edges and left 9 undirected. And the two census graphs fit the data equally well, to every decimal, yet answer plus 22 and plus 41 points. We now have graphs, drawn and learned, and checks for both. Next, we give a graph its numbers: fitting the parameters.

### 57 · Part 1: Building the Causal Model

*≈ 0.2 min spoken*

We now have graphs, drawn by hand or learned from data. The last steps of Part 1 put numbers on a graph and then run it: first, fitting the parameters.

### 58 · Counting Recovers the Tables

*≈ 1.3 min spoken*

A graph says which tables exist; the data fill them in. Here is the census graph we drew by hand earlier in Part 1, `income_graph` in the code, with the arrow from age to occupation that its tests added: 30,718 people with a recorded occupation, and age cut into four groups.

For discrete variables, the maximum-likelihood table is just counting. Each entry is the share of rows with that parent combination that have that value. Look at the right column: of the 12,198 people aged 30 to 44, 2,359 have education level 13, a bachelor's degree. That share is 0.193, exactly the number `get_value` returns on the left. `fit` does this counting by default.

Counting works when every combination of parents has plenty of people; for combinations with almost nobody, a prior adds pseudo-counts, in notebook 05. Continuous variables work the same way, with a regression in place of each table; we will meet that on the genes. With the tables fitted, the model can do more than describe the data.

*If asked:* When each row stands for many people, as in a table of counts, pass the counts as `sample_weight`.

*If asked:* Income has 1,792 combinations of parent values, and 674 of them have nobody in the data; maximum likelihood leaves those at one half.

### 59 · Part 1: Building the Causal Model

*≈ 0.2 min spoken*

The tables are fitted. The last step of Part 1 is to run the model forward and use it as a simulator.

### 60 · The Learned Model Is a Simulator

*≈ 1.1 min spoken*

A fitted network is a simulator. `simulate` runs the tables in causal order, parents first, as it did for the kidney-stone model in Section 2. The difference is that nobody typed the probabilities: pgmpy counted them from the census.

Here we simulate a million people and compare them with the census. Look at the table. Among high-school graduates, level 9, 16.3 percent earn over 50K, in the simulation and in the real data. Among bachelor's graduates, level 13, the simulation gives 40.3 percent against 42.0 in the census. *[point to the red .403]*

That small gap is the point. The census graph leaves arrows out, so a match is not guaranteed, as the grey line says. That is what makes simulation a check: if simulated data do not look like real data, the graph or the tables are wrong.

Let us run that check across all 16 education levels.

*If asked:* The kidney-stone graph of Section 2 had every possible arrow, so it would reproduce any data; only a graph with missing arrows can fail this check.

### 61 · Simulated Data Should Look Like Real Data

*≈ 1.5 min spoken, 2 clicks*

All 16 education levels: the share of high earners in the census in black, and among a million simulated people in red. The bottom panel shows the difference. Most levels agree within a point. The model falls short at 13, the gap we just saw, and at 15 and 16, worst at level 15, professional school: the model says 0.68 and the census says 0.74. *[point to the red annotation]* Why? The graph says sex and education are independent. In the data, women are 32 percent of people overall, but only 16 percent of level 15. Our earlier test in notebook 03 coded education as a number, so it compared only the means, 10.0 for women and 10.1 for men. The simulation over 16 levels shows where the dependence hides. **[click]** Add the arrow from sex to education, refit, and simulate again: the green triangles match the census within 0.01. **[click]** The misfit exposed a missing arrow. From here on, the census graph has it.

So far we have only filtered the simulated people. A simulator can also set a variable: `simulate` with `do` performs the graph surgery of Section 2. On the census, Part 2 does that exactly; on the genes, real knockdowns can check it.

*If asked:* The effect of education on income is unchanged, 0.048 either way, because its do-query never uses education's own table; the valid adjustment sets do change, and only age and sex together remain valid, the set Part 2 uses.

### 62 · A Learned Model Is Only as Good as Its Graph

*≈ 1.7 min spoken, 2 clicks*

The genes can be fitted too: each gene becomes a linear regression on its parents in the PC graph, a linear Gaussian network, fitted on the control cells. Set a gene to its knockdown level with `simulate` and `do`, and read off every other gene. Green dots are observed in the knockdown cells, blue diamonds predicted. This is the PC graph that got 40 percent of its response predictions right; fitted, it also predicts how much.

Left: RPS12 knocked down. The direction is right, but the sizes are not. For RPS6, RPS9, RPS19 and RPL23, the model overshoots, partly because a straight line is extrapolated far below the control cells: the knockdown takes RPS12 down by 2.9, to 1.4, below every control cell, on log-counts that cannot go below zero. For RPS3 and RPL31 it predicts nothing, because in the learned graph no directed path leads to them from RPS12. *[point to the red label]* **[click]** Right: TPX2 knocked down. The model predicts drops that barely happen. NUF2: predicted minus 0.18, observed minus 0.02. That is the arrow from TPX2 to NUF2 that PC's rules forced: the hidden phase's correlations became arrows, and the fitted model inherits them. **[click]** Parameters cannot fix a wrong graph; where you can, validate with interventions. This gene graph failed the knockdown check, so Biology stops here; after the break, Part 2 carries Marketing and Income forward.

*If asked:* Averaged over all ribosome knockdowns the prediction even matches, minus 0.26 against minus 0.27, but only because overshoots cancel misses: of 65 clear responses the model predicts 30 and calls 35 no change.

*If asked:* RPS19 is a sink in the learned graph, so it is predicted to affect nothing, yet its knockdown lowers every ribosomal gene; these genes lower one another in a cycle, which no DAG can represent.

### 63 · Hands-On: Fitting and Simulating

*≈ 0.6 min spoken; hands-on about 8 min*

Open notebook 05, fitting and simulating. You have about 8 minutes. Section 1: count a census table yourself with pandas. Sections 5 and 6: simulate a million people from the census model, reproduce the misfit at the top levels, and refit with Sex to Education. Sections 2 to 4, priors, the gene network as regressions and EM for the hidden phase, and sections 7 and 8, simulating with `do` and predicting knockdowns, are for home.

*While they work:*

- Section 1: the pandas count should give 2,359 of 12,198, 0.193, the table entry.
- Section 5: 16.3 percent of simulated high-school graduates earn over 50K, as in the census.
- Section 6 simulates a million people twice; it takes a few seconds.

*Debrief (say after):* Counting by hand gave 2,359 of 12,198, 0.193, the same entry as the table. The simulation fell short at levels 13, 15 and 16, by up to 0.067 at level 15, until Sex to Education went in; then every level matched within 0.01. For home: priors for the sparse cells, EM for the hidden phase, `simulate` with `do`, and the knockdown predictions, where RPS19 has no children in the learned graph, yet its knockdown lowers every ribosomal gene. Every answer of a fitted model trusts its graph and every table. After the break, we ask when that trust is justified.


## Break (1:55–2:10)

*Spoken about 0 min.*

### — · Break

*≈ 0.2 min spoken*

That is the end of Part 1. We take fifteen minutes: please be back at *[say the clock time, 2:10 on the schedule, and write it on the board]*, when Part 2 asks when we can trust the answers this model gives.


## Part 2 · Inference (2:10–2:50)

*Spoken about 22 min, plus hands-on about 16 min.*

### 65 · Workshop Schedule

*≈ 0.1 min spoken*

Welcome back. This is Part 2, Inference: about 40 minutes, then the wrap-up.

### 66 · The Model Answers. When Can We Trust It?

*≈ 1.6 min spoken, 3 clicks*

Part 1 ended with a fitted model that simulates the census; with `do`, it also answers what-if questions. The strip at the top is the whole workflow: a causal model, then identification, then estimation. Part 1 was the first box; Part 2 is the other two. **[click]** Every answer from the model trusts two things. First, that the variables we recorded can answer the question at all. Suppose ability, in purple, drives both education and income. The census has no ability column, so the model has no table for it: the fitted network silently assumes it does not exist. With these two purple arrows, no formula in the recorded variables gives the effect of education: it is not identified. Checking whether the recorded variables can answer the question, from the graph alone, is identification. **[click]** Second, that every table is right. That is estimation, and there are two routes: use the whole fitted model, or estimate only the terms the formula needs. **[click]** From here on we assume ability away, as the census graph does: its arrows fade to grey. Our running question for Part 2: how much would income change if we changed someone's education? That is the total effect, along every causal path: the direct arrow and the path through occupation.

*If asked:* The three steps are Pearl's inference engine from the introduction of The Book of Why: assumptions and a query go in, an estimand and then an estimate come out.

*If asked:* Identification takes the graph as given; it cannot detect a common cause the graph leaves out.

### 67 · Part 2: Inference

*≈ 0.1 min spoken*

First, identification: can the variables we recorded answer the question at all?

### 68 · Experiments Measure Doing Directly

*≈ 1.6 min spoken, 3 clicks*

Start with the easy case: an experiment, the A/B test every product team runs. In the Hillstrom data, 64,000 customers, a coin decided who got an email. There were three equal arms, a men's email, a women's email, or none, so two thirds got an email. The coin, in green, is the only thing that points into Email. **[click]** So nothing about the customer, past spending or how recently they bought, can point into Email: the grey dashed arrow is crossed out. There is no back door. **[click]** Then seeing equals doing. This is the quantity all of Part 2 estimates, the average causal effect: the visit rate if we emailed everyone, minus the visit rate if we emailed no one. With a coin, each arm is a small copy of one of those worlds, so the plain difference in visit rates, 16.7 percent against 10.6, is the causal effect: 6.1 points. This is the coin from the graph-surgery slide, and we will use this number as the truth later. **[click]** But experiments are the exception. We cannot assign years of schooling at random, withhold surgery from severe cases, or rerun last year's targeted campaign. The usual situation is observational data plus a graph that encodes what we know.

So how do we get doing from seeing?

*If asked:* "Email" pools the two versions, half each: men's 18.3 percent, women's 15.1. The 6.1 points are the effect of being sent an email from this mix, whether or not it was opened: an intention-to-treat effect.

### 69 · Identification: From Seeing to Doing

*≈ 2.0 min spoken, 3 clicks*

Back to the census: E is education level, and I is 1 for income over 50K. The question: what share would earn over 50K with a bachelor's degree, level 13? That is P of I equals 1 given do E equals 13. The fitted network can answer it by cutting the arrows into education, but only because every variable in its graph was recorded. If the graph has a cause nobody measured, like ability, we cannot fit its table. So we start from the causal question and the graph. **[click]** Identification asks: can we rewrite the question as a formula in probabilities of observed variables only? No data yet; this is reasoning about the graph. **[click]** If yes, estimation plugs in the data. For education, the formula adjusts for age and sex, and the fitted network evaluates it as 0.394; we compute it in Estimation, on Querying the Fitted Model. Below it is seeing: before the break, 42.0 percent of people with a bachelor's degree earned over 50K. Seeing overstates doing. About 2 of the 2.6 points come from people with a degree differing in age and sex: averaging over the census's own age and sex mix gives 0.399. The last half point is the network's assumption that age and sex are independent. **[click]** Why this works: if two worlds with the same graph produce exactly the same data but different answers, no amount of data can decide between them. Identifiable means that cannot happen. If the answer is no, more of the same data will not help: we need more assumptions or an experiment.

*If asked:* 0.394, 0.399 and 0.420 all use the 30,718 people with a recorded occupation.

### 70 · With Everything Observed, Adjust for the Parents

*≈ 1.7 min spoken, 3 clicks*

The easy case first. If every variable in the graph is recorded, identification is always possible: adjust for the parents of the treatment. Two graphs here, Marketing on top and Income below. **[click]** Marketing, as the caption says, is last year's targeted campaign, not the experiment: the team emailed recent, high-spending customers. We build that campaign from the experiment in a few slides. So Email has two parents, past spending and recency, shaded grey because we condition on them. **[click]** Income: education's parents are age and sex. Sex comes in through the arrow the simulation check found before the break. **[click]** The formula averages the outcome, given the treatment and the parents, over the distribution of the parents. It needs two things. Every parent observed: one hidden cause of the treatment and it fails. And positivity: every value of the treatment must occur in every combination of the parents. Why does it work? Parents come before the treatment, so they cannot be mediators. And every back-door path starts with an arrow from a parent into the treatment, so conditioning on all the parents blocks every back door at its first step. With everything observed, nothing is left to identify. The question becomes which set to use: the parents are one valid set, not the only one.

Which recorded variables may we adjust for, and which not?

*If asked:* Recency also points into past spending, as in notebook 03's marketing graph: recent buyers have spent more. It changes nothing here, since both are parents of Email.

*If asked:* Parents that were never recorded, such as ability, are the hard case: the census graph assumes them away.

### 71 · Which Variables Should We Adjust For?

*≈ 1.5 min spoken, 3 clicks*

This is Three Valves, One Rule from Section 2, now as advice: which recorded variables should we compare like with like on? Three patterns, three answers. **[click]** A confounder, a common cause like stone size for surgery: adjust. It is the back door, and comparing within its levels shuts it. **[click]** A mediator, on the causal path: do not adjust if you want the total effect. Occupation, for education: comparing within occupations removes the part of education's effect that works through the job. It answers a different question, the effect of schooling at a fixed occupation. In the census, adding occupation shrinks the estimated effect of education by 30 percent. **[click]** A collider, a common effect: do not adjust. Here Z is caused by X and by W, another cause of Y. Conditioning on Z opens the path from X through Z and W to Y, which was shut. That is the low-birth-weight babies: smoking, low weight, another cause such as a birth defect, death. So controlling for everything is not the careful choice. It is often the wrong one: in the census, adjusting for all seven recorded covariates shrinks the education estimate by 38 percent.

*If asked:* The numbers are from a linear probability model of earning over 50K, per education level: 0.054 adjusted for age and sex, 0.038 adding occupation, 0.034 with all seven covariates (notebook 06, section 6). All of them assume no hidden ability.

*If asked:* Adjusting for a mediator does not by itself give the direct effect either: anything unrecorded that drives both occupation and income would bias it.

### 72 · The Back-Door Criterion

*≈ 1.4 min spoken, 2 clicks*

Here is the general rule behind those three panels: the back-door criterion. A back-door path starts with an arrow into the treatment, and it carries association that is not effect. In the income graph, the red paths are two of the back doors from education, through age and through sex. Two more open ones continue through occupation, from age and from sex. The green paths are causal: the direct arrow and the path through occupation. The valves above age and sex are open. **[click]** Condition on age and sex, grey now, and both valves shut. Every back door is blocked, so Z is age and sex, and the formula in the box gives the doing quantity. The box also asks that Z be observed, and positivity: every value of the treatment must occur within every group of Z. **[click]** So there are two rules for the graph. Shut every back door. And touch nothing downstream of the treatment: occupation is a descendant of education, so it is never in Z. The green paths stay open.

The rule is mechanical, so the computer can apply it.

*If asked:* The income graph has six back-door paths from education to income. Four are open: the two red ones and the two that continue through occupation. The other two pass through occupation as a collider, where the arrows from age and from sex meet, and are shut already. Conditioning on age and sex shuts all six.

*If asked:* Adjustment covers most practical cases; when no valid set exists, pgmpy's `Frontdoor` and `ID` go further, in notebook 06, section 7.

### 73 · pgmpy Finds Adjustment Sets

*≈ 1.1 min spoken, 1 click*

We give pgmpy the graph, the income graph as revised in Part 1, with age to occupation and sex to education, and its roles: education is the exposure, income the outcome. `Adjustment` with variant all returns every valid adjustment set. **[click]** Here there is exactly one: age and sex. Age shuts the back doors through age, and sex those through sex, including the direct one from education back to sex and on to income. Without the arrow we found by simulation, age alone would also have been valid. Occupation never appears: it lies on a causal path from education to income.

One caveat. This graph has no node for ability, so age and sex are valid only if there is no hidden common cause of education and income. The graph assumes it away; only knowledge or an experiment can rule it out.

*If asked:* pgmpy checks the complete adjustment criterion, which forbids the nodes on causal paths and their descendants. The back-door rule's "no descendant of the treatment" is stricter: sufficient, not necessary. So a descendant of education that lies off every causal path could appear in a returned set; for this graph the two rules agree.

*If asked:* A graph can have several valid sets. The census graph learned with time-order knowledge in notebook 04, section 3, has three: age, race and country of birth; age, sex and race; and all four. Each contains age and race, with sex, country of birth, or both. None contains hours or marital status: the time order placed them after education.

### 74 · A Targeted Campaign With a Known Answer

*≈ 1.3 min spoken, 3 clicks*

How do we test methods meant for observational data? We need a case where we know the answer. The experiment gives it: a coin chose, so the difference in means, 6.1 points, is the truth. **[click]** Now we break the randomization. We keep a subsample: each customer is kept with a probability that depends on the email and on a best-customer score, high past spending and a recent purchase. Emailed customers are kept when the score is high, the others when it is low. That leaves 32,034 customers. Two thirds are emailed, as in the experiment, but the emailed ones spent 356 dollars last year on average, against 131 for the rest. This is simulated targeting, drawn from the trial: it stands in for last year's campaign. **[click]** Every estimator runs on this targeted campaign. The naive comparison is expected to miss; a valid adjustment should recover about 6.1 points. **[click]** This is the data world: the marketing team chose whom to email. Our question is about a new world: email everyone, or no one.

*If asked:* Strictly, the subsample has a different customer mix, so adjusting recovers the effect among the customers kept. It is close to the experiment's because the email works about equally well across spending and recency; when effects differ between customers, close is all we may expect, not equal. The subsample is built in notebook 06, section 5.

### 75 · Marketing: Identification With and Without Randomization

*≈ 1.0 min spoken, 3 clicks*

Now apply identification to Marketing, with and without randomization. In the experiment, the coin chose who got an email, nothing points into Email, and the minimal adjustment set is empty: adjust for nothing. **[click]** In the targeted campaign, the emailed customers are mostly the best ones. Now past spending and recency point into Email, the red arrows: back doors through both. **[click]** The chart shows what that does. The experiment, in green, says 0.061. The naive comparison on the targeted data, in red, says 0.106: 74 percent too high, because the emailed customers would have visited more anyway. **[click]** pgmpy finds the minimal set, past spending and recency. Adjusting for them with a linear regression gives 0.060 *[point to the bottom row]*: close to the experiment's answer, recovered from targeted data.

*If asked:* The graph on the slide is simplified; notebook 06's full graph adds whether the customer is new, and purchases. The set blocks all 13 back-door paths of the full graph (four in the simplified one), including those through whether the customer is new; in the data the columns are `log_history`, the log of past spending, and `recency`.

*If asked:* In the experiment the empty set is only the minimal one: any set of pre-treatment variables is also valid, and adjusting for them can make the estimate more precise.

### 76 · Hands-On: Identification

*≈ 0.8 min spoken; hands-on about 8 min*

Open notebook 06, inference. You have about 8 minutes. Sections 1 to 4: list the back-door paths and let `Adjustment` find the sets. Section 5: the targeted campaign; compare the naive difference and the adjusted one with the experiment. Stop at the first adjusted estimate, 0.0598, just before "A bad control: the mediator", and keep the notebook running: the next hands-on continues in it. The bad controls, in the rest of section 5 and in section 6, are for home: the mediator visit, and occupation for education. Section 7, when no adjustment set exists, is also for home: it goes beyond today's slides.

*While they work:*

- Section 5: naive 0.106, adjusted for past spending and recency 0.060, experiment 0.061.
- If someone asks how many back-door paths there are: the graph has 13 from email to visit, 9 of them open; adjusting for past spending and recency blocks all of them.

*Debrief (say after):* On the targeted campaign, the naive comparison gave 0.106; adjusting for past spending and recency gave 0.060, against 0.061 from the experiment. The graph told us what to adjust for, and the answer matched the coin. For income, age and sex are valid only if there is no hidden ability, which the graph assumes away.

### 77 · Part 2: Inference

*≈ 0.2 min spoken*

Identification told us whether the data can answer a question, and with which formula. Now we turn that formula into a number.

### 78 · From a Formula to a Number

*≈ 1.2 min spoken, 4 clicks*

This is step 3, estimation. Identification handed us a formula, here the adjustment formula: the probability of y given do of x is the sum over z of the probability of y given x and z, times the probability of z. Every term on the right is an ordinary probability that we can learn from data.

**[click]** The first term *[point to the first blue arrow]* is a prediction problem: the outcome given the treatment and the adjustment set. We can read it off Part 1's fitted model, or fit it with anything from linear regression to gradient boosting.

**[click]** Then we average those predictions over the distribution of z in the population.

**[click]** *[point to the red line under the formula]* The whole formula is only as good as the graph. If the graph misses a hidden common cause, z no longer shuts every back door, and the number is biased.

**[click]** Estimate the formula from data; the number is only as good as the graph. First, the two ways to estimate it.

### 79 · Two Routes From a Model to a Number

*≈ 1.6 min spoken, 2 clicks*

Both routes share identification; after it, there are two routes to a number. Blue marks what each one relies on. On the left, Route 1, Part 1's fitted model. `query` with `do` computes the answer from the fitted tables, and `simulate` with `do` produces what-if data. One fit answers many questions: other treatments, joint interventions, subgroups. The price: almost the whole graph is blue; only the two arrows into education are grey, because do cuts them. The answer relies on the graph and its fitted tables, including how continuous variables were binned. When the model is right, using all of it can make the answer more precise; when it is wrong, every answer inherits the error.

**[click]** On the right, Route 2, an estimator of one effect, from regression to double ML. Only Age and Sex are blue: the estimator needs a valid adjustment set and learns the rest flexibly from the data. One number per fit. For education the two routes land close: 0.048 per level from the fitted network, over all education levels, 0.051 from double ML.

**[click]** The fitted model answers many queries and trusts the whole model; an estimator answers one and trusts less. Both fail if the graph misses a hidden common cause. First, Route 1 in code.

*If asked:* the intervention removes Education's own table, so this do-query does not use it; it uses the tables of Age, Sex, Occupation and Income.

*If asked:* double ML supports valid confidence intervals in theory, but pgmpy's estimator returns only the point estimate.

### 80 · Querying the Fitted Model

*≈ 1.2 min spoken*

We wrap Part 1's fitted census network in `CausalInference` and call `query` with `do`: once for education level 9, a high-school education, and once for level 13, a bachelor's degree. `query` removes the arrows into education and runs exact inference on the fitted tables; for this graph that is the adjustment formula over age and sex. If we set everyone's education to high school, 16% earn over 50,000 dollars; set everyone to a bachelor's degree, and it is 39%.

*[point to the table]* Simulating the same interventions with a million draws, `simulate` with `do` in notebook 05, comes within a thousandth of these exact numbers: the simulated column. Every term came from a fitted table, so this answer trusts all of them.

The same call works for any fitted discrete network. In the notebook, the targeted email campaign gives 0.057 with past spending cut into 8 bins, against the experiment's 0.061. Route 2 is a family of estimators. What do they differ in?

*If asked:* the graph has no arrow between age and sex, so the network weights them as independent. With the records' joint mix of age and sex, the same tables give 0.164 and 0.399.

*If asked:* Part 1's network lacks the arrow from Sex to Education, and notebook 06 refits it with that arrow; adding it changes only education's own table, which this query never uses, so the numbers are the same.

### 81 · Estimators

*≈ 1.6 min spoken, 3 clicks*

All Route 2 estimators take the same adjustment set from identification; they differ only in how they learn from the data. The simplest is regression adjustment, a linear model of the outcome on the treatment and the set: fast and transparent, but it misses nonlinearity. In pgmpy you mark the roles on the graph, and `NaiveAdjustmentRegressor` reads the adjustment set from there, with the usual scikit-learn `fit`.

**[click]** G-computation swaps in a flexible model, such as gradient boosting, and averages its predictions with everyone treated against no one treated; regularization can bias the effect, and one fit can be noisy. Inverse propensity weighting instead models who gets treated given z, and reweights the two groups so they look alike. It needs overlap: in the targeted campaign one un-emailed customer gets a weight of about 190.

**[click]** Double ML predicts the outcome from z and the treatment from z with machine learning, cross-fitted, and then regresses what is left of the outcome on what is left of the treatment. First-order errors in the two models cancel. It still needs a valid z. In pgmpy it is `DoubleMLRegressor`.

**[click]** Same adjustment set, different ways to model the data. How much does the choice matter? We have a dataset where we know the answer.

*If asked:* pgmpy's double ML is the partially linear model: it estimates one slope, a variance-weighted average if the effect varies between people.

*If asked:* with weights that large, the 10,723 un-emailed customers count as about 1,700.

### 82 · Estimates With and Without a Ground Truth

*≈ 1.6 min spoken, 1 click*

On the left, the targeted email campaign, where the experiment gives the answer: the green line at 0.061, with its 95% interval as the green band. *[point to the red dot]* The naive comparison, 0.106, is 74% too high. With the valid adjustment set, past spending and recency, every adjusted estimator moves into the experiment's neighbourhood: regression 0.060, IPW 0.058, double ML 0.060, the fitted network 0.057. Boosting g-computation gives 0.052 on this sample. That is one noisy run: over ten subsamples it averages 0.061, but it varies about twice as much as double ML. Only the naive and adjusted regressions and IPW carry intervals; the others are points, because we have no honest interval for them.

On the right, education and income, adjusted for age and sex: naive 0.056, regression 0.054, double ML 0.051, fitted network 0.048 per level. Notice what is missing on the right: the green line.

**[click]** Without an experiment, estimators agreeing around 0.05 tells us only that they share the same graph, one with no hidden ability. It does not tell us that the graph is right. For the emails, the coin checked the graph; for education, nothing in these data can, which is why our answer says "if no hidden cause". Now run the estimators yourselves.

*If asked:* the fitted network cuts past spending into 8 bins; with 4 to 16 bins it gives 0.051 to 0.057. At 32 bins some spending-and-recency groups have only emailed or only non-emailed customers; pgmpy fills the missing arm with 0.5, which pushes the estimate to 0.059.

*If asked:* the fitted network's 0.048 is its do-curve over all 16 education levels, summarised by one slope weighted by how common each level is (notebook 06, section 11). It uses the 30,718 people with an occupation and age in 4 groups; the other estimators use all 32,561.

*If asked:* the IPW interval is a bootstrap that refits the propensity model each time; pgmpy's double ML returns no interval.

*If asked:* strictly, the adjusted estimates are for the customers kept in the targeted sample, a different mix from the trial's. They match the trial because the email works about equally well across past spending and recency.

### 83 · Hands-On: Estimation

*≈ 0.6 min spoken; hands-on about 8 min*

Back to notebook 06. You have about 8 minutes. If you skipped any cells, run everything above section 8 first; it takes seconds. Sections 8 to 10: the targeted campaign, five estimators against the experiment, then education and income, with no ground truth. Skip section 10's ten-seed check for now. The ten-seed check and section 11's effect at each education level are for home. Every step is worked out: run the cells in order and read the output.

*While they work:*

- Section 8 refits the census network before the slide's query; a `NameError` on `census_net` means that cell was skipped.
- Section 10's ten-seed check refits double ML ten times, about 20 seconds; it is for home.
- Check printed numbers against the slide: experiment 0.0609, naive 0.1059, regression 0.0598.

*Debrief (say after):* With the right adjustment set, every estimator moved from the naive 0.106 to within 0.01 of the experiment's 0.061. For education, 0.054 per level. That completes the three steps. Let's put them together.


## Wrap-up (2:50–3:00)

*Spoken about 8 min.*

### 84 · Workshop Schedule

*≈ 0.2 min spoken*

That was the last hands-on block. In the wrap-up we answer the three questions, collect the tools, and close with the key messages.

### 85 · Answers to the Three Questions

*≈ 1.3 min spoken, 4 clicks*

Back to the three questions from the start of Part 1, now with answers. **[click]** Marketing. Yes: sending either email instead of none raises the visit rate by 6.1 points, from 10.6 to 16.7 percent. We know it from the experiment, and the graph recovered it from targeted data: 0.060. **[click]** Biology. Partly: of the responses the learned graph predicts, 40 percent happen, against a base rate of 26 percent, and plain correlation does better, at 53 percent. The hidden cell cycle misled discovery, and only the knockdowns could tell us. **[click]** Society. With ability in the graph, the census cannot answer the question, so we assumed ability away: its arrows fade. Under that graph, one more education level raises the chance of earning over 50,000 dollars by about 5 points, 0.048 to 0.054 across our estimators. That rests on our graph having no hidden cause such as ability, which these data cannot check. **[click]** Each answer comes with the assumption it rests on: a coin, interventions, or a graph without a hidden cause. How did we get there?

### 86 · The Three Steps in pgmpy

*≈ 0.9 min spoken, 3 clicks*

Each answer came from the same three steps: build the causal model, identify, estimate. Here are the main tools, in that order. Step one, the causal model: `DAG` for a graph drawn by hand; `PC` and `HillClimbSearch` to learn one, with `ExpertInLoop` to bring in what you know; `ImpliedCIs` and `FisherC` to check it; then a `DiscreteBayesianNetwork` with `fit` for the tables and `simulate` with `do` for what-if questions. **[click]** Step two, identification: `Adjustment` finds and checks the valid adjustment sets. **[click]** Step three, estimation: `CausalInference` queries the fitted network, and `NaiveAdjustmentRegressor` and `DoubleMLRegressor` take the adjustment set, scikit-learn style. **[click]** The main classes, in workflow order; notebooks 03 to 06 show each one at work. So, for your own question, where do you start?

*If asked:* knowledge can also go in up front, as an `ExpertKnowledge` object for PC or hill climbing; continuous data use `LinearGaussianBayesianNetwork`, in notebook 05.

### 87 · Choosing an Approach

*≈ 1.1 min spoken, 3 clicks*

Three routes, in order of preference. First: can you run an experiment? Then run it. A coin removes every back door, and the difference in means is the effect, as with the emails. **[click]** If not, and the problem has a few variables with a clear time order, draw the graph from what you know and test the independences it claims, as with income. **[click]** Otherwise, learn the graph, adding every piece of knowledge you have, and check its predictions against whatever intervention data exist, such as a knockdown screen. With the genes, that check is what showed the learned graph failing. **[click]** Either way, the graph then goes through the same steps: identify, then estimate. And if the effect is not identified, no estimator can fix that: get better data, by recording the missing cause or running an experiment. Where do analyses like these go wrong?

### 88 · Common Pitfalls

*≈ 1.7 min spoken, 4 clicks*

Four traps that recur in applied work, each tied to an example from today. First, bad controls: the rule from identification, never adjust for a mediator or a collider. In notebook 06, section 6, which you can run at home, adding occupation, a mediator, cut education's estimated effect by 30%, and controlling for everything by 38%. Restricting to low-weight babies, a collider, made smoking look protective. Draw the graph before you choose covariates.

**[click]** Second, trusting a learned graph blindly. PC and hill climbing both assume faithfulness, no cycles and no hidden causes. On the K562 cells both looked reasonable, yet they missed cyclic ribosomal biology and turned the hidden cell cycle into false arrows: only 40% and 23% of their predicted responses happened.

**[click]** Third, ignoring unmeasured confounding. Getting 0.048 to 0.054 from regression, double ML and a fitted network shows that the estimators agree, not that ability can be left out. Only knowledge or an experiment can settle that.

**[click]** Fourth, taking predictive fit for causal validity. BIC, R squared and AUC measure prediction, rung one, not effects, rung two. Hill climbing beat PC on held-out BIC and lost on the knockdowns, as each model in Section 1 predicted well and advised badly. Never pick a causal model by predictive fit alone.

**[click]** State your assumptions and test what the data can reject.

### 89 · Key Messages

*≈ 1.3 min spoken, 2 clicks*

We opened with what predictive ML does: it learns the probability of Y given X, and it works when the world stays put. Then three decisions. Should we switch patients to puncture? Do the panels discriminate against women? Does smoking harm babies? Each model predicted well and gave bad advice, because it answered what we would see, and the decision was about what happens if we act. *[point to the red "act"]* Prediction says what we will see; a decision needs what happens if we act.

**[click]** Answering that needs assumptions about the causes, and a causal graph writes them down. Data can reject some of them: each missing arrow is a testable independence. But data never prove the graph. The direction of an arrow within an equivalence class, and the absence of a hidden cause, cannot be tested.

**[click]** And the procedure. Part 1 builds the causal model: the graph, by hand or from data and then checked, and then its parameters. Part 2 asks two questions in turn: can the data answer this, and what is the number?

### 90 · Resources & Next Steps

*≈ 1.2 min spoken*

Everything from today is in the workshop repository; the QR code takes you there. The six notebooks are worked end to end. The appendix holds nine more case studies, from Nicolas Cage films and drownings, and the IPL coin toss, to K562 and pneumonia. The requirements file installs pgmpy's development branch, which the notebooks were tested on. For pgmpy itself, see the docs and the GitHub repository; issues and pull requests are welcome. The upcoming release adds the ID algorithm, for graphs with hidden causes, and fixes to generalized adjustment. To read further: Hernán and Robins' What If, free online; and, for the big picture, The Book of Why and Pearl's Causality.

pgmpy is open source and grant-funded. We thank NLnet, through the NGI0 Commons Fund of the European Commission's Next Generation Internet programme; Open Science NL; FLOSS/fund; the Netherlands eScience Center; and Google, through Google Summer of Code. Thank you. Let's open the floor for questions.

*If asked:* FCI, causal discovery that allows hidden causes, is already on the development branch the notebooks install (`pgmpy.causal_discovery.FCI`; notebook 04, section 6, runs it). We did not cover it today; it will be in the next release.
