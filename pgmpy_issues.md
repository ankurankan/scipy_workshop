# pgmpy issues found while building the SciPy India 2026 workshop

Found while writing the workshop notebooks (`notebooks/src/`). Every repro below
was run on 2026-12-06 against:

- **1.1.2**: pgmpy 1.1.2 from PyPI in a clean venv (what participants will install;
  Python 3.14, pandas 3.1, scikit-learn 1.9);
- **dev**: the local checkout `~/work/pgmpy/pgmpy`, branch `dev`
  (`v1.1.2-119-gb0e37495`).

**Re-checked 2026-12-11** against upstream `dev` at `64eec5de` (#3663 *Adjustment set
fixes*, #3774 *Move dagitty and lavaan parser to readwrite*): items 1, 2, 10, 17 and
18 are **fixed**, items 4 and 20 are **mostly fixed** (see each item's status line).
The workshop code was updated to match (no more workarounds for 1 and 2).
Items 35-38 are new, found while writing the appendix notebooks; 35 is a silently
wrong answer. Item 39 collects two small surprises from the notebook consolidation.

**Re-checked again 2026-12-11** against upstream `dev` at `b5a2c5b0` (#3775 *Fixes
`CausalInference.query`, `ExpertInLoop` effect size usage, other smaller fixes*;
#3776 *Few minor fixes*), re-running each repro and every notebook. Items 4, 15, 29,
33 and 35-39 are **fixed**; 11 and 14 are **mostly fixed**; 5 is **documented**; 12
gives a clearer error but behaves the same. 13 and 26 still reproduce. Two new items:
43 (the fix for 38 deleted a parameter, which crashed appendix 04 and 05) and 44 (CI
tests and missing values, which crashed notebook 03 once `adult` had missing values).
The workshop code now runs on `b5a2c5b0`. The workarounds for 33, 35, 36 and 38 were
removed, and the census code handles `adult`'s missing values (29).

**Moved to `dev` (2026-12-18).** `notebooks/requirements.txt` now installs the `dev`
branch instead of the pin `b5a2c5b0`; on 2026-12-18 that was `2d97196e`, which adds
#3777 (front-door validation) and #3786 (FCI, item 19). Every notebook, appendix
notebook and slide snippet was re-run on it: no failures, and the stored outputs are
unchanged apart from the version line. The statuses below still hold.

**Relevance review (2026-12-11).** Every item was checked against the current
material: the deck (`sections/`, and the backup slides now in
`appendix/backup_slides.tex`), the six workshop notebooks and the appendix
notebooks. The repro of every open item was re-run on upstream dev `64eec5de`; all
still reproduce (27 changed in detail, see its entry). Each entry now starts with a
**Relevance** line, summarized in the table's last column:

- **Still relevant** (used or worked around on the slides or in the workshop
  notebooks): 6-9, 11-14, 19, 21, 26-28, 30, 32, 34, 41, 42, 44.
- **Appendix only** (only the appendix notebooks or appendix slides): 20 (PAGs),
  24, 40.
- **Not relevant anymore**: fixed on dev (1-4, 10, 15-18, 29, 33, 35-39);
  documented (5); no longer in the material (22, 23, 31); release only (25, 43).

(Lists updated for `b5a2c5b0`, the second re-check above.)

**Notebook numbers.** On 2026-12-11 the ten workshop notebooks were merged into six,
one per hands-on block. Entries below keep the numbers they were written with; the
old numbers map as 01, 02 -> 01; 03, 04 -> 02; 05, 06 -> 03; 07 -> 04; 08 -> 05;
09, 10 -> 06. The `fit_update` section of old 08 (item 31) was dropped with it.

**Release plan (decided 2026-12-06).**
- A release goes out just before the workshop.
- Until then the focus is complete features and a complete API, not performance.
- The workshop notebooks, the slide code and the pgmpy_notebook tutorial use the
  **dev API** already.
- The maintainer builds the items below one at a time. This file is the backlog,
  and the suggested order is at the end.

| # | Issue | Kind | 1.1.2 | dev | Workshop workaround | Relevant to the workshop? |
|---|---|---|---|---|---|---|
| 1 | `Adjustment.validate` accepts mediators and colliders | bug, wrong result | yes | **fixed** (#3663) | none needed | no: fixed |
| 2 | `TabularCPD.to_dataframe()` fails without parents | bug, crash | yes | **fixed** (#3774) | none needed | no: fixed |
| 3 | `import pgmpy.inference` emits pgmpy's own FutureWarning | bug, noise | yes | fixed | none (harmless) | no: fixed |
| 4 | `Adjustment(variant="all")` is not all sets; ignores extra exposures | inconsistency | yes | **fixed** (#3663, #3776) | none needed | no: fixed |
| 5 | `sachs_mixed` indicator columns are `category` dtype | rough edge | yes | yes, now documented (#3776) | `.astype(int)`, now the documented usage | no: documented |
| 6 | `causalbench_k562` loader not released | release | missing | present | `data/k562_genes.csv` extract (19 genes) | release check only |
| 7 | No sensitivity analysis | missing feature |  |  | by hand: E-values in appendix 02 and 06 | appendix only: the slides and nb 06 §12-13 were removed (2026-12-18) |
| 8 | No interventional causal discovery | missing feature |  |  | JCI via `ExpertKnowledge` tiers (nb 04 §4) | **yes**: `7_causal…`, nb 04 §4 |
| 9 | No Hillstrom dataset | missing dataset |  |  | `data/hillstrom.csv` (licence unconfirmed) | **yes**: licence |
| 10 | `DAG.from_dagitty` mis-parses three-member groups | bug, wrong result | yes | **fixed** (#3774) | not used in the workshop | no: fixed, unused |
| 11 | Discovery `score()` rejects PDAGs, PC's default output | bug, crash | yes | **mostly fixed** (#3776) | `return_type="dag"` (needed for fitting anyway) | **yes** (minor): `8_fitting…`, nb 04 |
| 12 | `score(true_graph=)` requires identical node sets | rough edge | yes | yes; the error names the nodes (#3776) | drop context variables first (now the documented recipe) | **yes**: nb 04 §8 |
| 13 | `metric` is lost in `Pipeline.score` / `GridSearchCV` | sklearn integration | yes | yes | custom scorer callable (nb 04 §9) | **yes**: nb 04 §9 |
| 14 | `CorrelationScore` cannot tell graphs apart | metric design | yes | **mostly fixed** (#3776) | prefer Fisher's C, BIC (nb 04 §7) | **yes**: nb 04 §7, §9 |
| 15 | `sachs_mixed.expert_knowledge` is unusable | dataset bug | yes | **fixed** (#3776) | tiers built by hand (nb 04 §4, kept: the exercise) | no: fixed |
| 16 | `ExpertKnowledge` docstring uses the old API | docs | yes | fixed | none needed | no: fixed |
| 17 | `Adjustment` on ADMGs: crashes (1.1.2), wrong sets (dev) | bug, wrong result | crash | **fixed** (#3663) | DAG with `latents=` (still fine) | no: fixed |
| 18 | `Adjustment` on PDAGs: crashes (1.1.2), wrong sets (dev) | bug, wrong result | crash | **fixed** (#3663) | not used | no: fixed |
| 19 | Latent-variable discovery: FCI and a `PAG` class | new algorithm | missing | **added** (#3786, `2d97196e`, 2026-12-16) | notebook 04 §6 runs FCI (requirements.txt installs `dev`; the import is guarded for releases) | notebook only: the FCI slide was cut |
| 20 | Identification from CPDAGs, MAGs, PAGs (generalized adjustment) | new algorithm | missing | **mostly done** (#3663; PAGs wait on 19) | none needed | appendix slide only (PAGs) |
| 21 | ID algorithm (do-calculus) not released | new algorithm | missing | present | front door only (1.1.2) | **yes**: ID slide, nb 06 §7 |
| 22 | Efficient adjustment set (`variant="minimal_variance"`) | new algorithm | missing | missing | none needed | no: one valid set now |
| 23 | No front-door estimator | new estimator | missing | missing | by hand (if used) | no: never estimated |
| 24 | Instruments are not part of `pgmpy.identification` | API gap | yes | yes | not used | appendix only (06) |
| 25 | Old `PDAG`/`MAG`/`ADMG` constructors removed without a shim | API, breaking change |  | yes | notebooks use the dev API | no: release only |
| 26 | `Pearsonr(data=)` fails if any column is non-numeric | bug, crash (regression) | no | yes | numeric frames only (nb 02 §9) | **yes**: release blocker; nb 02 §9 |
| 27 | PC resolves conflicting v-structures silently | new feature | yes | yes | shown on the slides as a hidden-cause example | **yes**: TPX2/NUF2 slide |
| 28 | Discovery results and BIC values changed between 1.1.2 and dev | behaviour change, to confirm |  | yes | numbers updated to dev | **yes**: numbers in `7_causal…` |
| 29 | `adult`: unknown values kept as `*`; `educ` order differs from `educ-num` | dataset bug | yes | **fixed** (#3776) | `educ-num`; unknown occupation labelled `unknown` (nb 03, 06) or dropped (nb 05, 06) | no: fixed (census code updated) |
| 30 | `DiscreteEM` drops rows with partly missing values | missing feature | yes | yes | complete cases; the note says so | **yes**: `8_fitting…`, nb 05 §4 |
| 31 | `fit_update` over-weights the old table for nodes with parents | bug, wrong result | | yes | none (section dropped) | no: section dropped |
| 32 | PC's edge order changes with Python's hash seed | reproducibility | | yes | `sorted(dag.edges())` | **yes**: `8_fitting…` slide |
| 33 | `ExpertInLoop` ignores negative associations with signed tests | bug, wrong result | yes | **fixed** (#3775) | none (`AbsPearsonr` removed from nb 04 §5) | no: fixed |
| 34 | `LLMPairwise` cannot answer "no direction" | missing feature | | yes | time-order expert says "don't know" | **yes**: `7_causal…`, nb 04 §5 |
| 35 | A joint `do` on a variable and its parent ignores the parent's value | bug, wrong result | yes | **fixed** (#3775) | none (removed from appendix 04) | no: fixed |
| 36 | `DAG`/`ADMG` constructors cannot give roles to nodes without edges | rough edge | yes | **fixed** (#3775) | none (appendix 01 sets the roles in the constructor) | no: fixed |
| 37 | `Pearsonr.dof_` keeps a stale value after a conditional test | bug, stale value | | **fixed** (#3775) | none needed | no: fixed |
| 38 | `is_dconnected` to a latent node is always False by default | rough edge | yes | **fixed** (#3775), see 43 | none (`include_latents=True` removed from appendix 04, 05) | no: fixed; see 43 |
| 39 | `with_role` adds instead of replacing; empty `Independencies` prints blank | API surprises | | **fixed** (#3776: docstring; prints `Independencies()`) | `without_role` (the documented way); `get_assertions()` (kept, one line) | no: fixed |
| 40 | No IDA (possible effects from a CPDAG) | new algorithm | missing | missing | local IDA by hand (appendix 08) | appendix only (08) |
| 41 | No inverse propensity weighting estimator | missing feature | missing | missing | logistic regression and weights by hand (nb 06 §9) | **yes**: nb 06 §9, "Estimators", "Estimates With and Without a Ground Truth" |
| 42 | GES, `ExhaustiveSearch` and `SP` take no expert knowledge | missing feature | n/a | missing | the material uses PC, hill climbing and `ExpertInLoop` | **yes**: nb 04 §3 (the slide "Expert Knowledge Narrows the Search" was cut 2026-12-17) |
| 43 | `is_dconnected(include_latents=)` removed without a deprecation | API, breaking change | no | yes (#3775) | argument dropped (appendix 04, 05) | no: material updated; matters for the release |
| 44 | CI tests ignore missing values: `PillaiTrace` crashes, `Pearsonr` says "dependent" | bug, crash / wrong result | | yes | unknown occupations labelled `unknown` (nb 03, 06) | **yes**: census code, nb 03 §5 |
| 45 | `PDAG.edges()` loses direction: `C -> A` listed as `('A', 'C')` | bug, wrong result |  | yes (`a00c37ed`) | read `directed_edges` / `undirected_edges` | no: the material reads `directed_edges` or uses `return_type="dag"` |

Notebook (nb) numbers in the last two columns are the current ones (six notebooks);
§ is a notebook section. Backticked file names are deck files in `sections/`.

Items 1-9 were found while writing notebooks 01-04; items 10-16 while writing
05-09 (discovery, metrics, sklearn pipelines) and the Identification slides;
items 17-24 while planning identification with hidden variables; items 26-28
while moving the notebooks to the dev API. These are the old ten-notebook
numbers: 06 building and checking graphs, 07 causal discovery, 08 identification,
09 estimation and sensitivity (renumbered 09 and 10 in 2026-12, when
notebook 08 became fitting and simulating).

**Rough priority.**
- Regressions and breaking changes on dev that would ship in the release: 26, 43
  (and the shims of 25).
- Silently wrong answers: 44 (`Pearsonr` on missing values), 13, and the open part
  of 14; confirm 28. (1, 10, 17, 18, 33 and 35 fixed on 2026-12-11.)
- Break the obvious first attempt: 44 (`adult` now has missing values) and the open
  part of 11 (11's default metric and 15 fixed on dev).
- Feature work the workshop needs: 21. (19, latent discovery, was added on dev
  on 2026-12-16; its slide had already been cut.) 20's PAG part matters only for an appendix slide. Items 7
  and 8 are also feature work.
- Not needed by the workshop (2026-12-11 review): 22, 23, 25 and 43 (release only),
  31.

---

## Bugs

### 1. `Adjustment.validate` accepts sets that contain descendants of the exposure

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3663). Notebook 06
(§5) and appendix 03 and 05 call `validate` and rely on the fix, which ships with
the release.

Silently returns a wrong answer. This is the most important issue: it gets the
"bad controls" lesson wrong.

```python
from pgmpy.base import DAG
from pgmpy.identification import Adjustment

# adjusting for a mediator
m = DAG([("X", "M"), ("M", "Y")],
        roles={"exposures": "X", "outcomes": "Y", "adjustment": ["M"]})
Adjustment().validate(m)          # True, expected False

# adjusting for a collider of exposure and outcome
c = DAG([("X", "Y"), ("X", "C"), ("Y", "C")],
        roles={"exposures": "X", "outcomes": "Y", "adjustment": ["C"]})
Adjustment().validate(c)          # True, expected False

# the workshop's income graph: Occupation is a mediator of Education -> Income
edges = [("Age", "Education"), ("Age", "Income"), ("Education", "Occupation"),
         ("Education", "Income"), ("Sex", "Occupation"), ("Sex", "Income"),
         ("Occupation", "Income")]
g = DAG(edges, roles={"exposures": "Education", "outcomes": "Income",
                      "adjustment": ["Age", "Occupation"]})
Adjustment().validate(g)          # True, expected False
```

**Expected.** Under both the back-door criterion (Pearl 2009, Def. 3.3.1) and
the generalized adjustment criterion (Perković et al., JMLR 2018), a set that
contains a descendant of the exposure on a proper causal path (the *forbidden*
set) is invalid. Here that covers mediators and anything downstream of the
outcome.

**Cause.** `_validate` checks only one thing: that every parent of the exposure
is d-separated from the outcome given exposure ∪ adjustment set. It never checks
the forbidden set:

- 1.1.2: `pgmpy/identification/adjustment.py:183-218`;
- dev: `:178-218`, rewritten, same logic.

When the exposure has no parents, the check is `all([])`, which is True for
*any* adjustment set. Randomized treatments are exactly this case.

`identify(variant="all")` returns the correct sets ({Age} and {Age, Sex} for the
income graph). It does so only because it never offers `validate` a descendant
of the exposure: its candidates are ancestors of the exposure and outcome, minus
the nodes on causal paths (1.1.2 lines 169-173). That masks the bug.

**Suggested fix.**
1. Compute `forb(X, Y)`: the descendants of every node on a proper causal path,
   excluding X itself (Perković et al. 2018).
2. Return False if the adjustment set meets `forb`.
3. Otherwise, test whether X and Y are d-separated given the set in the proper
   back-door graph. `_get_proper_backdoor_graph` already exists.

Add tests for the three cases above (mediator, collider, root exposure).

**Status (2026-12-11).** **Fixed** on dev by #3663. `validate` now rejects all three
cases above (False, False, False) and still accepts {Age} for the income graph.
`_validate` checks amenability, the forbidden set (`_get_forbidden_nodes`) and
d-separation in the proper back-door graph, as suggested. The deck's caveat on the
income adjustment slide was removed.

### 2. `TabularCPD.to_dataframe()` fails for a CPD without parents

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3774). Notebook 02
§2 prints every table, root nodes included, with `to_dataframe()`.

```python
from pgmpy.factors.discrete import TabularCPD

cpd = TabularCPD("size", 2, [[0.49], [0.51]], state_names={"size": ["large", "small"]})
cpd.to_dataframe()
# 1.1.2: IndexError: list index out of range        (inside pandas unstack)
# dev:   ValueError: max() iterable argument is empty
```

**Expected.** A one-row DataFrame of state probabilities. Every fitted network
has root nodes, so the natural `for node in model.nodes(): print(cpd.to_dataframe())`
loop crashes on the first root.

**Cause.** The CPD is unstacked over its evidence levels, and there are none:

- 1.1.2: `pgmpy/factors/discrete/CPD.py:376` (in `to_dataframe`, which starts at `:305`);
- dev: `:390` (method starts at `:319`).

**Suggested fix.** When `self.get_evidence()` is empty, return
`pd.DataFrame([self.values], columns=self.state_names[self.variable])`.

**Status (2026-12-11).** **Fixed** on dev (in #3774, which touched `CPD.py`): the
repro returns a one-row DataFrame (`large 0.49, small 0.51`). Notebook 03 now prints
every table with `to_dataframe()`, root nodes included.

### 3. Importing `pgmpy.inference` emits pgmpy's own deprecation warning (1.1.2)

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev; participants install
the release, which is cut from dev.

```bash
python -W default -c "from pgmpy.inference import VariableElimination"
# FutureWarning: `pgmpy.estimators.StructureScore` is deprecated and will be removed
# in v1.3.0. Use `pgmpy.structure_score` instead.
```

**Import chain in 1.1.2:**
1. `inference/__init__.py:2`
2. `inference/CausalInference.py:12` (`from pgmpy.estimators.LinearModel import LinearEstimator`)
3. `estimators/__init__.py:4`
4. `estimators/StructureScore.py:15`

Users who never touch structure scores see the warning anyway.

**Status.** No warning on dev. Make sure the fix is in the next release.
Participants on 1.1.2 will see it in notebooks 03 and 04.

---

## Inconsistencies and rough edges

### 4. `Adjustment(variant="all")` does not return all adjustment sets

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3663, #3776). The
material uses `variant="all"` (`9_identification.tex`, notebooks 04 and 06); the
last open part, `variant="minimal"` with several exposures, was never used.

```python
g = DAG([("Z", "X"), ("Z", "Y"), ("X", "Y"), ("Z", "W")],
        roles={"exposures": "X", "outcomes": "Y"})
sets, ok = Adjustment(variant="all").identify(g)
[d.get_role_dict()["adjustment"] for d in sets]    # [['Z']]
# but {Z, W} is valid, and validate() agrees
```

- **Only ancestors are searched.** Candidates come from the ancestors of the
  exposure and outcome, so valid sets that include other covariates are missing.
  The docstring says "Returns all adjustment sets that satisfy the backdoor
  criterion". Either document the restriction or search all non-forbidden nodes.
- **Extra exposures are silently ignored.** With several exposures or outcomes,
  `variant="all"` uses only the first (`get_role(...)[0]`), while
  `variant="minimal"` raises `NotImplementedError`. They should behave the same.
- **The search is exponential.** It tries the whole power set of candidates,
  which is worth a note in the docstring.

**Status (2026-12-11).** **Mostly fixed** on dev by #3663. `variant="all"` now
searches every observed node that is neither forbidden nor an outcome: the repro
returns `[['W', 'Z'], ['Z']]`. With two exposures (`Z -> X1 -> Y`, `W -> X2 -> Y`,
`Z -> Y`, `W -> Y`) it returns `[['W', 'Z']]`, so extra exposures are no longer
ignored, and the docstring now notes the exponential run time. **Still open:**
`variant="minimal"` raises `NotImplementedError` for more than one exposure, so the
two variants still differ.

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3776: `minimal_dseparator` takes
sets of start and end nodes, and `variant="minimal"` handles several exposures and
outcomes. On the two-exposure graph above it returns {W, Z}, as `"all"` does.

### 5. Intervention indicators in `load_dataset("sachs_mixed")` are categorical

**Relevance (2026-12-11): not relevant anymore.** Documented rather than changed
(#3776): the datasets guide now joins the indicators with
`dataset.interventions.astype(int)`, exactly what notebook 04 §4 does. Re-checked on
`b5a2c5b0`: still `category`, and `.sum()` still raises.

The 9 indicator columns (`cd3_cd28`, `u0126`, ...) are `category` dtype with
categories `[0, 1]`. Counting the cells per condition fails:

```python
d = load_dataset("sachs_mixed").data
d["u0126"].sum()   # TypeError: 'Categorical' with dtype category does not support operation 'sum'
```

**Dev.** The indicators moved out of `.data` (now the 11 proteins only) into a
separate `.interventions` frame, still `category`:
`load_dataset("sachs_mixed").interventions["u0126"].sum()` raises the same
`TypeError`.

**Suggested fix.** Defensible for a mixed dataset, but surprising for binary
indicators. Either document it in the dataset docstring or load the indicators
as `int`/`bool`. Workshop workaround: `.interventions.astype(int)`.

**Status (2026-12-11, `b5a2c5b0`).** **Documented** by #3776: `docs/guides/datasets.md`
describes `interventions` and shows `.astype(int)` in its Sachs example. The dtype is
unchanged; loading the indicators as integers would still save the step.

---

## Gaps the workshop works around

### 6. `causalbench_k562` is not in a release

**Relevance (2026-12-11): still relevant.** As a release check only. A speaker note
in `2_unknown_graphs.tex` and appendix 07 name `load_dataset("causalbench_k562")`;
the slides and notebooks read the extract `data/k562_genes.csv` either way.

The loader exists on dev (`pgmpy/datasets/causalbench_k562.py`) but not in
1.1.2. The workshop ships `data/k562_genes.csv` (19 genes, 15,204 cells, written
by `data/k562_extract.py`). If a release happens before the workshop, the
notebooks can use `load_dataset("causalbench_k562")` instead.

### 7. No sensitivity analysis for unobserved confounding

**Relevance (2026-12-18): appendix only.** The two sensitivity slides
(`10_estimation_sensitivity.tex`, now in `cut_for_length.tex`) and notebook 06 §12
(E-value) and §13 (robustness value, benchmarks) were removed at the user's request.
Appendix 02 and 06 still compute E-values by hand. (2026-12-11: still relevant; the
deck and notebook 06 computed it by hand.)

Nothing in pgmpy answers "how strong would a hidden confounder have to be?" The
workshop implements it by hand:

- E-values (VanderWeele and Ding 2017) in notebook 04;
- partial-R² sensitivity analysis (Cinelli and Hazlett, JRSS-B 2020) in
  notebook 09 (now 10): robustness value, benchmarks against observed covariates and a
  contour plot, written with statsmodels (about 40 lines).

**Candidates:** a robustness value with benchmarking against observed
covariates, for `NaiveAdjustmentRegressor` and `DoubleMLRegressor` estimates.

### 8. No causal discovery from interventional data

**Relevance (2026-12-11): still relevant.** Notebook 04 §4 uses the JCI construction by hand (the slide "Expert Knowledge
Narrows the Search", which showed it, was cut 2026-12-17).

Interventional datasets can be loaded (`sachs_mixed`, `causalbench_*`, and the
`is_interventional` tag), but no discovery algorithm takes intervention
targets. Notebook 07 uses the Joint Causal Inference construction (Mooij,
Magliacane and Claassen, JMLR 2020):

1. pool observational and interventional samples (all 7,466 Sachs cells);
2. add the intervention indicators as context variables with no parents,
   enforced with `ExpertKnowledge(temporal_order=[drugs, proteins])`;
3. drop indicators that are deterministic functions of the others
   (`cd3_cd28 = 1 - pma - b2camp`), or the CI tests degenerate;
4. run PC (about 17 s on Sachs; 186 s on the K562 extract).

**Candidates:** an `interventions=` / `context_variables=` argument for the
discovery estimators, or a wrapper that applies the JCI constraints.

**Status (2026-12-11, `b5a2c5b0`).** Still no API, but the construction is now
documented: `docs/guides/datasets.md` (#3776) joins `sachs_mixed.interventions` to
the data and runs PC with the dataset's tiers (item 15). Step 3 above (dropping
`cd3_cd28`) is not in the guide's example.

### 9. No Hillstrom (MineThatData) e-mail dataset

**Relevance (2026-12-11): still relevant.** A licence question, not code. Hillstrom
is the marketing example in `5_three_questions.tex`, `9_identification.tex`,
notebook 03 §1 and notebook 06 §5; check the licence before the workshop repository
is published.

The workshop's randomized marketing benchmark is downloaded from
minethatdata.com and shipped as `data/hillstrom.csv` (written by
`data/hillstrom.py`; used in notebooks 05, 06, 08 and 09; now 09 and 10). Its redistribution terms
are unclear, so check the licence before adding it to `pgmpy/datasets` or
publishing the workshop repository. With its randomized treatment, it would be
a natural pgmpy dataset for testing estimators against an RCT benchmark.

---

## Found while writing notebooks 05-09 and the Identification slides

All repros below: `scratchpad/probe_cpd/fork_issues.py`, `dagitty_repro.py`,
`corr_score.py`, run on 1.1.2 and dev on 2026-12-06.

### 10. `DAG.from_dagitty` mis-parses a group of exactly three nodes

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3774), and the
material never parses dagitty.

Silently returns a wrong graph. Groups of two or four and more are fine.

```python
from pgmpy.base import DAG
DAG.from_dagitty("dag { a -> {b c d} }").edges()     # [('a','b'), ('a','d'), ('b','d')]
DAG.from_dagitty("dag { a -> {b c} }").edges()       # [('a','b'), ('a','c')]      correct
DAG.from_dagitty("dag { a -> {b c d e} }").edges()   # a -> b, c, d, e             correct
DAG.from_dagitty("dag { {b c d} -> a }").edges()     # [('b','a'), ('b','d'), ('d','a')]
```

Node `c` disappears and an edge `b -> d` appears. The workshop's income graph
written as `Age -> {Education Occupation Income}` loses `Age -> Occupation`, so
it would also change the adjustment sets.

**Cause.** `parse_dagitty.handle_edge_stat` (`pgmpy/utils/parser.py`, same lines
in 1.1.2 and dev). Groups longer than 3 are split at `:71`; a group of 3 falls
through to the edge path at `:107`, which reads it as `left token right` with
`c` as the arrow. The unknown token then hits the "graceful fallback" at `:172`
and adds `(b, d)`.

**Suggested fix.** Take the edge path only when `edge_stat[1]` is an edge
token; otherwise treat the group as a node list. Replace the fallback at `:172`
with a `ValueError` naming the token. Add tests for groups of 1-4 on either
side of an arrow.

**Status (2026-12-11).** **Fixed** on dev by #3774. The dagitty parser moved to
`pgmpy.readwrite.DagittyReader` (`DagittyReader(string=...).read()`, or
`DAG.load(io.StringIO(...))`); groups of three now parse correctly on both sides of
an arrow (`a -> {b c d}` gives `a -> b, c, d`). `DAG.from_dagitty` still works but
emits a `FutureWarning` (deprecated since v1.2.0, removed in v2.0). The workshop
does not use it.

### 11. Discovery estimators cannot score their own default output

**Relevance (2026-12-11): still relevant (minor).** Every PC call in notebook 04 and in
notebook 05 §3 (the slide "Continuous Variables: One Regression per Node" was cut
2026-12-17) passes `return_type="dag"`; fitting a network needs a DAG anyway. Mostly fixed on `b5a2c5b0` (see the status line).

```python
from pgmpy.causal_discovery import PC
est = PC(ci_test="pearsonr").fit(X)        # default return_type="pdag"
est.score(X)                  # ValueError: The causal_graph must be one of the following
                              # types: (<class 'pgmpy.base.DAG.DAG'>,), but got ... PDAG
est.score(true_graph=truth)   # 1.1.2: same ValueError (est_causal_graph); dev: works (SHD)
```

So `GridSearchCV(PC())` fails with default settings. Only
`AdjacencyConfusionMatrix` accepts a PDAG in 1.1.2.

**Suggested fix.** Data metrics that need a DAG could score a consistent
extension of the PDAG (`PDAG.to_dag()`), or the error could say "use
`return_type='dag'`". Either way the default estimator should score.

**Status (2026-12-11, `b5a2c5b0`).** **Mostly fixed** by #3776. `PDAG.is_dconnected`
(read along definite-status paths, Perković et al. 2017) lets the default metric,
`CorrelationScore`, score a CPDAG, so `PC().fit(X).score(X)` and `GridSearchCV(PC())`
work with default settings (1.0 on the chain repro). **Still open:** `FisherC`,
`ImpliedCIs`, `StructureScore` and `OrientationConfusionMatrix` accept only DAGs; their
error now ends "Fit the estimator with `return_type="dag"` to get a DAG."

### 12. `score(true_graph=...)` requires exactly the same nodes

**Relevance (2026-12-11): still relevant.** Notebook 04 §8 (take-home) keeps only
the protein part of each JCI graph before comparing it with the consensus graph.
Re-checked on `b5a2c5b0`: still raises, now naming the differing nodes.

```python
est = PC(ci_test="pearsonr", return_type="dag").fit(X)    # nodes a, b, c
est.score(true_graph=DAG([("a", "b"), ("b", "c"), ("d", "c")]))
# ValueError: The `true_causal_graph` and `est_causal_graph` must be on the same nodes.
```

With JCI the learned graph contains the intervention indicators and the
reference graph does not, so users must strip them by hand
(`metrics/_base.py:38` in 1.1.2, `:52` on dev).

**Suggested fix.** An option to compare on the intersection (or on the true
graph's nodes), with a warning listing the nodes dropped.

**Status (2026-12-11, `b5a2c5b0`).** **Clearer, still open.** #3776 adds the
differing nodes to the error (`Differing nodes: ['d'].`), and the datasets guide's
Sachs example shows the workaround: `est.causal_graph_.subgraph(dataset.data.columns)`
before `SHD`. Comparing on the intersection is still left to the user.

### 13. The scoring metric is lost in sklearn pipelines and grid search

**Relevance (2026-12-11): still relevant.** Notebook 04 §9 (take-home) tunes PC with
`GridSearchCV` and needs a custom scorer; the slide "Discovery Inside a scikit-learn
Pipeline" is now in `appendix/backup_slides.tex`. Re-checked on `b5a2c5b0`: `Pipeline.score` still
ignores `metric` and returns the default correlation score (now 1.0 instead of 0.0,
after item 14's fix), against −8515.4 from the last step.

`metric` is an argument of `score()`, not of the estimator. sklearn does not
forward extra `score()` arguments without metadata routing, so it drops it
silently:

```python
pipe = Pipeline([("pc", PC(ci_test="pearsonr", return_type="dag"))]).fit(X)
pipe[-1].score(X, metric="structure_score")   # -8515.4  (same fitted PC)
pipe.score(X, metric="structure_score")       # 0.0    (the default CorrelationScore)
```

`GridSearchCV` likewise always uses the default metric. String metrics are
built with default settings (including progress bars), so even a direct call
cannot pass, e.g., `ci_test="pearsonr"`.

**Suggested fix.** Follow the sklearn convention: a `scoring` parameter on the
estimator (`PC(..., scoring=FisherC(ci_test="pearsonr"))`), used by `score()`
when no metric is passed. Also export ready-made scorers for `GridSearchCV`.
Notebook 07 works around it with a custom scorer.

### 14. `CorrelationScore` (the default data metric) cannot tell graphs apart

**Relevance (2026-12-11): still relevant.** The take-home exercise in notebook 04 §7
compares this score with BIC, and §9 tunes PC with it (the default `GridSearchCV`
score). Mostly fixed on `b5a2c5b0`: the empty graph no longer wins, and the §7
solution text was rewritten for the new numbers (status line below).

```python
# a -> b -> c, 2000 samples: every pair is marginally correlated
CorrelationScore(ci_test="pearsonr").evaluate(X, chain)      # 0.000
CorrelationScore(ci_test="pearsonr").evaluate(X, complete)   # 0.000
CorrelationScore(ci_test="pearsonr").evaluate(X, empty)      # 0.000
```

**Cause** (`metrics/correlation_score.py`):
- **Marginal tests only.** Every pair is tested with `Z=[]` (`:121` in 1.1.2,
  `:123` on dev), so conditional independencies, which are what distinguishes a
  chain from a complete graph, are never checked.
- **F1 on the wrong class.** It computes F1 with "independent" as the positive
  class (`:141`/`:143`). When the data show no marginal independence, there are
  no positives, and every graph scores 0.
- **Misleading name.** The column `d_connected` holds `not is_dconnected(...)`,
  i.e. d-*separation* (`:124`/`:126`).

On the K562 held-out cells this makes the empty graph (0.38) beat hill
climbing (0.05 in 1.1.2, 0.00 on dev). It is the default for `score(X)`, so it is the number most
users will see.

**Suggested fix.** Test the graph's implied conditional independencies (as
`ImpliedCIs`/`FisherC` do), report a measure that is defined when either
class is empty, and reconsider it as the default.

**Status (2026-12-11, `b5a2c5b0`).** **Mostly fixed** by #3776. F1 now takes
"correlated" as the positive class (correlated pairs should be d-connected), the
summary column is `d_separated`, the docstring says what is compared, and CPDAGs are
accepted (item 11). The repro gives chain 1.000, complete 1.000, empty 0.000; on
collider data (`a -> b <- c`) the true graph scores 1.000 and the chain 0.800. On
the K562 held-out cells (notebook 04 §7): hill climbing 0.868, PC 0.752, empty
0.000, where it was 0.000, 0.606 and 0.379. **Still open:** every pair is still
tested marginally, so a chain and the complete graph tie, and denser graphs are
favoured; the cross-validated scores in notebook 04 §9 fell from 0.86-0.97 to
0.58-0.86 with the same selected level. Testing the implied conditional
independencies, as `ImpliedCIs` does, is the remaining step.

### 15. `load_dataset("sachs_mixed").expert_knowledge` is unusable

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3776). Notebook 04
§4 keeps its hand-built drug-first tiers: it drops the redundant `cd3_cd28`, which
the dataset's tiers include, and building the tiers is the exercise.

- `required_edges` is exactly the ground-truth graph, so using it reproduces
  the answer.
- `temporal_order` is `[[], [], []]`. Passing the object to PC raises
  `ValueError: Missing nodes in temporal order - {...}`.

**Suggested fix.** Encode what is actually known: the intervention indicators
in the first tier, proteins in the second (the JCI construction of item 8).
Keep the consensus graph only as `ground_truth`.

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3776, as suggested: the
interventional Sachs datasets (`sachs_mixed`, `sachs_continuous_jittered`,
`sachs_continuous_jittered_logscale`) load `tiers.knowledge.txt`, with the 9
indicators in the first tier and the 11 proteins in the second, and no required
edges. The observational ones (`sachs_continuous`, `sachs_discrete`,
`sachs_continuous_logscale`) no longer claim expert knowledge (`None`). The datasets
guide shows the JCI recipe with PC. This also covers the documentation half of item 8.

### 16. `ExpertKnowledge` docstring uses the old API (1.1.2)

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev.

The 1.1.2 example imports from `pgmpy.estimators` and calls
`PC(data).estimate(...)`. Fixed on dev; make sure it is in the next release.

---

## Identification with hidden variables

Repros: `scratchpad/probe_cpd/latent_ident.py`, `latent112.py`, `admg112b.py`
(1.1.2) and `latentdev.py` (dev, new graph API), run on 2026-12-06. What works
in both versions: a `DAG` with `latents=` gives correct answers from
`Adjustment` (`variant="all"` and `"minimal"`) and `Frontdoor` on all cases
tried (latent confounder: no set; latent confounder with an observed proxy:
`[['Z']]`; smoking-tar-cancer: front door `['M']`, no adjustment set). The
workshop therefore writes hidden variables as latent DAG nodes.

### 17. `Adjustment` on ADMGs crashes (1.1.2) or returns wrong sets (dev)

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3663). The material
writes hidden causes as latent `DAG` nodes; the ID slide uses an `ADMG` only for
`ID`.

**1.1.2: crashes on every ADMG with roles.**

```python
from pgmpy.base import ADMG
from pgmpy.identification import Adjustment
g = ADMG(directed_ebunch=[("Z", "X"), ("X", "Y")], bidirected_ebunch=[("Z", "Y")],
         roles={"exposures": "X", "outcomes": "Y"})
Adjustment().identify(g)                 # TypeError: ADMG.add_edge() takes 3 positional
Adjustment(variant="all").identify(g)    # arguments but 4 were given
```

Cause: `ADMG` subclasses `networkx.MultiDiGraph` but overrides
`add_edge(self, u, v, **kwargs)` (`base/ADMG.py:131`). `MultiDiGraph.copy()`
calls `add_edge(u, v, key, data)`, so every copy fails: `with_role`
(`base/_mixin_roles.py:89`) and `_get_proper_backdoor_graph`
(`identification/adjustment.py:110`). `Adjustment` lists `ADMG` as supported,
but it never works.

**dev: silently wrong sets** (new constructor
`ADMG(edge_list=[(u, v, "->"), (u, v, "<>")], exposures=..., outcomes=...)`):

| Graph | `Adjustment(variant="all")` | Correct | dev `ID()` |
|---|---|---|---|
| `X -> Y`, `X <-> Y` | `(True, [[]])` | not identifiable | `False` (correct) |
| `X -> M -> Y`, `X <-> Y` (front door) | `(True, [[]])` | no adjustment set | front-door formula (correct) |
| `Z -> X -> Y`, `Z <-> Y` | `(False, [])` | `[['Z']]` | `sum_Z P(Z) P(Y given X, Z)` (correct) |

The first two answer "adjust for nothing" when the effect is confounded, the
worst possible error. The back-door check apparently ignores bidirected edges
into the exposure.

**Also.** The constructor change (`directed_ebunch`/`bidirected_ebunch` →
`edge_list` with edge types) breaks 1.1.2 code without a deprecation path. The
same applies to `PDAG`.

**Suggested fix.** Validate with the generalized adjustment criterion (item
20), which handles bidirected edges. Use `ID()` as a test oracle: on random
ADMGs, `Adjustment` may say "no set" only when it is right, and every set it
returns must give the same formula as ID. Add the three cases above as tests.

**Status (2026-12-11).** **Fixed** on dev by #3663. With the dev constructor, the
three cases give: `X -> Y, X <-> Y`: not identifiable (`found = False`);
front door `X -> M -> Y, X <-> Y`: no adjustment set (`found = False`);
`Z -> X -> Y, Z <-> Y`: `[['Z']]` (both `"all"` and `"minimal"`). This matches
`ID()`. The constructor change itself is item 25, still open. The workshop keeps
writing hidden causes as latent `DAG` nodes, which is clearer on slides.

### 18. `Adjustment` on PDAGs crashes (1.1.2) or returns wrong sets (dev)

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3663); the appendix
slide "Identification From a Learned Graph" shows the fixed answers.

- **1.1.2:** `variant="all"` raises `AttributeError: 'PDAG' object has no
  attribute 'get_ancestors'`; `"minimal"` raises `... no attribute
  'minimal_dseparator'`, even for a fully directed PDAG.
- **dev:**
  - fully directed `A -> X <- B`, `X -> Y`, `A -> Y` gives `(False, [])`;
    correct is `[['A'], ['A', 'B']]`;
  - the complete undirected triangle `X -- Z -- Y -- X` gives `(True, [[]])`;
    correct is not identifiable (not *amenable*: an undirected edge at `X`
    could point either way);
  - `variant="minimal"` on it raises `ValueError: edge_type must be one of
    frozenset({'--', '<-', '->'}). Got ('X', 'Z', 0)`.

PC returns a PDAG by default, so this is the first thing a user tries after
discovery.

**Suggested fix.** Check amenability first (Perković et al. 2017, UAI; 2018
JMLR), then apply the generalized adjustment criterion. Item 20 covers both.

**Status (2026-12-11).** **Fixed** on dev by #3663, as suggested: graphs have an
`is_amenable(exposures=, outcomes=)` method and `Adjustment` checks it first.
Fully directed `A -> X <- B, X -> Y, A -> Y` gives `[['A'], ['A', 'B']]`; the
undirected triangle gives `found = False` for `"all"` and for `"minimal"` (no
crash). The appendix slide "Identification From a Learned Graph" (`appendix/backup_slides.tex`) now states pgmpy's
answer for both of its panels (`[['Age']]`; not amenable, `found = False`).

---

## Features to develop

### 19. Latent-variable causal discovery: FCI and a `PAG` class

**Status (2026-12-18): added on dev.** Upstream `dev` gained
`pgmpy.causal_discovery.FCI` and `pgmpy.base.PAG` in #3786 (*Adds the FCI
algorithm*, `2d97196e`, 2026-12-16; the local branch `feature/fci` at `a00c37ed`
carries the same files). Re-checked on the local branch: on the TPX2/NUF2 knockdown
data of item 27 (`kd_pair` in notebook 04 §6), `FCI(ci_test="pearsonr",
significance_level=0.01).fit(kd_pair).causal_graph_` is a `PAG` with
`TPX2 <-> NUF2`, `silence_TPX2 o-> TPX2` and `silence_NUF2 o-> NUF2` (with or
without the knockdowns in a first tier), the answer notebook 04 used to describe
as "what FCI would return". Edge marks come from `pag.edges(data=True)`, one mark
per end node. Since 2026-12-18 `notebooks/requirements.txt` installs pgmpy from the
`dev` branch (then at `2d97196e`) instead of the pin `b5a2c5b0`, and every notebook
was re-run on it. Notebook 04 §6 still imports FCI inside `try`/`except ImportError`
and prints a note otherwise, for a released pgmpy.

**Relevance (2026-12-18): notebook only.** The slide "FCI: Discovery That Allows
Hidden Causes" was cut with the other latent-variable slides (2026-12-17); the deck
shows no FCI or PAG. Notebook 04 §6 runs FCI when it is installed. The open part is
PAG identification (item 20).

**Relevance (2026-12-11, before #3786): still relevant.** The slide "FCI: Discovery
That Allows Hidden Causes" (`7_causal_discovery.tex`) had a placeholder for pgmpy's
FCI code and output, and notebook 04 §6 described what FCI would return.
Re-checked then: no FCI, no `PAG`.

**Need.** PC and GES assume every common cause is measured. Without latent
discovery, identification looks trivial: in a fully observed DAG the parents of
the exposure are always a valid adjustment set (Pearl 2009, Theorem 3.2.2). The
workshop wants to show discovery when common causes may be missing, and then
identification from its output.

**Status (2026-12-11, superseded above).** Neither 1.1.2 nor dev had FCI or a PAG class. Groundwork existed:
`MAG` and `AncestralBase` in `pgmpy.base`; the dagitty parser maps circle marks
for PAGs (`utils/parser.py`); dev's edge-typed graph API could carry `o` marks.

**Proposal.**
- `pgmpy.base.PAG`: edge marks `-`, `>`, `o`; `is_dconnected` (m-separation) for
  its MAGs; `to_mag()` (one member of the class); plotting with circle marks.
- `pgmpy.causal_discovery.FCI`: sklearn-style like `PC`. Skeleton and
  possible-d-sep stage, then the complete orientation rules R1-R10 (Zhang,
  *Artificial Intelligence* 2008). Same `ci_test`, `significance_level`,
  `max_cond_vars`, `expert_knowledge` and `show_progress` parameters. Later
  variants: RFCI (Colombo et al., *Ann. Stat.* 2012) for speed, GFCI.
- **Metrics:** SHD and adjacency/orientation confusion matrices on PAG marks;
  `ImpliedCIs`/`FisherC` via m-separation.
- **Tests:** recover known PAGs from oracle CI tests (e.g. the examples in
  Zhang 2008); agree with causal-learn's FCI on random graphs.

### 20. Identification from CPDAGs, MAGs and PAGs (generalized adjustment)

**Relevance (2026-12-11): appendix slides only.** The DAG/PDAG/ADMG/MAG part is
done. The open part, PAGs, comes up only on the appendix slide "Identification From
a Learned Graph" ("that part is planned"), and needs 19 first.

**Need.** Discovery returns an equivalence class (a CPDAG from PC, a PAG from
FCI). The workshop's story is "learn a class, then ask whether the effect is
identified anyway". The `Adjustment` docstring already cites the right method:
Perković, Textor, Kalisch and Maathuis, *JMLR* 2018.

**Proposal.**
- An `is_amenable(graph, X, Y)` check: every proper possibly-causal path starts
  with a visible directed edge out of `X`.
- Validation with the generalized adjustment criterion: amenability, no forbidden
  node, every proper definite-status non-causal path blocked. This also fixes
  items 1, 17 and 18.
- Construction of the canonical set `Adjust(X, Y, G)`.
- One code path for DAG, CPDAG, MAG and PAG.
- When it fails, the result says why (not amenable vs. no set exists).

**Tests:** the examples in Perković et al. 2018; agreement with dagitty's
`adjustmentSets` and R `pcalg::adjustment` on random graphs.

**Status (2026-12-11).** **Mostly done** on dev by #3663: `is_amenable`, the
forbidden set and validation with the generalized adjustment criterion, with one
code path for DAG, PDAG (CPDAG), ADMG and MAG; items 1, 17 and 18 are fixed by it.
**Still open:** PAGs, which need item 19 (FCI and a `PAG` class); a failed
identification returns `found = False` without saying why (not amenable vs. no
set); and the cross-check against dagitty/pcalg on random graphs (not verified
here).

### 21. ID algorithm (complete identification) in a release

**Relevance (2026-12-11): still relevant.** The slide "The ID Algorithm: A Formula,
or Proof There Is None" (`9_identification.tex`) and notebook 06 §7 use `ID`, which
1.1.2 does not have; the slide prints the bare `False`. The unsimplified formulas
show up in appendix 01-06. Re-checked: a non-identifiable effect still returns
`False`.

**Need.** The answer to "no adjustment set exists, but is the effect
identifiable some other way?" Adjustment and front door are special cases.

**Status.** `pgmpy.identification.ID` exists on dev (Shpitser and Pearl,
AAAI 2006) and gave correct answers on every case above. It is not in 1.1.2.
The slide "The ID Algorithm: A Formula, or Proof There Is None" and notebook 08 (now 09)
(section 5) use it.

**Proposal.**
- Release it.
- Return the same `(result, success)` shape as `Adjustment` and `Frontdoor`
  instead of a bare `False`.
- Add IDC (conditional effects) and a hedge certificate that explains
  non-identification.
- Add an estimator that evaluates the returned expression from data (plug-in
  for discrete data).
- Simplify the returned formula. Three appendix notebooks (2026-12-11) got
  correct but unsimplified sums: Berkeley's total effect prints
  `Σ_d P(d | Gender) P(Admitted | d, Gender)` instead of `P(Admitted | Gender)`,
  birth weight's `Σ_l P(l | smoker) P(died | l, smoker)` instead of
  `P(died | smoker)`, and the IPL toss (a root exposure) a three-term sum over
  `Field first` and `Season` instead of `P(Win | Toss)`. R's `causaleffect`
  simplifies its ID output (Tikka and Karvanen, *JMLR* 2017); something similar
  would make pgmpy's formulas readable on a slide.

### 22. Efficient adjustment set (`variant="minimal_variance"`)

**Relevance (2026-12-11): not relevant anymore.** The income graph now has one valid
set, {Age, Sex} ("pgmpy Finds Adjustment Sets", notebook 06 §4), so no slide asks
which set to pick. Notebook 06 §5 only notes that optional pre-treatment variables
can make an estimate more precise.

`Adjustment(variant="minimal_variance")` raises `NotImplementedError` in both
versions. Implement the optimal set `O(X, Y) = pa(cn(X, Y)) \ forb(X, Y)`
(Henckel, Perković and Maathuis, *JRSS-B* 2022; the Witte et al. 2020
reference is already in the docstring). This answers "several sets are valid:
which one?", which the income slide raises ({Age} vs. {Age, Sex}).

### 23. Front-door estimator

**Relevance (2026-12-11): not relevant anymore.** The material identifies the front
door ({Tar}: "The Front Door: Identification Without Adjustment", notebook 06 §7)
but never estimates it.

`Frontdoor` identifies the mediator set, but `pgmpy.prediction` has only
`NaiveAdjustmentRegressor`, `DoubleMLRegressor` and `NaiveIVRegressor`.

**Proposal.** A `FrontdoorRegressor` that takes the graph with its `frontdoor`
role and fits two stages: `M ~ X`, then `Y ~ M + X`, averaged over `X`. For
the linear case, the product of the two path coefficients.

### 24. Instruments outside the identification API

**Relevance (2026-12-11): appendix notebooks only.** `9_identification.tex` names an
instrument as an option, with no code; appendix 06 §4.7 computes the
instrumental-variable estimate by hand.

`NaiveIVRegressor` exists, and instruments can be found with
`CausalInference.get_ivs` / `get_conditional_ivs`, but `pgmpy.identification`
has no instrument class. A user who learns `Adjustment` and `Frontdoor` will
not find it there.

**Proposal.** An `identification.Instrument` class with the same
`identify`/`validate` interface. It would set an `instruments` role that
`NaiveIVRegressor` reads, as `NaiveAdjustmentRegressor` reads `adjustment`.

### 25. Deprecation shims for the old graph constructors

**Relevance (2026-12-11): not relevant anymore.** The material uses the dev API
throughout, so only the release needs the shims.

On dev, `PDAG`, `MAG` and `ADMG` inherit one constructor from `_CoreGraph`
(`base/_base.py:158`): `edge_list=[(u, v, edge_type)]`, `exposures`,
`outcomes`, `latents`, `roles`. The 1.1.2 keyword arguments now raise
`TypeError: _CoreGraph.__init__() got an unexpected keyword argument ...`:

| Class | 1.1.2 arguments | dev |
|---|---|---|
| `PDAG` | `directed_ebunch`, `undirected_ebunch`, `latents`, `exposures`, `outcomes`, `roles` | `edge_list` (`"->"`, `"--"`) |
| `MAG` | `ebunch`, `latents`, `exposures`, `outcomes`, `roles` | `edge_list` |
| `ADMG` | `directed_ebunch`, `bidirected_ebunch`, `latents`, `roles` | `edge_list` (`"->"`, `"<>"`) |

pgmpy's AGENTS.md (rule 8) asks for the new API alongside a deprecated shim.

**Suggested fix.** Accept the old keywords for one release, convert them to
`edge_list`, and raise a `FutureWarning` naming the replacement
(`deprecate-api` skill). Do the same for `MAG(ebunch)` if the old tuple format
differs. Add a test per class that builds the 1.1.2 docstring examples. This is
needed before the release, since the release is the first to ship the new graph
API.

---

## Found while moving the notebooks to the dev API

Every notebook was executed on 1.1.2 (`scratchpad/baseline112/`) and on dev,
and the outputs were compared cell by cell. Repros:
`scratchpad/probe_cpd/pearsonr_repro.py`, `tpx2_nuf2.py`, `sachs_dtype.py`.

### 26. `Pearsonr(data=)` fails if any column is non-numeric (dev regression)

**Relevance (2026-12-11): still relevant.** A dev regression that would ship.
Notebook 02 §9 builds a numeric-only frame for the test (`# numeric columns only`);
every other frame in the material is numeric by construction. Re-checked: still
raises.

```python
d = pd.DataFrame({"x": rng.normal(size=50), "y": rng.normal(size=50),
                  "country": ["a"] * 50})
Pearsonr(data=d)(X="x", Y="y", Z=[])
# 1.1.2: True
# dev:   ValueError: could not convert string to float: 'a'
```

**Cause.** Since f5199792 (#3587, "Optimize linear regression based
computation"), the constructor fits `CovarianceRegression().fit(X=data)` on the
whole frame (`ci_tests/pearsonr.py:81`), which converts every column with
`X.to_numpy(dtype=float)` (`utils/covariance_regression.py:99`). Before, only
the columns of each test were used. A label column, an ID column or a
categorical covariate anywhere in the frame now breaks every test, even tests
that never touch it. Notebook 03 hit it with the storks table (country names);
it now reads them as the index.

**Suggested fix.** Fit the covariance lazily on the numeric columns, or on the
columns a test asks for; raise a clear error only when a test uses a
non-numeric column. Test: a frame with a string column, testing two numeric
columns. The Gaussian structure scores have the same pattern: they fit the whole
frame in the constructor (`structure_score/log_likelihood_gauss.py:69`).
`LinearGaussianMLE` is fine: it fits only the model's nodes.

### 27. PC resolves conflicting v-structures silently

**Relevance (2026-12-11): still relevant.** The slide "Two Knockdowns Disagree About
One Arrow" (`7_causal_discovery.tex`) and notebook 04 §6 show PC reporting NUF2 →
TPX2 without a warning. Re-checked on `64eec5de`: PC now has an `orient_rule` option
(`None`, the default, keeps the *first* orientation; `"pvalue"` and `"effect"` rank
candidate colliders by strength), but a conflict is still skipped silently and no
edge is marked. The notebook still gets NUF2 → TPX2.

**Need.** On real data, v-structures found from different triples can orient
the same edge both ways. PC then keeps one of them (the last in 1.1.2, the first
on dev) and says nothing, although the conflict is evidence that the model is wrong,
typically a hidden common cause.

**Example** (K562 Perturb-seq, the TPX2 and NUF2 knockdowns as context
variables, `tpx2_nuf2.py`):

| Test | p |
|---|---|
| silence_TPX2 ⟂ NUF2 | 0.81 |
| silence_TPX2 ⟂ NUF2 \| TPX2 | 1.2e-10 |
| silence_NUF2 ⟂ TPX2 | 0.72 |
| silence_NUF2 ⟂ TPX2 \| NUF2 | 8.7e-05 |

The first pair makes TPX2 a collider (NUF2 → TPX2), the second makes NUF2 one
(TPX2 → NUF2). PC (`ExpertKnowledge` with the knockdowns in the first tier)
returns NUF2 → TPX2 without a warning; the NUF2 knockdown gives that arrow no
support. FCI returns TPX2 ↔ NUF2 (item 19; on dev since 2026-12-16, checked
2026-12-18). Notebook 04 §6 uses the example to motivate FCI and runs it when installed.

**Proposal.**
- Record conflicting orientations during v-structure detection and emit a
  warning that names the edges.
- A `conflicts=` option like pcalg's `solve.confl` / `u2pd`: `"first"` (current
  behaviour on dev; dev's `orient_rule` could take these values), `"bidirected"` (mark the edge `<->`, a hint at a hidden cause), or
  `"undirected"` (leave it unoriented).
- Expose the conflicts on the fitted estimator (`conflicting_edges_`).
- **Tests:** an oracle CI test with two conflicting colliders; the warning
  fires and each option gives the documented mark.

**Reference.** Colombo and Maathuis, *JMLR* 2014 (order-independent PC,
conflict handling); pcalg `skeleton`/`pc` documentation.

### 28. Discovery results and BIC values changed between 1.1.2 and dev

**Relevance (2026-12-11): still relevant.** `7_causal_discovery.tex` shows the dev
numbers: census "0 of 19" arrows against time and Sachs "4 of 8" ("Expert Knowledge
Narrows the Search"), and BIC −21,138 for PC ("The Same Checks for Any Graph"). If a
change is reverted before the release, these numbers change.

The same data and settings give different results on dev. The workshop numbers
are now from dev, but the changes should be confirmed as intended and listed in
the release notes:

- **PC with temporal tiers** (census extract, notebook 07): 23 edges in 1.1.2,
  19 on dev. PC without expert knowledge gives identical graphs on both.
- **JCI on Sachs** (PC with drug indicators in the first tier): different
  orientations. Dev orients all 8 protein edges, 4 as in the consensus graph.
- **BIC-g for the same graph**: −21,172 in 1.1.2, −21,138 on dev.

**Candidate commits.** Tiers: 6f834cdb (#3463, CI-test search-space screening in
`ExpertKnowledge`), 3996f12b (#3484, `root_nodes`), 5f4d35a3 (#3694, required
edges in PC). BIC: 5e057035 (#3383, Gaussian log-likelihood without
statsmodels), possibly a different variance estimator or parameter count.

**To do.** Bisect each change, decide whether it is a fix, and add a
regression test that pins the result.

---

## Found while fact-checking the workshop examples

### 29. `adult` dataset: unknown values and education order

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3776); the census
code was updated to match (status line below).

Found by the fact-check of the workshop's Adult examples (2026-12-09), on dev.

- `pgmpy/datasets/adult.py` declares `"has_missing_data": False`, but UCI's
  `?` entries are kept as a category `*`: 1,836 rows in `workclass`, 1,843 in
  `occup`, 583 in `nat-count`. Users who filter or one-hot encode these
  columns silently treat "unknown" as a real category.
- `educ` is an ordered categorical whose last levels are `Bachelors, Masters,
  Doctorate, Prof-school`; UCI's `educ-num` puts Prof-school (15) below
  Doctorate (16). Ordinal tests on `educ` use a different order from
  `educ-num`.

The workshop uses `educ-num`, so its results are unaffected; its `Native`
column (`nat-count == "United-States"`) counts the 583 unknown entries as
not born in the US. **To do:** mark `*` as missing (or set
`has_missing_data`) and order `educ` as `educ-num` does.

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3776, as suggested:
`has_missing_data` is True, `*` is read as missing (1,836 `workclass`, 1,843 `occup`,
583 `nat-count`), and `educ` ends `Masters, Prof-school, Doctorate`. **Effect on the
workshop code.** The fix changed results silently, so the census code was updated
(2026-12-11):
- Notebooks 03 and 06 used `a["occup"].astype(str)`, which kept `*` as a 15th
  category. Under pandas 3, `astype(str)` keeps NA as missing, so the Pillai tests
  in notebook 03 §5 crashed (item 44), and notebook 06's "adding occupation" estimate
  moved from 0.0380 to 0.0385. Both now label the unknowns explicitly
  (`.fillna("unknown")`), which restores every number.
- Notebooks 05 and 06 (fitted networks) dropped `*` with `.where(occupation != "*")`.
  They now let `dropna()` drop the missing values: still 30,718 complete rows.
- `Native` (`nat-count == "United-States"`) still counts the 583 unknown countries as
  not born in the US, since NA compares unequal.

---

## Found while adding parameter learning (2026-12)

Found by the spikes for the two-part restructure
(`docs/superpowers/specs/2026-12-09-spike-results.md`), on dev and upstream
dev (v1.1.2-122).

### 30. `DiscreteEM` drops rows with partly missing values

**Relevance (2026-12-11): still relevant.** The speaker note of "EM Can Learn a
Hidden Cause" (`8_fitting_and_simulating.tex`) and notebook 05 §4 say that rows with
missing cells are dropped "for now". Re-checked: EM still equals the complete-case
MLE.

**Need.** Real data have unknown entries in observed columns: the census has
1,843 unknown occupations. EM is the standard way to use those rows instead
of discarding them.

**What happens.** `DiscreteEM.fit` (`parameter_estimator/discrete_em.py:245-264`)
does three things:
- treats a column that is entirely NaN as latent;
- drops every row with a NaN anywhere else, with a `UserWarning`;
- with Occupation NaN in 1,843 rows, fits exactly the complete-case MLE
  (maximum CPD difference 0.0000).

`DiscreteBayesianNetwork.fit`'s docstring says missing cells "should be set
to `numpy.nan`", which suggests they are handled. The old
`estimators.ExpectationMaximization` (`estimators/EM.py:92`) behaves the same
way.

**Suggested fix.** In the E-step, treat each row's missing cells as latent
for that row: weight the completions by their posterior, as is already done
for latent columns. Until then, say in both docstrings that rows with
missing values are dropped.

**Test.** Delete 20% of one column at random from data simulated from a known
network. EM should recover that column's CPD closer to the truth than the
complete-case MLE does when the deletion depends on another variable
(missing at random).

### 31. `fit_update` over-weights the old table for nodes with parents

**Relevance (2026-12-11): not relevant anymore.** The `fit_update` section was
dropped with old notebook 08; nothing in the material calls `fit_update`.

**Need.** Updating a fitted network with a new batch of data, as if it had
been fitted on both batches, is the use the docstring describes
(`n_prev_samples` "determines how much weight should the new data be given").

**What happens.** `DiscreteBayesianNetwork.fit_update`
(`models/DiscreteBayesianNetwork.py:664`) sets every CPD's pseudo-counts to
`cpd.get_values() * n_prev_samples`. Each column of a CPD therefore gets
`n_prev_samples` pseudo-counts, as if every previous row had that parent
combination. For a root node this is exact; for a node with parents, the
old table outweighs the new data by `n_prev_samples / N(parent combination)`.

Census (30,718 complete rows) split in two halves, MLE on the first, then
`fit_update(second, n_prev_samples=15,359)`:
- P(Sex = Male): first half 0.6784, updated 0.6767, all rows 0.6767 (exact).
- P(Income = 1 | Education 13, Exec-managerial, 30-44, Male): first half
  0.664 (250 people), updated 0.665, all rows 0.682. The 237 new people
  (rate 0.70) are weighted as if against 15,359 old ones.

**Suggested fix.** Scale each column by the previous count of its parent
combination, `N_prev(pa) * P(x | pa)`, which needs those counts: either keep
them on the model after `fit` (e.g. a `counts_` attribute per CPD) or compute
them from the model as `n_prev_samples * P(pa)` by inference. Until then, say
in the docstring that the weight is per parent combination.

**Test.** Fit on half of a dataset, `fit_update` with the other half: every
CPD should equal the MLE on all rows (to floating-point error).

### 32. PC's graph comes out in a different order in each Python session

**Relevance (2026-12-11): still relevant.** The slide "Continuous Variables: One
Regression per Node" (`8_fitting_and_simulating.tex`) builds the network from
`sorted(dag.edges())` for this reason. Re-checked with that slide's code: the same
59 edges come out in a different order for hash seeds 1, 2 and 3.

**Need.** A seeded analysis should repeat exactly: discovery, then
`simulate(..., rng=0)` on a network built from the learned graph.

**What happens.** `PC(...).fit(data).causal_graph_` lists its edges (and so
its nodes) in an order that depends on Python's string hashing, which changes
per process unless `PYTHONHASHSEED` is fixed. Same data, same graph, but
`list(dag.edges())` starts with `('TPX2', 'CENPE')`, `('TPX2', 'NUF2')` or
`('TPX2', 'SMC4')` for hash seeds 1, 2, 3. A `LinearGaussianBayesianNetwork`
built from those edges then simulates in a different node order, so
`simulate(100_000, do={"RPS19": ...}, rng=0)` gives NUF2 +0.0015 in one
session and -0.0006 in another; the printed parent order of a CPD can change
too. Building the model from `sorted(dag.edges())` makes all of it repeat.

**Suggested fix.** Build `causal_graph_` with the nodes in the data's column
order and the edges sorted by that order (the sets used inside PC can stay).
Optionally, have `simulate` draw in a canonical order.

**Test.** Run PC on the same data in two subprocesses with different
`PYTHONHASHSEED` values: `list(causal_graph_.edges())` should be identical.

**Also seen (2026-12-18, dev `2d97196e`).** A model built from a fixed edge list
shows a milder form. The kidney-stone network of the slide "In pgmpy, Each Table Is
a TabularCPD" (`3_causal_graphs.tex`) gives the same drawn values for hash seeds 1,
2 and 3, but `simulate` returns the columns as `treatment, success, size`,
`treatment, size, success` or `size, success, treatment`. The slide "A Causal Graph
Is a Simulator" selects the columns by name before printing. A canonical column
order (topological, or the order the nodes were added) would make printed
simulations repeat.

---

## Found while adding expert-in-the-loop discovery (2026-12-10)

Found while adding `ExpertInLoop` and `LLMPairwise` to the Causal Discovery
section (notebook 07, section 3), on dev (`21b1a75f`) and upstream dev. PyPI
1.1.2 has the same comparison in its `ExpertInLoop`.

### 33. `ExpertInLoop` ignores negative associations with signed tests

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3775). Notebook 04
§5 now passes `ci_test="pearsonr"`; the `AbsPearsonr` workaround below and the text
explaining it were removed.

**Need.** Any association, positive or negative, whose effect size exceeds
`effect_size_threshold` should be proposed as an edge.

**What happens.** `_test_all` stores the first value of `ci_test.run_test`,
the test *statistic*, as `effect`, and `_fit` compares it with the threshold
with its sign: `effect >= effect_size_threshold` to add an edge,
`effect < effect_size_threshold` (and a large p-value) to remove one. For
`pearsonr` the statistic is the signed correlation, so every negative
association counts as no effect. On the census, sex is never linked to
marriage (r = -0.42) or hours (r = -0.23). Minimal repro (the local dev
checkout and upstream dev; PyPI 1.1.2's `ExpertInLoop` has an older API without
`pairwise_estimator`, so this code needs dev in any case):

```python
import numpy as np
import pandas as pd
from pgmpy.base import DAG
from pgmpy.causal_discovery import ExpertInLoop

rng = np.random.default_rng(0)
x, noise = rng.normal(size=2000), rng.normal(size=2000)


class Order:
    def fit(self, X):
        self.causal_graph_ = DAG([tuple(X.columns)])
        return self


for sign in [1, -1]:
    df = pd.DataFrame({"X": x, "Y": sign * x + noise})
    g = ExpertInLoop(pairwise_estimator=Order(), ci_test="pearsonr", show_progress=False).fit(df).causal_graph_
    print(list(g.edges()))  # [('X', 'Y')], then []
```

Tests whose statistic is never negative (Pillai's trace, chi-square) are not
affected. `Pearsonr` already reports `effect_size=abs(coef)` in its result.

**Suggested fix.** Compare the test's effect size (`effect_size`, or
`abs(statistic)` for tests without one), not the raw statistic.

**Test.** The repro above should give `[('X', 'Y')]` for both signs.

**Workshop workaround.** Notebook 04 (section 5) passes a four-line subclass,
`AbsPearsonr(Pearsonr)`, whose `run_test` returns `abs(r)`, with
`effect_size_threshold=0.1` (since 2026-12-11; before that `ci_test="pillai"`
with 0.01). Same 9 census edges (10 with the wrong answer) in 0.1 s instead of
about a minute; the loop asks 12 pairs instead of 11 (Married - Hours, "don't
know"), because Pillai's residuals for the binary variables differ slightly.

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3775, as suggested: `ExpertInLoop`
compares the test's `effect_size_` (|r| for `Pearsonr`) with the threshold, in both
the edge search and the cycle breaking, and the legacy CI-test adapter sets
`effect_size_ = |statistic|`. The repro gives `[('X', 'Y')]` for both signs.
`ci_test="pearsonr"` with `effect_size_threshold=0.1` can replace `AbsPearsonr`.
Custom CI tests must now set `effect_size_`.

### 34. `LLMPairwise` cannot answer "no direction"

**Relevance (2026-12-11): still relevant.** The slide "A Language Model as the
Expert" (`7_causal_discovery.tex`) and notebook 04 §5 contrast the time-order
expert's "don't know" with `LLMPairwise`, which cannot give it.

**Need.** An expert in `ExpertInLoop` may answer "don't know" or "neither
causes the other"; the loop then leaves the pair out (it treats a graph
without the edge as no orientation and blacklists the pair).

**What happens.** `LLMPairwise` offers only "1. A causes B" and "2. B causes
A" and always returns one edge. In the census it would have to orient race
and country of birth, or sex and race, pairs that no one would connect by an
arrow; the time-order expert in notebook 07 answers "don't know" for both.

**Suggested feature.** A third option in the prompt ("neither / not sure"),
parsed to an empty graph, so the loop skips the pair as for a human expert.
Optionally return the model's stated confidence.

**Test.** With a mocked `litellm.completion` that returns "3", `fit` should
give a graph with both nodes and no edge, and `ExpertInLoop` should leave the
pair out.

---

## Found while writing the appendix notebooks (2026-12-11)

Found while writing the case-study notebooks in `appendix/` (one per motivating
example), on upstream dev `64eec5de`; each repro also fails the same way on PyPI
1.1.2 unless noted. The notebooks work around all of them.

### 35. A joint `do` on a variable and its parent ignores the parent's value

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3775). Appendix 04
no longer passes `adjustment_set=set()`, and its note on this bug was removed;
appendix 03 still passes the set it identified in its Step 4, now without the
explanation of the bug.

```python
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import CausalInference
from pgmpy.models import DiscreteBayesianNetwork
m = DiscreteBayesianNetwork([("S", "L"), ("S", "D"), ("L", "D")])
m.add_cpds(TabularCPD("S", 2, [[0.5], [0.5]]),
           TabularCPD("L", 2, [[0.9, 0.6], [0.1, 0.4]], evidence=["S"], evidence_card=[2]),
           TabularCPD("D", 2, [[0.99, 0.9, 0.95, 0.8], [0.01, 0.1, 0.05, 0.2]],
                      evidence=["S", "L"], evidence_card=[2, 2]))
ci = CausalInference(m)
[ci.query(["D"], do={"S": s, "L": 1}).get_value(D=1) for s in [0, 1]]
# [0.15, 0.15]; expected [0.10, 0.20]
```

**What happens.** Without `adjustment_set`, `query` adjusts for the parents
of all do-variables (`CausalInference.py:1045`). `S` is a parent of `L`, so
`S` lands in the adjustment set, and `evidence = {**do, **adj_evidence}`
(`:1105`) lets the adjustment value overwrite the do value. The query averages
over `S` and returns the same number for both values. Passing
`adjustment_set=set()`, or querying `VariableElimination(m.do(["S", "L"]))`,
gives the correct 0.10 and 0.20.

**Where it bit.** Appendix 03 (Berkeley: the direct effect of gender with
department fixed) and 04 (birth weight: smoking with low weight fixed). This is
the controlled direct effect, so any mediation example will hit it.

**Suggested fix.** Remove the do-variables from the default adjustment set
(`get_parents(do_vars) - set(do_vars)`), and merge as `{**adj_evidence, **do}`
so that `do` always wins. Test: the repro above.

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3775, differently: without
`adjustment_set`, `query` now runs the inference on the mutilated model
`model.do(do)` instead of an adjustment formula. The repro gives `[0.10, 0.20]`; a
single `do` gives the same as before (0.11); a latent parent of the do-variable no
longer raises (it gives the interventional answer, 0.55 on a test model). An
explicit `adjustment_set` still uses the adjustment formula, so its merge order
(`{**do, **adj_evidence}`) matters only when a user passes a set that contains a
do-variable.

### 36. `DAG` and `ADMG` constructors cannot give roles to nodes without edges

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3775). Appendix 01
now builds its candidate graphs as `ADMG(edge_list=edges, exposures=["Films"],
outcomes=["Drownings"])`, the no-edge graph included.

```python
from pgmpy.base import DAG, ADMG
DAG(ebunch=[], exposures={"X"}, outcomes={"Y"})       # ValueError: Variable 'X' not found
ADMG(edge_list=[], exposures={"X"}, outcomes={"Y"})   # same
```

**Need.** The "no causal link" candidate graph (appendix 01, Cage vs.
drownings) has two nodes and no edge. The constructor has no way to declare
isolated nodes, so roles cannot be set there. Workaround: build the graph, then
`add_nodes_from` and `with_role`.

**Suggested fix.** Add the role variables as nodes, or accept a `nodes=`
argument as `DAG`'s `latents=` already implies.

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3775: the `DAG` and `_CoreGraph`
constructors add the variables of `latents`, `exposures`, `outcomes` and `roles` as
nodes. Both lines of the repro give a graph on X and Y with the roles set.

### 37. `Pearsonr.dof_` keeps a stale value after a conditional test

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3775); nothing in
the material reads `Pearsonr.dof_` anyway.

```python
import numpy as np, pandas as pd
from pgmpy.ci_tests import Pearsonr
df = pd.DataFrame(np.random.default_rng(0).normal(size=(50, 3)), columns=list("XYZ"))
t = Pearsonr(data=df); t(X="X", Y="Y", Z=["Z"]); t(X="X", Y="Y", Z=[])
t.dof_   # 47, left over from the conditional test; a fresh marginal test has no dof_
```

**Suggested fix.** Set `dof_` on every call (`n - 2 - len(Z)`), as the other
attributes are. Dev only (1.1.2 has no `Pearsonr` class).

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3775, as suggested, in `Pearsonr`
and `PearsonrEquivalence`: the repro gives 47, then 48.

### 38. `is_dconnected` to a latent node is always False by default

**Relevance (2026-12-11): not relevant anymore.** Fixed on dev (#3775). The fix
removed the argument that appendix 04 and 05 passed (item 43); both now call
`is_dconnected` without it, and appendix 04's note on the flag was removed.

```python
from pgmpy.base import DAG
g = DAG([("S", "L"), ("U", "L")], latents={"U"})
g.is_dconnected("S", "U", observed=["L"])                        # False
g.is_dconnected("S", "U", observed=["L"], include_latents=True)  # True
```

**What happens.** The active trails are filtered to observed nodes unless
`include_latents=True`, so a query whose end point is latent can never be
True. The collider argument in appendix 04 (birth weight: conditioning on low
weight connects smoking to the hidden other causes) needs exactly this query.

**Suggested fix.** When the end node itself is latent, include it (or raise a
`ValueError` that names `include_latents`). At least say so in the docstring.

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3775: `is_dconnected` always
includes latent nodes, so the repro's default call gives True. The
`include_latents` parameter was deleted rather than deprecated (item 43).

### 39. Two small API surprises

**Relevance (2026-12-11): not relevant anymore.** Both fixed on dev (#3776).
Notebook 06 §5's `without_role(...).with_role(...)` is now the documented way to
change a role; notebook 03 §5 keeps `get_assertions()` for its one-line output.

- `with_role` adds to a role instead of replacing it:
  `g.with_role("outcomes", "conversion")` on a graph whose outcome is `visit`
  gives `["visit", "conversion"]`; changing the outcome needs
  `g.without_role("outcomes").with_role("outcomes", "conversion")`. Worth a line
  in the docstring, or a `replace=True` option.
- An empty `Independencies` prints as an empty line
  (`print(DAG([("A", "B"), ("B", "C"), ("A", "C")]).get_independencies())`), which
  reads like a bug on a slide or in a notebook. Printing `(none)` would help.

**Status (2026-12-11, `b5a2c5b0`).** **Fixed** by #3776, both as suggested: the
`with_role` docstring says the role is added and shows
`graph.without_role(role).with_role(role, variables)` for replacing it (the behaviour
is unchanged), and an empty `Independencies` prints `Independencies()`.

### 40. No IDA: the set of possible effects from a CPDAG

**Relevance (2026-12-11): appendix notebooks only.** Appendix 08 has the
hand-written local IDA; the yeast note in `7_causal_discovery.tex` points to it.

Found in appendix 08 (yeast deletions). When PC returns a CPDAG and the effect
of X on Y is not identifiable, `Adjustment().identify` only says so; there is
no way to get the multiset of possible effects, one per valid parent set of X
(Maathuis, Kalisch and Bühlmann, *Ann. Stat.* 2009; pcalg `ida`, `idaFast`,
`jointIda`). This is the method of the knockout-prediction result the deck
cites.

```python
from pgmpy.base import PDAG
from pgmpy.identification import Adjustment
g = PDAG(edge_list=[("X", "S", "--"), ("S", "Y", "--"), ("X", "Y", "--")],
         roles={"exposures": "X", "outcomes": "Y"})
Adjustment().identify(g)   # (g, False); no way to get {beta | pa(X) in {}, {S}}
```

Suggested fix: an estimator (local IDA first) that, for each locally valid
parent set of X in the CPDAG, regresses Y on X and that set and returns the
coefficients; summaries such as min |effect| rank candidate experiments.
Appendix 08 has a 12-line local IDA (`get_parents`, `get_neighbors(edge_types="--")`,
`has_edge`) that could serve as a reference.

---

## Found in the deck review (2026-12-11)

### 41. No inverse propensity weighting estimator

**Relevance (2026-12-11): yes.** Notebook 06 §9 compares estimators that share
one adjustment set; the deck's "Estimators" and "Estimates With and Without a
Ground Truth" slides list IPW among them.

Found in the 2026-12-11 deck review. `pgmpy.prediction` has
`NaiveAdjustmentRegressor` (regression adjustment and g-computation with any
scikit-learn regressor) and `DoubleMLRegressor`, but nothing that models the
treatment instead of the outcome. The `NaiveAdjustmentRegressor` docstring
itself names inverse propensity weighting as the next step. Notebook 06 computes
IPW by hand:

```python
from sklearn.linear_model import LogisticRegression
Z = obs[["log_history", "recency"]]                      # the adjustment set, typed again
p = LogisticRegression().fit(Z, obs.email).predict_proba(Z)[:, 1]
w1, w0 = obs.email / p, (1 - obs.email) / (1 - p)
ipw = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()   # 0.058 (experiment 0.061)
```

The adjustment set has to be copied from `Adjustment().identify` by hand, which
is the step the other estimators take from `causal_graph`.

Suggested fix: an `IPWRegressor` (or `PropensityWeightingEstimator`) in
`pgmpy.prediction` that takes `causal_graph` like the others, reads the
adjustment set from it, fits any scikit-learn classifier for the propensity,
and returns the normalized (Hájek) weighted difference; options for weight
trimming and a stabilized variant. An AIPW variant (outcome plus treatment
model) would sit between this and `DoubleMLRegressor`.

### 42. GES, `ExhaustiveSearch` and `SP` take no expert knowledge

**Relevance (2026-12-11): yes, as a caveat.** The note of "Expert Knowledge
Narrows the Search" and notebook 04 §3 say which algorithms accept an
`ExpertKnowledge` object; they used to say "every discovery algorithm".

Found in the 2026-12-11 deck review. In `pgmpy.causal_discovery`, `PC`,
`HillClimbSearch`, `MMHC` and `ExpertInLoop` take `expert_knowledge`; `GES`,
`ExhaustiveSearch` and `SP` declare `"capability:expert_knowledge": []` and
have no such parameter, so time tiers or forbidden edges cannot be passed to
them.

Suggested fix: accept `expert_knowledge` in GES (forbidden and required edges
restrict the insert and delete operators; tiers become forbidden edges), and in
the two exhaustive searches as a filter on candidate graphs.

---

## Found while re-checking upstream dev `b5a2c5b0` (2026-12-11)

Found by re-running every notebook on upstream dev after #3775 and #3776.

### 43. `is_dconnected(include_latents=)` was removed without a deprecation

**Relevance (2026-12-11): not relevant to the material anymore.** Appendix 04 and 05
passed `include_latents=True` (the workaround for item 38) and crashed on
`b5a2c5b0`; both now call `is_dconnected` without it. It matters for the release.

```python
from pgmpy.base import DAG
g = DAG([("S", "L"), ("U", "L")], latents={"U"})
g.is_dconnected("S", "U", observed=["L"], include_latents=True)
# 1.1.2 and dev 64eec5de: True
# dev b5a2c5b0: TypeError: DAG.is_dconnected() got an unexpected keyword argument 'include_latents'
```

**What happens.** #3775 fixed item 38 by always passing `include_latents=True` to
`active_trail_nodes` and deleting the parameter from `is_dconnected`. Every call
that passes it, including code written for 1.1.2, now raises.
`active_trail_nodes` keeps `include_latents` (default False).

**Suggested fix.** Keep the keyword for one release, ignore it, and raise a
`FutureWarning` saying latent nodes are now always included (pgmpy's AGENTS.md rule 8;
the `deprecate-api` skill), as item 25 asks for the graph constructors.

### 44. CI tests do not check for missing values

**Relevance (2026-12-11): still relevant.** Since item 29's fix, `adult` has missing
values. Notebook 03 §5 tests the census with `PillaiTrace`, and crashed on
`b5a2c5b0` until the census code labelled the unknown occupations `unknown`
(notebooks 03 and 06).

```python
import numpy as np, pandas as pd
from pgmpy.ci_tests import Pearsonr, PillaiTrace
rng = np.random.default_rng(0); n = 300
d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n),
                  "occ": pd.Categorical(rng.choice(["a", "b", "c"], size=n))})
d.loc[:9, "occ"] = np.nan
PillaiTrace(data=d)(X="occ", Y="x", Z=["z"])
# ValueError: Unable to coerce to DataFrame, shape must be (300, 3): given (300, 4)
PillaiTrace(data=d)(X="x", Y="z", Z=["occ"])   # runs, without a warning

e = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n)})
e.loc[:9, "x"] = np.nan
t = Pearsonr(data=e)
t(X="x", Y="y", Z=[]), t.p_value_              # (False, nan): "dependent", silently
```

**What happens.**
- `PillaiTrace`: a categorical X or Y with missing values gets one dummy column fewer
  than its predictions (`get_residuals`, `ci_tests/_base.py:125`), and pandas raises
  a shape error that does not mention missing values. Missing values in Z pass
  without a warning.
- `Pearsonr`: the p-value is NaN, and `NaN >= significance_level` is False, so the
  test reports dependence. A test that always reports dependence never lets PC
  remove an edge.

Datasets tagged `has_missing_data` (now `adult`) go straight into these tests.

**Suggested fix.** Check the columns of each test for missing values. Either raise a
`ValueError` naming them, or drop the incomplete rows for that test (test-wise
deletion) with a warning. Test: the repro above.

### 45. `PDAG.edges()` loses the direction of directed edges

**Relevance (2026-12-17): low.** Found while checking the new slide "How PC Learns a
Graph" (PC on email, past spending and visit of the Hillstrom data): `edges()` listed
`('visit', 'log_history')` while `directed_edges` said `log_history -> visit`. The
material reads `directed_edges` or uses `return_type="dag"`, so nothing is affected.

```python
from pgmpy.base import PDAG
p = PDAG(edge_list=[("B", "A", "->"), ("C", "A", "->")])
list(p.edges())        # [('B', 'A'), ('A', 'C')]  -- C -> A shown as ('A', 'C')
p.directed_edges       # {('B', 'A'), ('C', 'A')}  -- correct
```

**What happens.** `PDAG` is built on `_CoreGraph`, an `nx.MultiGraph`, so `edges()`
returns unordered node pairs in storage order; the direction lives only in the edge
data (`{'C': '-', 'A': '>'}`). A user who knows `DAG.edges()` (where `(u, v)` means
`u -> v`) reads the wrong direction without an error.

**Suggested fix.** Either make `edges()` on `PDAG` (and `ADMG`, `MAG`, `PAG`) return
directed edges as `(tail, head)`, or document prominently that `edges()` is
unordered and point to `directed_edges`. Test: the repro above.

---

## Suggested build order

Dependencies first, then the order in which the workshop material uses the
features. Item 26 is a regression on dev and 43 a breaking change: fix both before
the release, with the shims of 25. Item 44 (missing values) and the check in 28 fit
in anywhere. Fixed or documented so far: 1-5, 10, 15-18, 29, 33, 35-39.

| Step | Items | Needs | Unblocks in the workshop / tutorial |
|---|---|---|---|
| 1 | `PAG` class (part of 19) | dev's `_CoreGraph` (already stores circle marks) | **done on dev (#3786, 2026-12-16)**: FCI output; identification from PAGs still open (20) |
| 2 | Generalized adjustment, amenability (20); fixes 1, 17, 18 | step 1 for PAGs | **done on dev for DAG/PDAG/ADMG/MAG (2026-12-11)**; PAGs follow step 1 |
| 3 | FCI (rest of 19) and PAG metrics | step 1 | **FCI done on dev (#3786, 2026-12-16)**; PAG metrics not checked; notebook 04 §6 runs FCI when installed (the slide was cut) |
| 4 | Discovery API: `scoring` parameter (13), PDAG/PAG scoring for the other metrics (11), node mismatch (12), conditional tests in `CorrelationScore` (14), JCI wrapper (8), conflict reporting in PC (27), expert knowledge in GES (42). **Done on dev (2026-12-11):** Sachs expert knowledge (15), CPDAGs in the default metric (11), the F1 class in `CorrelationScore` (14) | steps 1, 3 for PAGs | validation slides; the pipeline slide (appendix); interventional discovery; the TPX2/NUF2 slide |
| 5 | Front-door estimator (23), sensitivity analysis (7), IPW estimator (41) | none | appendix 02 and 06 E-values without hand-written code (7); §9 without hand-written IPW (41); 23 is not needed: the material never estimates the front door |
| 6 | ID return shape and IDC (21), efficient adjustment (22), instruments (24) | step 2 for a shared result type | the ID slide (21); 22 and 24 are not needed by the workshop |
| 7 | Constructor shims (25) | none | needed for the release, not for the material |

Until a step lands, the material keeps a placeholder where its output goes. It
uses what already works on dev: DAGs with `latents=` for `Adjustment` and
`Frontdoor`, and `ID` on ADMGs.

Not in a step: 44 (missing values in CI tests) and 43 (deprecation shim) are small
and independent; 43 belongs with 25 before the release.
