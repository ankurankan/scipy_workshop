"""Yeast gene deletions vs. wild-type variation: an extract of the Kemmeren et al. deleteome.

Data: Kemmeren et al., "Large-scale genetic perturbations reveal regulatory
networks and an abundance of gene-specific repressors", Cell 157:740 (2014):
two-colour microarrays of Saccharomyces cerevisiae, every sample hybridized
against the same pool of wild-type RNA. Three tab-separated files from the
Holstege lab (pages "Downloads" and "Downloads - causal inference" of
https://deleteome.holstegelab.nl; no login), downloaded 2026-12-11:

  https://deleteome.holstegelab.nl/data/downloads/causal_inference/limma_MARG_wt_pool.txt  (46 MB)
  https://deleteome.holstegelab.nl/data/downloads/causal_inference/limma_MARG_wt_pool_platereader.txt  (29 MB)
  https://deleteome.holstegelab.nl/data/downloads/deleteome_responsive_mutants_controls.txt  (136 MB)

  - The two wild-type files: 161 + 101 wild-type cultures, grown in flasks or in
    a plate reader; per culture, M = log2(culture / reference pool) for 6,182
    probes. The observational data of Meinshausen et al. (PNAS 2016), who used
    them to validate causal inference against the deletions.
  - The mutant file: the 700 "responsive" deletion mutants (four or more
    significant changes: p < 0.05 and fold change > 1.7), one limma estimate per
    mutant and probe, M = log2(mutant / wild type) from replicate cultures,
    with a p-value.
The server sends gzip on request (curl -H "Accept-Encoding: gzip" -o
<name>.txt.gz <url>: 86 MB instead of 212 MB); this script reads either form.
The hybridizations behind these files are in GEO (GSE42527 responsive mutants,
GSE42526 the others, GSE42215 and GSE42217 wild type). The deleteome site states
no licence; NCBI places no restrictions on GEO data, though submitters may
claim rights.

Both kinds of row are log2 ratios against wild type, so they share a scale: a
wild-type row is one culture's natural deviation (mean about 0 for every
gene), a deletion row is the shift that deleting one gene causes.

Genes: a subset small enough for PC and IDA to run in seconds, in which the
deletions do change other genes.
  1. Mutants in the standard background (9 mating-type-a strains drop out),
     whose name matches an ORF with a single probe on the array (27 drop out,
     mostly mutants named by an alias such as CDK8 or MED12), and whose
     deletion shows in the gene's own expression (M <= -1, at most half the
     wild-type level; 45 drop out): 619 of the 700.
  2. Among those 619 genes, a perturbation link x -> y wherever deleting x
     changes y significantly by the paper's criterion (p < 0.05, fold change
     > 1.7): 2,866 links.
  3. The GENES genes with the most links (in + out; ties by ORF name): 455
     links among the 60.
Selection uses only the deletion data, never the wild-type data or any
method's predictions. Every kept gene is both deleted (one deletion row) and
measured in all rows, so each ordered pair has a measured effect.

Rows: the 262 wild-type cultures (`deleted` = "none", `culture` = flask or
plate) and the GENES deletion mutants (`deleted` = the deleted gene,
`culture` = "mutant"). Columns: standard gene names (the ORF name if there is
none). Values rounded to 4 decimals.

Usage: python3 -I data/yeast_deletions.py <folder with the three files, .txt or .txt.gz>
Writes yeast_deletions.csv next to this script.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

GENES = 60
SRC = pathlib.Path(sys.argv[1])


def find(name):
    """The file `name` in SRC, as downloaded or gzip-compressed."""
    for path in (SRC / name, SRC / f"{name}.gz"):
        if path.exists():
            return path
    sys.exit(f"missing {name} in {SRC}")


def wild_type(name, culture):
    """M values (log2 culture / reference pool) of one wild-type file: cultures x ORFs."""
    head = pd.read_csv(find(name), sep="\t", header=None, nrows=2, dtype=str)  # names, data types
    body = pd.read_csv(find(name), sep="\t", header=None, skiprows=5, low_memory=False)
    m = head.columns[head.iloc[1] == "M"]
    data = body[m].T.set_axis(body[0], axis=1)
    data.index = head.iloc[0, m].str.replace(" vs. wt", "", regex=False)
    return data.assign(culture=culture)


wt = pd.concat([wild_type("limma_MARG_wt_pool.txt", "flask"),
                wild_type("limma_MARG_wt_pool_platereader.txt", "plate")])

path = find("deleteome_responsive_mutants_controls.txt")
head = pd.read_csv(path, sep="\t", header=None, nrows=2, dtype=str)
body = pd.read_csv(path, sep="\t", header=None, skiprows=2, low_memory=False)
probes = body[[1, 2]].set_axis(["orf", "symbol"], axis=1)
unique = ~probes.orf.duplicated(keep=False)  # 12 ORFs have two probes: dropped
symbol = dict(zip(probes.orf, probes.symbol))
orf_of = {**{s.upper(): o for o, s in symbol.items()}, **{o.upper(): o for o in symbol}}


def values(kind):
    """One data type of the mutant file as an (experiment x ORF) frame, unique ORFs only."""
    cols = head.columns[head.iloc[1] == kind]
    frame = body.loc[unique, cols].T.set_axis(body.loc[unique, 1], axis=1)
    frame.index = head.iloc[0, cols]
    return frame


M, P = values("M"), values("p_value")

# 1. deletions in the standard background, deleted gene on the array, deletion visible
pairs = []  # (deleted ORF, experiment)
for exp in M.index:
    name = exp.split(" vs")[0]
    orf = orf_of.get(name.split("-del")[0].upper())
    if not name.startswith("wt") and "matA" not in name and orf in M.columns:
        pairs.append((orf, exp))
once = pd.Series([o for o, _ in pairs]).value_counts().eq(1)
mutants = {o: e for o, e in pairs if once[o] and M.loc[e, o] <= -1}
deleted, exps = list(mutants), list(mutants.values())
print(f"{len(deleted)} deletion mutants kept of {len(M) - 3}")

# 2. perturbation links among them; 3. the best-connected genes
effect = M.loc[exps, deleted].to_numpy()
link = (P.loc[exps, deleted].to_numpy() < 0.05) & (np.abs(effect) > np.log2(1.7))
np.fill_diagonal(link, False)
degree = pd.Series(link.sum(0) + link.sum(1), index=deleted)
keep = sorted(degree.index, key=lambda o: (-degree[o], o))[:GENES]
inside = [deleted.index(o) for o in keep]
print(f"links among the {len(deleted)}: {link.sum():,}; among the {GENES} kept: {link[np.ix_(inside, inside)].sum()}")

names = {o: (symbol[o] if isinstance(symbol[o], str) and symbol[o] != o else o) for o in keep}
obs = wt[keep + ["culture"]].assign(deleted="none")
mut = M.loc[[mutants[o] for o in keep], keep].assign(deleted=[names[o] for o in keep], culture="mutant")
out = pd.concat([obs, mut]).rename(columns=names)
out = out[["deleted", "culture", *sorted(names.values())]].round(4)
out.to_csv(pathlib.Path(__file__).parent / "yeast_deletions.csv", index=False)
print(f"{len(out)} rows ({len(obs)} wild-type cultures, {len(mut)} deletions) x {GENES} genes")
print(", ".join(sorted(names.values())))
