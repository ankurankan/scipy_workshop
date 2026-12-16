"""Correlations among the 11 signalling molecules of Sachs et al. (Science 2005)
in the unperturbed condition (CD3/CD28 stimulation only, 853 cells).

Data: real/sachs/data/sachs.2005.continuous.discrete.experimental.mixed.maximum.2.txt
and real/sachs/ground.truth/sachs.2005.ground.truth.graph.txt from the pgmpy
example datasets (https://huggingface.co/datasets/pgmpy/example_datasets),
also available as pgmpy.datasets.load_dataset("sachs_mixed").
Values are ln(x + 10) of the measured intensities; the last nine columns flag the reagents.

Usage: python3 sachs_correlations.py <data.txt> <ground.truth.graph.txt>
"""
import itertools
import re
import sys

import pandas as pd

d = pd.read_csv(sys.argv[1], sep="\t")
V = ["raf", "mek", "plc", "pip2", "pip3", "erk", "akt", "pka", "pkc", "p38", "jnk"]
I = ["icam2", "aktinhib", "g0076", "psitect", "u0126", "ly", "pma", "b2camp"]
base = d[(d.cd3_cd28 == 1) & (d[I].sum(axis=1) == 0)]
C = base[V].corr()
edges = {frozenset(re.findall(r"\w+", l)) for l in open(sys.argv[2]) if "->" in l}

print(f"unperturbed cells: {len(base)}; known edges: {len(edges)}")
for a, b in [("erk", "akt"), ("pka", "akt"), ("pka", "erk"), ("mek", "erk"), ("raf", "mek")]:
    print(f"r({a}, {b}) = {C.loc[a, b]:.2f}")
pairs = list(itertools.combinations(V, 2))
strong = [p for p in pairs if abs(C.loc[p]) >= 0.2]
print(f"pairs with |r| >= 0.2: {len(strong)} of {len(pairs)}; "
      f"known edges with |r| < 0.2: {sum(abs(C.loc[tuple(e)]) < 0.2 for e in edges)} of {len(edges)}")
