"""Seeing vs. doing in the CausalBench K562 Perturb-seq data.

Data: causalbench_k562.tsv.gz from the pgmpy example datasets
(https://huggingface.co/datasets/pgmpy/example_datasets, causalbench/),
also available as pgmpy.datasets.load_dataset("causalbench_k562").
CausalBench (Chevalley et al., Communications Biology 2025) built it from the
K562 essential-gene Perturb-seq screen of Replogle et al. (Cell 2022).
Values are log1p of normalized counts; one column per gene (Ensembl IDs) and
an `intervention` column: the knocked-down gene, "non-targeting" (control
cells) or "excluded".

Usage: python3 k562_knockouts.py <causalbench_k562.tsv.gz>
Writes k562_seedo.dat, k562_direction.dat and k562_tpx2_nuf2.csv (normalized
counts of TPX2 and NUF2 in control, TPX2-knockdown and NUF2-knockdown cells)
next to this script.
"""
import math
import pathlib
import sys

import numpy as np
import pandas as pd

ENS = {
    "TPX2": "ENSG00000088325", "NUF2": "ENSG00000143228",
    "RPS6": "ENSG00000137154", "RPL5": "ENSG00000122406",
}
# G2/M and S-phase marker genes (Tirosh et al., Science 2016) present in the data
G2M = {"CDK1": "ENSG00000170312", "NDC80": "ENSG00000080986", "SMC4": "ENSG00000113810",
       "TTK": "ENSG00000112742", "RANGAP1": "ENSG00000100401", "CKAP5": "ENSG00000175216",
       "CENPE": "ENSG00000138778", "TPX2": ENS["TPX2"], "NUF2": ENS["NUF2"]}
SPH = {"MCM2": "ENSG00000073111", "GINS2": "ENSG00000131153", "PRIM1": "ENSG00000198056",
       "RPA2": "ENSG00000117748", "RAD51": "ENSG00000051180", "CDC6": "ENSG00000094804",
       "CASP8AP2": "ENSG00000118412", "POLA1": "ENSG00000101868"}

df = pd.read_csv(sys.argv[1], sep="\t", dtype={"intervention": str}, low_memory=False)
lab = df.pop("intervention").to_numpy()
genes = list(df.columns)
X = df.to_numpy(np.float32)
del df
ctrl = X[lab == "non-targeting"]
print(f"genes {len(genes)}, control cells {len(ctrl)}, "
      f"knockdown cells {(~np.isin(lab, ['non-targeting', 'excluded'])).sum()}")


def col(data, g):
    return data[:, genes.index(g)]


def doing(kd, target):
    """% change of target's mean normalized expression when kd is knocked down,
    and a Welch t statistic on the log scale."""
    kdc = X[lab == ENS.get(kd, kd)]
    a, b = col(kdc, ENS.get(target, target)), col(ctrl, ENS.get(target, target))
    pct = 100 * (np.expm1(a).mean() / np.expm1(b).mean() - 1)
    t = (a.mean() - b.mean()) / math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return pct, t, len(kdc)


def seeing(a, b):
    """% difference in b's mean expression between control cells with a = 0 and all control cells."""
    zero = col(ctrl, ENS[a]) == 0
    eb = np.expm1(col(ctrl, ENS[b]))
    return 100 * (eb[zero].mean() / eb.mean() - 1), zero.mean()


def r(a, b):
    return np.corrcoef(col(ctrl, ENS[a]), col(ctrl, ENS[b]))[0, 1]


out = pathlib.Path(__file__).parent
# --- hidden common cause: TPX2 and NUF2 ---------------------------------------
print(f"r(TPX2, NUF2) in control cells = {r('TPX2', 'NUF2'):.2f}")
rows = []
for a, b in [("TPX2", "NUF2"), ("NUF2", "TPX2")]:
    s, frac = seeing(a, b)
    d, t, n = doing(a, b)
    self_kd = doing(a, a)[0]
    print(f"{a}->{b}: seeing {s:+.0f}% ({100 * frac:.0f}% of control cells have {a}=0); "
          f"doing {d:+.0f}% (t={t:.1f}, {n} cells, {a} itself {self_kd:+.0f}%)")
    rows.append((f"{a}_{b}", round(s), round(d)))
pd.DataFrame(rows, columns=["pair", "seeing", "doing"]).to_csv(
    out / "k562_seedo.dat", sep=" ", index=False)

# is TPX2 = 0 a cell-cycle state? other G2/M genes vs S-phase vs everything else
zero = col(ctrl, ENS["TPX2"]) == 0
rel = 100 * (np.expm1(ctrl[zero]).mean(0) / np.expm1(ctrl).mean(0) - 1)
cc = set(G2M.values()) | set(SPH.values())
print("cells with TPX2 = 0: other G2/M genes",
      {g: round(float(rel[genes.index(e)])) for g, e in G2M.items() if g != "TPX2"})
print("                     S-phase genes", {g: round(float(rel[genes.index(e)])) for g, e in SPH.items()})
print(f"                     median of other genes {np.median([rel[i] for i, g in enumerate(genes) if g not in cc]):+.0f}%")

cells = []
for name, label in [("none", "non-targeting"), ("TPX2", ENS["TPX2"]), ("NUF2", ENS["NUF2"])]:
    sub = X[lab == label]
    cells.append(pd.DataFrame({"knockdown": name,
                               "TPX2": np.expm1(col(sub, ENS["TPX2"])).round(3),
                               "NUF2": np.expm1(col(sub, ENS["NUF2"])).round(3)}))
pd.concat(cells).to_csv(out / "k562_tpx2_nuf2.csv", index=False)

# --- direction: RPS6 and RPL5 -----------------------------------------------
print(f"r(RPS6, RPL5) in control cells = {r('RPS6', 'RPL5'):.2f}")
rows = []
for a, b in [("RPS6", "RPL5"), ("RPL5", "RPS6")]:
    d, t, n = doing(a, b)
    print(f"knock down {a}: {b} {d:+.0f}% (t={t:.1f}, {n} cells, {a} itself {doing(a, a)[0]:+.0f}%)")
    rows.append((f"{a}_{b}", round(d)))
pd.DataFrame(rows, columns=["pair", "doing"]).to_csv(out / "k562_direction.dat", sep=" ", index=False)
