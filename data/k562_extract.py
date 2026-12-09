"""Compact knockout dataset for the hands-on notebooks (19 genes, 15,204 cells).

Data: causalbench_k562.tsv.gz from the pgmpy example datasets
(https://huggingface.co/datasets/pgmpy/example_datasets, causalbench/), built by
CausalBench (Chevalley et al., Communications Biology 2025) from the K562
essential-gene Perturb-seq screen of Replogle et al. (Cell 2022). Values are
log1p of normalized counts. pgmpy >= 1.2 loads the full file with
pgmpy.datasets.load_dataset("causalbench_k562"); pgmpy 1.1.2 cannot, hence
this extract.

Genes: two modules chosen to contrast what discovery can and cannot do.
  - 9 G2/M cell-cycle genes (Tirosh et al., Science 2016; the TPX2/NUF2 pair of
    the deck's section 2). Correlated through the cell-cycle phase; knocking
    one down moves most of the others little (TPX2 knockdown lowers RANGAP1
    by 38%).
  - 10 ribosomal-protein genes (5 small-subunit RPS, 5 large-subunit RPL).
    Knocking down an RPS gene lowers almost every RP gene; RPL knockdowns
    lower fewer of them.
Rows: all unperturbed (non-targeting) control cells, plus the cells in which
one of the 19 genes was knocked down. `knockdown` is that gene's symbol or
"none".

Usage: python3 k562_extract.py <causalbench_k562.tsv.gz>
Writes k562_genes.csv next to this script.
"""
import pathlib
import sys

import pandas as pd

GENES = {  # symbol -> Ensembl ID (columns and intervention labels of the source file)
    # G2/M module
    "TPX2": "ENSG00000088325", "NUF2": "ENSG00000143228", "CDK1": "ENSG00000170312",
    "NDC80": "ENSG00000080986", "SMC4": "ENSG00000113810", "TTK": "ENSG00000112742",
    "RANGAP1": "ENSG00000100401", "CKAP5": "ENSG00000175216", "CENPE": "ENSG00000138778",
    # ribosomal proteins, small subunit
    "RPS3": "ENSG00000149273", "RPS6": "ENSG00000137154", "RPS9": "ENSG00000170889",
    "RPS12": "ENSG00000112306", "RPS19": "ENSG00000105372",
    # ribosomal proteins, large subunit
    "RPL5": "ENSG00000122406", "RPL6": "ENSG00000089009", "RPL11": "ENSG00000142676",
    "RPL23": "ENSG00000125691", "RPL31": "ENSG00000071082",
}
SYMBOL = {e: s for s, e in GENES.items()}

df = pd.read_csv(sys.argv[1], sep="\t", usecols=["intervention", *GENES.values()],
                 dtype={"intervention": str})
keep = df.intervention.isin(["non-targeting", *GENES.values()])
df = df[keep].rename(columns=SYMBOL)
df.insert(0, "knockdown", df.pop("intervention").map(SYMBOL).fillna("none"))
df = df[["knockdown", *GENES]].round(3)
df.to_csv(pathlib.Path(__file__).parent / "k562_genes.csv", index=False)
print(f"{len(df):,} cells: {(df.knockdown == 'none').sum():,} control, "
      f"{(df.knockdown != 'none').sum():,} knockdown cells of {df.knockdown.nunique() - 1} genes")
print(df.knockdown.value_counts().to_string())
