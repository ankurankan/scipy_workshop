"""Congenital anomalies by maternal smoking and low birth weight, US births 1991.

Data: the same NCHS linked birth/infant death file as birthweight_1991.py
(1991 birth cohort, denominator-plus file as distributed by NBER:
https://data.nber.org/lbid/1991/linkco1991us_den.csv.zip).
The birth certificate has 22 check boxes for specific congenital anomalies
(anen = anencephalus ... downs = Down's syndrome, othercon = other), each coded
1 = present, 2 = absent, 9 = not stated. `defect` = 1 if any box is ticked.
Births with smoking, weight or any anomaly box not stated are dropped.
(`congan` is not used: it marks the reporting areas whose certificates carry the
anomaly items, 1 for 92% of births, not whether the baby had an anomaly.
Note `renal` is the mother's renal disease; the anomaly is `renalage`.)
`died` = 1 if the birth is linked to an infant death record, i.e. `aged` (age at
death) is present: death before the first birthday, as in birthweight_1991.py.

Usage: python3 birth_defects_1991.py <linkco1991us_den.csv.zip>
Writes birth_defects_1991.csv (counts by smoker x low_weight x defect x died) next to this script.
"""
import pathlib
import sys
import zipfile

import pandas as pd

ANOMALIES = ["anen", "spina", "hydro", "microce", "nervous", "heart", "circul", "rectal",
             "tracheo", "omphalo", "gastro", "genital", "renalage", "urogen", "cleftlp",
             "adactyly", "clubfoot", "hernia", "musculo", "downs", "chromo", "othercon"]

with zipfile.ZipFile(sys.argv[1]) as zf, zf.open(zf.namelist()[0]) as fh:
    d = pd.read_csv(fh, usecols=["aged", "dbirwt", "tobacco"] + ANOMALIES, dtype="float32")
d = d[d.tobacco.isin([1, 2]) & (d.dbirwt < 9999) & (d[ANOMALIES] != 9).all(axis=1)]
t = pd.DataFrame({
    "smoker": (d.tobacco == 1).astype(int),
    "low_weight": (d.dbirwt < 2500).astype(int),
    "defect": (d[ANOMALIES] == 1).any(axis=1).astype(int),
    "died": d.aged.notna().astype(int),
}).value_counts().rename("n").reset_index().sort_values(["low_weight", "smoker", "defect", "died"])
print(f"births with smoking, weight and anomalies recorded: {t.n.sum():,}")
t.to_csv(pathlib.Path(__file__).parent / "birth_defects_1991.csv", index=False)


def per_1000(rows):
    return 1000 * rows.n[rows.defect == 1].sum() / rows.n.sum()


for label, rows in [("all babies", t), ("low weight", t[t.low_weight == 1]),
                    ("normal weight", t[t.low_weight == 0])]:
    non, smk = per_1000(rows[rows.smoker == 0]), per_1000(rows[rows.smoker == 1])
    print(f"{label:14s} defects per 1000: non-smokers {non:.1f}, smokers {smk:.1f}, "
          f"ratio {smk / non:.2f}")

low = t[t.low_weight == 1]
print("low-weight deaths per 1000 by smoker x defect:\n",
      low.groupby(["smoker", "defect"]).apply(lambda g: 1000 * g.n[g.died == 1].sum() / g.n.sum(),
                                               include_groups=False).round(1).to_string())
