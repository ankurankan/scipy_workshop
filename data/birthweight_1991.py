"""Infant deaths by maternal smoking and low birth weight, US births 1991.

Data: NCHS linked birth/infant death file, 1991 birth cohort, denominator-plus
file as distributed by NBER: https://data.nber.org/lbid/1991/linkco1991us_den.csv.zip
(4,115,494 births; linked infant deaths carry an age at death, `aged`).
Codes: tobacco 1 = smoked during pregnancy, 2 = did not, 9 = not stated (several
states did not record it); dbirwt in grams, 9999 = not stated.
Hernandez-Diaz, Schisterman and Hernan (AJE 2006) describe the paradox in 1991 US
births (LBW relative rate 0.79; this extract gives 0.80).

Usage: python3 birthweight_1991.py <linkco1991us_den.csv.zip>
Writes birthweight_1991.csv (counts by smoker x low_weight x died) next to this script.
"""
import pathlib
import sys
import zipfile

import pandas as pd

with zipfile.ZipFile(sys.argv[1]) as zf, zf.open(zf.namelist()[0]) as fh:
    d = pd.read_csv(fh, usecols=["aged", "dbirwt", "tobacco"], dtype="float32")
print(f"births: {len(d):,}, linked infant deaths: {d.aged.notna().sum():,}")
d = d[d.tobacco.isin([1, 2]) & (d.dbirwt < 9999)]
t = pd.DataFrame({
    "smoker": (d.tobacco == 1).astype(int),
    "low_weight": (d.dbirwt < 2500).astype(int),
    "died": d.aged.notna().astype(int),
}).value_counts().rename("n").reset_index().sort_values(["low_weight", "smoker", "died"])
print(f"births with smoking and weight recorded: {t.n.sum():,}")
t.to_csv(pathlib.Path(__file__).parent / "birthweight_1991.csv", index=False)

rate = t.groupby(["low_weight", "smoker"]).apply(lambda g: 1000 * g.n[g.died == 1].sum() / g.n.sum())
print("deaths per 1000:\n", rate.round(1).to_string())
all_rate = t.groupby("smoker").apply(lambda g: g.n[g.died == 1].sum() / g.n.sum())
print(f"RR all babies {all_rate[1] / all_rate[0]:.2f}; RR low-weight {rate[1, 1] / rate[1, 0]:.2f}; "
      f"RR normal weight {rate[0, 1] / rate[0, 0]:.2f}")
