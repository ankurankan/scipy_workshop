"""Twenty-year deaths by smoking and age group, Whickham survey (Simpson's paradox).

Data: 1,314 women, current or never smokers, from a one-in-six survey of the
electoral roll of Whickham, near Newcastle upon Tyne, in 1972-74, followed up
twenty years later (Appleton, French and Vanderpump, The American Statistician
50:340, 1996). The counts below are the paper's table by smoking, outcome and
seven age bands, as transcribed in the R packages faraway (`femsmoke`) and
SMPracticals (`smoking`; Davison, Statistical Models, 2003), which agree cell
for cell. (mosaicData's `Whickham` has one row per woman, but its ages were
"synthesized from the summary description tables" and put three smokers on the
wrong side of 65, so it is not used.) The 64/65 split falls on a band boundary,
so the two age groups are exact.

Usage: python3 -I whickham.py
Writes whickham.csv (counts by smoker x age group x died) next to this script.
"""
import pathlib

import pandas as pd

# age band: (smokers dead, smokers alive, non-smokers dead, non-smokers alive)
TABLE = {
    "18-24": (2, 53, 1, 61),
    "25-34": (3, 121, 5, 152),
    "35-44": (14, 95, 7, 114),
    "45-54": (27, 103, 12, 66),
    "55-64": (51, 64, 40, 81),
    "65-74": (29, 7, 101, 28),
    "75+": (13, 0, 64, 0),
}

rows = []
for band, (s_dead, s_alive, n_dead, n_alive) in TABLE.items():
    age = "65+" if band in ("65-74", "75+") else "18-64"
    rows += [(1, age, 1, s_dead), (1, age, 0, s_alive), (0, age, 1, n_dead), (0, age, 0, n_alive)]
t = (pd.DataFrame(rows, columns=["smoker", "age", "died", "n"])
     .groupby(["smoker", "age", "died"], as_index=False).n.sum()
     .sort_values(["age", "smoker", "died"]))
print(f"women: {t.n.sum():,}")
t.to_csv(pathlib.Path(__file__).parent / "whickham.csv", index=False)


def death_rate(g):
    return g.n[g.died == 1].sum() / g.n.sum()


print("died within 20 years, all women:", t.groupby("smoker").apply(death_rate).round(3).to_dict())
print(t.groupby(["age", "smoker"]).apply(death_rate).unstack().round(3).to_string())
print("share smoking by age group:",
      t.groupby("age").apply(lambda g: g.n[g.smoker == 1].sum() / g.n.sum()).round(3).to_dict())
