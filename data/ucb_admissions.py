"""Graduate admissions at UC Berkeley, fall 1973, six largest departments.

Data: Bickel, Hammel and O'Connell, Science 187:398 (1975); the six largest
departments (A-F, 4,526 applicants) as tabulated in Freedman, Pisani and
Purves, Statistics, and shipped with R as `datasets::UCBAdmissions`. CSV from
Rdatasets: https://vincentarelbundock.github.io/Rdatasets/csv/datasets/UCBAdmissions.csv

Usage: python3 -I ucb_admissions.py <UCBAdmissions.csv>
Writes ucb_admissions.csv (counts by female x department x admitted) next to this script.
"""
import pathlib
import sys

import pandas as pd

d = pd.read_csv(sys.argv[1])
t = pd.DataFrame({
    "female": d.Gender.eq("Female").astype(int),
    "department": d.Dept,
    "admitted": d.Admit.eq("Admitted").astype(int),
    "n": d.Freq,
}).sort_values(["department", "female", "admitted"])
print(f"applicants: {t.n.sum():,}")
t.to_csv(pathlib.Path(__file__).parent / "ucb_admissions.csv", index=False)


def admit_rate(g):
    return g.n[g.admitted == 1].sum() / g.n.sum()


print("admitted, all departments:", t.groupby("female").apply(admit_rate).round(3).to_dict())
print(t.groupby(["department", "female"]).apply(admit_rate).unstack().round(3).to_string())
print("applicants:\n", t.groupby(["department", "female"]).n.sum().unstack().to_string())
