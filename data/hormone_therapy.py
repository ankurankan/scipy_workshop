"""Hormone therapy and death within 15 years: US women aged 50-79, NHANES 1999-2002.

Data: the National Health and Nutrition Examination Survey (NHANES), cycles
1999-2000 and 2001-2002 (public-use files, https://wwwn.cdc.gov/nchs/nhanes/),
linked by NCHS to the National Death Index: public-use Linked Mortality Files,
deaths to 31 December 2019
(https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/).
NHANES is a survey of the US population: an interview at home, then an
examination; nobody assigned the hormones, so these are observational data.

Put these 18 files in one folder (suffix "" = 1999-2000, "_B" = 2001-2002):
  https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/1999/DataFiles/<F>.XPT
  https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2001/DataFiles/<F>_B.XPT
      for <F> in DEMO, RHQ, MCQ, BPQ, DIQ, HUQ, SMQ, BMX
  NHANES_1999_2000_MORT_2019_PUBLIC.dat, NHANES_2001_2002_MORT_2019_PUBLIC.dat (FTP above)

Codes (questionnaires: 1 = yes, 2 = no, 7/9 = refused/don't know):
  DEMO  RIAGENDR 2 = female; RIDAGEYR age; DMDEDUC2 education (4 = some college,
        5 = graduate); INDFMPIR family income / poverty line; RIDRETH1 3 = non-Hispanic white
  RHQ   RHQ540 ever used female hormones (not for birth control); "taking now":
        estrogen pills RHQ558, progestin pills RHQ566, estrogen/progestin pills RHQ574,
        estrogen patches RHQ584, estrogen/progestin patches RHQ600; total time on each
        RHQ560Q/U, RHQ568Q/U, RHQ576Q/U, RHQ586Q/U, RHQ602Q/U (U: 1 = months, 2 = years)
  MCQ   ever told: MCQ160C coronary heart disease, MCQ160D angina, MCQ160E heart attack,
        MCQ160F stroke
  BPQ020 high blood pressure; DIQ010 diabetes (3 = borderline, counted as no);
  HUQ010 general health (4 = fair, 5 = poor); SMQ040 smokes now (1 = every day,
  2 = some days; not asked of never-smokers); BMXBMI body-mass index (examination)
  Mortality file (fixed width): SEQN 1-6, ELIGSTAT 15 (1 = eligible for linkage),
  MORTSTAT 16, UCOD_LEADING 17-19 (1 = diseases of the heart, ICD-10 I00-I09, I11,
  I13, I20-I51; 2 = cancer; 5 = stroke), PERMTH_INT 43-45 (months from interview
  to death or to 31 Dec 2019)

Kept: women aged 50-79 at the interview, eligible for linkage, who take hormones
now (any of the five forms) or never took them (past users are left out), with
no history of heart disease, angina, heart attack or stroke, and every
covariate recorded. Unweighted: the rows are the sample, not the US population.

Usage: python3 -I hormone_therapy.py <folder with the 18 files>
Writes hormone_therapy.csv (one row per woman) next to this script.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

FOLDER = pathlib.Path(sys.argv[1])
CURRENT = {"RHQ558": "RHQ560", "RHQ566": "RHQ568", "RHQ574": "RHQ576",
           "RHQ584": "RHQ586", "RHQ600": "RHQ602"}  # taking now -> time taken
CAUSES = {1: "heart", 2: "cancer", 5: "stroke"}


def xpt(name):
    return pd.read_sas(FOLDER / f"{name}.XPT", format="xport", encoding="infer").set_index("SEQN")


def cycle(suffix, years):
    demo, rhq, mcq = xpt(f"DEMO{suffix}"), xpt(f"RHQ{suffix}"), xpt(f"MCQ{suffix}")
    taking = rhq[list(CURRENT)].eq(1)
    years_on = pd.concat([  # time on each form taken now, in years
        rhq[q + "Q"].where((rhq[q + "Q"] < 77) & taking[k])
        / rhq[q + "U"].map({1: 12, 2: 1}) for k, q in CURRENT.items()], axis=1).max(axis=1)
    history = mcq[["MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]]
    mort = pd.read_fwf(FOLDER / f"NHANES_{years.replace('-', '_')}_MORT_2019_PUBLIC.dat",
                       colspecs=[(0, 6), (14, 15), (15, 16), (16, 19), (42, 45)],
                       names=["SEQN", "elig", "mortstat", "ucod", "months"],
                       na_values=["."]).set_index("SEQN")
    d = pd.DataFrame({
        "cycle": years, "female": demo.RIAGENDR == 2, "age": demo.RIDAGEYR,
        "current": taking.any(axis=1), "never": rhq.RHQ540 == 2,
        "years_on_hormones": years_on.round(1), "progestin": taking[["RHQ566", "RHQ574", "RHQ600"]].any(axis=1),
        "history_known": history.isin([1, 2]).all(axis=1), "history": history.eq(1).any(axis=1),
        "educ": demo.DMDEDUC2, "pir": demo.INDFMPIR, "race": demo.RIDRETH1,
        "smq040": xpt(f"SMQ{suffix}").SMQ040, "health": xpt(f"HUQ{suffix}").HUQ010,
        "bp": xpt(f"BPQ{suffix}").BPQ020, "dm": xpt(f"DIQ{suffix}").DIQ010, "bmi": xpt(f"BMX{suffix}").BMXBMI,
    }).join(mort)
    flags = ["female", "current", "never", "progestin", "history_known", "history"]
    d[flags] = d[flags].fillna(False).astype(bool)  # people without a questionnaire record
    return d


d = pd.concat([cycle("", "1999-2000"), cycle("_B", "2001-2002")])
print(f"NHANES 1999-2002 participants: {len(d):,}")
d = d[d.female & d.age.between(50, 79) & (d.elig == 1)]
print(f"women aged 50-79, eligible for linkage: {len(d):,}")
d = d[(d.current | d.never) & d.history_known & ~d.history]
print(f"current or never users, no heart disease or stroke: {len(d):,}")
d = d[d.educ.between(1, 5) & d.pir.notna() & d.health.between(1, 5) & d.bp.isin([1, 2])
      & d.dm.isin([1, 2, 3]) & d.bmi.notna() & d.months.notna()]
print(f"every covariate recorded: {len(d):,}")

t = pd.DataFrame({
    "cycle": d.cycle, "age": d.age.astype(int), "hormones": d.current.astype(int),
    "years_on_hormones": d.years_on_hormones.where(d.current),
    "progestin": d.progestin.astype(int).where(d.current).astype("Int64"),
    "college": (d.educ >= 4).astype(int), "low_income": (d.pir < 2).astype(int),
    "white": (d.race == 3).astype(int), "smoker": d.smq040.isin([1, 2]).astype(int),
    "obese": (d.bmi >= 30).astype(int), "diabetes": (d.dm == 1).astype(int),
    "high_bp": (d.bp == 1).astype(int), "fair_poor_health": (d.health >= 4).astype(int),
    "months": d.months.astype(int),
    "cause": np.where(d.mortstat == 1, d.ucod.map(CAUSES).fillna("other"), "alive"),
})
t.to_csv(pathlib.Path(__file__).parent / "hormone_therapy.csv", index=False,
         float_format="%.1f", lineterminator="\n")

print(f"\nwomen: {len(t):,}, current users {t.hormones.sum()}, never users {(t.hormones == 0).sum()}")
within15 = t.months <= 180
for name, died in [("heart disease", t.cause.eq("heart")), ("any other cause", ~t.cause.isin(["alive", "heart"])),
                   ("any cause", t.cause.ne("alive"))]:
    risk = (died & within15).groupby(t.hormones).mean()
    n = (died & within15).groupby(t.hormones).sum()
    print(f"died of {name} within 15 years: users {n[1]}/{t.hormones.sum()} ({risk[1]:.1%}), "
          f"never {n[0]}/{(t.hormones == 0).sum()} ({risk[0]:.1%}), RR {risk[1] / risk[0]:.2f}")
print(f"years on hormones (users): median {t.years_on_hormones.median():.1f}; "
      f"taking a progestin: {t.progestin.mean():.1%}; min follow-up of survivors "
      f"{t.months[t.cause == 'alive'].min()} months")
