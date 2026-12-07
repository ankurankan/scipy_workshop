"""Cross-city association between police and crime, Levitt (1997) data.

Usage: python -I data/police_crime.py /path/to/crime2.dta
Data: McCrary's replication archive of Levitt (AER 1997),
https://eml.berkeley.edu/replications/mccrary/ (zip/data/crime2.dta).
59 large US cities, city-years 1969-1992; the paper uses 1971-1992.
Writes police_crime.dat: per-city averages over 1971-1992 of sworn officers
and violent crimes (murder + rape + robbery + assault), per 100,000 residents.
"""
import sys
from pathlib import Path
import pandas as pd

df = pd.read_stata(sys.argv[1])
df = df[(df["year"] >= 71) & (df["year"] <= 92)] if df["year"].max() < 100 else df[(df["year"] >= 1971) & (df["year"] <= 1992)]
df = df.dropna(subset=["sworn", "citypop", "murder", "rape", "robbery", "assault"])
df = df[df["citypop"] > 0]
df["police_pc"] = df["sworn"] / df["citypop"] * 1e5
df["violent_pc"] = (df["murder"] + df["rape"] + df["robbery"] + df["assault"]) / df["citypop"] * 1e5
city = df.groupby("name")[["police_pc", "violent_pc"]].mean()
r = city["police_pc"].corr(city["violent_pc"])
print(f"years {int(df['year'].min())}-{int(df['year'].max())}, cities {len(city)}, city-years {len(df)}")
print(f"cross-city r(police per 100k, violent crime per 100k) = {r:.2f}")
r_pool = df["police_pc"].corr(df["violent_pc"])
print(f"pooled city-year r = {r_pool:.2f}")
out = Path(__file__).parent / "police_crime.dat"
city.round(1).reset_index().assign(name=lambda d: d["name"].str.replace(" ", "_")) \
    .to_csv(out, sep=" ", index=False, header=["city", "police", "violent"])
print("wrote", out)
