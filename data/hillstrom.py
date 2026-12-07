"""Hillstrom email experiment (MineThatData E-Mail Analytics and Data Mining Challenge, 2008).

Data: Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv
from http://www.minethatdata.com (K. Hillstrom's blog post "The MineThatData
E-Mail Analytics and Data Mining Challenge", March 2008).
64,000 customers who bought in the last twelve months were randomly assigned
(one third each) to a men's merchandise email, a women's merchandise email, or
no email, and followed for two weeks: visit (website visit), conversion
(purchase), spend (dollars). Pre-treatment covariates: recency (months since
last purchase), history (dollars spent last year; history_segment is its bin),
mens/womens (bought men's/women's merchandise last year), zip_code, newbie (new
customer in the last twelve months), channel (purchase channels last year).
Values are unchanged (including the original spelling "Surburban").

Usage: python3 hillstrom.py <downloaded csv>
Writes hillstrom.csv next to this script.
"""
import pathlib
import sys

import pandas as pd

d = pd.read_csv(sys.argv[1])
assert len(d) == 64_000 and list(d.columns) == [
    "recency", "history_segment", "history", "mens", "womens", "zip_code", "newbie",
    "channel", "segment", "visit", "conversion", "spend"], d.columns
d.to_csv(pathlib.Path(__file__).parent / "hillstrom.csv", index=False)
print(d.groupby("segment")[["visit", "conversion", "spend"]].mean().round(4).to_string())
d["email"] = (d.segment != "No E-Mail").astype(int)
rates = d.groupby("email")[["visit", "conversion"]].mean()
print(f"any email vs none: visit {rates.visit[1]:.1%} vs {rates.visit[0]:.1%}, "
      f"conversion {rates.conversion[1]:.2%} vs {rates.conversion[0]:.2%}")
