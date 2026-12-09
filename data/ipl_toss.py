"""Toss statistics for the IPL from Cricsheet match data (ipl_csv2.zip).

Usage: python -I data/ipl_toss.py /path/to/ipl_csv2.zip
Data: https://cricsheet.org/downloads/ (ODC-By licence).
Writes ipl_matches.csv (one row per match with an outright winner) next to this script.
Ties (decided by a super over) and no-results are left out; D/L results are kept.
The season column keeps Cricsheet's labels, e.g. 2007/08 for the 2008 season.
"""
import csv
import pathlib
import sys
import zipfile
from collections import Counter

def info(lines):
    d = {}
    for ln in lines:
        parts = ln.strip().split(",", 2)
        if len(parts) == 3 and parts[0] == "info":
            d.setdefault(parts[1], []).append(parts[2].strip('"'))
    return d

zf = zipfile.ZipFile(sys.argv[1])
rows = []
for name in zf.namelist():
    if not name.endswith("_info.csv"):
        continue
    d = info(zf.read(name).decode("utf-8").splitlines())
    if "winner" not in d or "toss_winner" not in d:
        continue  # no result, or a tie decided by a super over
    teams = d["team"]
    toss, decision, winner = d["toss_winner"][0], d["toss_decision"][0], d["winner"][0]
    bat_first = toss if decision == "bat" else [t for t in teams if t != toss][0]
    season = d.get("season", ["?"])[0]
    rows.append((season, toss == winner, decision, bat_first == winner))

with open(pathlib.Path(__file__).parent / "ipl_matches.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["season", "decision", "won"])  # won: did the toss winner win?
    for season, toss_won, decision, _ in sorted(rows):
        w.writerow([season, decision, int(toss_won)])

n = len(rows)
toss_wins = sum(r[1] for r in rows)
dec = Counter(r[2] for r in rows)
bf_wins = sum(r[3] for r in rows)
print(f"matches with an outright winner: {n}")
print(f"toss winner won: {toss_wins} ({toss_wins / n:.1%})")
print(f"toss decision: field {dec['field']} ({dec['field'] / n:.1%}), bat {dec['bat']} ({dec['bat'] / n:.1%})")
print(f"team batting first won: {bf_wins} ({bf_wins / n:.1%})")
seasons = sorted({r[0] for r in rows})
print("seasons:", seasons[0], "to", seasons[-1])
for s in seasons:
    sub = [r for r in rows if r[0] == s]
    f = sum(r[2] == "field" for r in sub)
    print(f"  {s}: n={len(sub):3d} field-first {f / len(sub):.0%}  toss-winner won {sum(r[1] for r in sub) / len(sub):.0%}")
