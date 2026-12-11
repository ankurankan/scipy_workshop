"""Pneumonia labels at two public chest X-ray collections (appendix notebook 09).

Zech et al. (PLOS Med. 2018) trained a pneumonia model on chest X-rays from the
NIH Clinical Center and Mount Sinai and tested it at Indiana University. The
Mount Sinai data are private and the images are out of scope here, but the label
files of the two public collections are small and open. This script counts, at
each of them, the X-rays labelled pneumonia and, as a lung finding, those
labelled infiltration (by pneumonia status).

Sources (downloaded 2026-12-11, no login):
- NIH ChestX-ray14 (Wang et al., CVPR 2017), `Data_Entry_2017_v2020.csv` from
  https://nihcc.app.box.com/v/ChestXray-NIHCC : one row per image (112,120
  frontal images of 30,805 patients), labels text-mined from the reports.
  Pneumonia = "Pneumonia" among the `Finding Labels`; infiltration =
  "Infiltration". Terms (README/FAQ): "The usage of the data set is
  unrestricted", with a link to the download site, an acknowledgement of the
  NIH Clinical Center and a citation of the CVPR 2017 paper.
- Indiana University chest X-ray collection (Demner-Fushman et al., JAMIA
  2016), `NLMCXR_reports.tgz` from https://openi.nlm.nih.gov/ (link
  https://openi.nlm.nih.gov/imgs/collections/NLMCXR_reports.tgz): one XML
  file per report (3,955 reports, 7,470 images, frontal and lateral), coded
  by curators with MeSH terms. Pneumonia = a `MeSH/major` term whose heading
  (before the first "/") is "Pneumonia"; infiltration = heading "Infiltrate".
  Counted per report, since the codes belong to the report. Licence: CC BY-NC-ND
  4.0 (stated in every XML file and on Open-i); only these counts are kept.

The two label sources use different vocabularies (NIH's text-mining rules
versus MeSH coding by curators), so the infiltration rates are not comparable
between the sites; that is one of the points the notebook makes.

Usage: python3 -I data/pneumonia_sites.py <Data_Entry_2017_v2020.csv> <NLMCXR_reports.tgz>
Writes pneumonia_sites.csv next to this script: one row per site x pneumonia x
infiltration with the number `n` of X-rays (NIH: images; IU: reports).
"""
import csv
import pathlib
import sys
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter

nih_csv, iu_tgz = sys.argv[1], sys.argv[2]
counts = Counter()

with open(nih_csv, newline="") as fh:
    for row in csv.DictReader(fh):
        labels = row["Finding Labels"].split("|")
        counts["NIH", "image", int("Pneumonia" in labels), int("Infiltration" in labels)] += 1

with tarfile.open(iu_tgz, "r:gz") as tf:  # read in memory; nothing is extracted
    for member in tf.getmembers():
        if not (member.isfile() and member.name.endswith(".xml")):
            continue
        root = ET.fromstring(tf.extractfile(member).read())
        headings = {(e.text or "").split("/")[0].strip().lower() for e in root.findall("MeSH/major")}
        counts["IU", "report", int("pneumonia" in headings), int("infiltrate" in headings)] += 1

out = pathlib.Path(__file__).parent / "pneumonia_sites.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["site", "unit", "pneumonia", "infiltration", "n"])
    for key in sorted(counts):
        w.writerow([*key, counts[key]])

for site in ["NIH", "IU"]:
    n = {k[2:]: v for k, v in counts.items() if k[0] == site}
    total, pneu = sum(n.values()), n[1, 0] + n[1, 1]
    print(f"{site}: {pneu:,} of {total:,} with pneumonia ({pneu / total:.2%}); infiltration in "
          f"{n[1, 1] / pneu:.1%} of those, {n[0, 1] / (total - pneu):.1%} of the others")
