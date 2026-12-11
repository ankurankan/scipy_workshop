"""SIMULATED chest X-ray features at three hospitals (appendix notebook 09).

Nothing in pneumonia_sim.csv is a measurement of a real X-ray. It is a toy
version of the setting of Zech et al. (PLOS Med. 2018), in which a pneumonia
model trained on X-rays pooled from the NIH Clinical Center (NIH) and Mount
Sinai (MSH) scored AUC 0.931 on held-out X-rays from both, 0.815 at Indiana
University (IU), and only 0.733 (NIH) and 0.805 (MSH) within each training
hospital. The images, the CNN and Mount Sinai's data are out of reach, so each
X-ray is replaced by four numbers a model could read from it.

The simulation follows the causal graph Hospital -> Pneumonia,
Hospital -> site markers, Pneumonia -> lung findings, and nothing else:

- `pneumonia` (the label): exactly round(n x rate) cases per hospital, at the
  real rates of the public label files (NIH 1,431 / 112,120 images, IU 42 / 3,955
  reports; read from pneumonia_sites.csv) and the published Mount Sinai rate
  (14,515 / 42,396 X-rays, Zech et al. Table 1; the data are private).
- Lung findings, the same at every hospital (an assumption):
  `opacity`, a lung-opacity score, Normal(OPACITY_SHIFT x pneumonia, 1);
  `infiltration` (0/1), with NIH's real label rates by pneumonia status
  (42.3% and 17.4%, from pneumonia_sites.csv).
- Site markers, which depend on the hospital only (also an assumption):
  `token`, the style of the laterality token burned into the image, and
  `contrast`, the image processing; Normal(hospital mean, SD) with the
  means and SDs below.

Sizes: one third of each training hospital's frontal X-rays in Zech et al.
(112,120 NIH and 42,396 MSH) and all 3,807 of Indiana's. The free parameters
(OPACITY_SHIFT, the marker means and SDs) were set by hand so that the paper's
pattern appears: a model trained on NIH + MSH scores about 0.93 on pooled
held-out X-rays and about 0.78 within one hospital; ranking by the hospital's
pneumonia rate alone scores about 0.86 (paper: 0.861); the markers identify the
hospital of more than 99% of X-rays (paper: 99.95% NIH, 99.98% MSH).

Usage: python3 -I data/pneumonia_sim.py   (needs pneumonia_sites.csv; numpy, pandas)
Writes pneumonia_sim.csv next to this script (seed 2018).
"""
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).parent
SEED = 2018
SIZE = {"NIH": round(112120 / 3), "MSH": round(42396 / 3), "IU": 3807}
OPACITY_SHIFT = 1.0
TOKEN = {"NIH": -1.0, "MSH": 1.0, "IU": 0.0}, 0.3     # hospital means, SD
CONTRAST = {"NIH": -0.5, "MSH": 0.5, "IU": 1.5}, 0.4

sites = pd.read_csv(HERE / "pneumonia_sites.csv")
rate = {s: g.n[g.pneumonia == 1].sum() / g.n.sum() for s, g in sites.groupby("site")}
rate["MSH"] = 14515 / 42396  # published (Zech et al. 2018, Table 1)
nih = sites[sites.site == "NIH"].set_index(["pneumonia", "infiltration"]).n
infiltration = {p: nih[p, 1] / (nih[p, 0] + nih[p, 1]) for p in (0, 1)}

rng = np.random.default_rng(SEED)
parts = []
for site, n in SIZE.items():
    y = np.zeros(n, dtype=int)
    y[:round(n * rate[site])] = 1
    rng.shuffle(y)
    parts.append(pd.DataFrame({
        "site": site,
        "pneumonia": y,
        "opacity": rng.normal(OPACITY_SHIFT * y, 1.0).round(2),
        "infiltration": (rng.random(n) < np.where(y == 1, infiltration[1], infiltration[0])).astype(int),
        "token": rng.normal(TOKEN[0][site], TOKEN[1], n).round(2),
        "contrast": rng.normal(CONTRAST[0][site], CONTRAST[1], n).round(2),
    }))
sim = pd.concat(parts, ignore_index=True)
sim.to_csv(HERE / "pneumonia_sim.csv", index=False)

print(f"wrote {len(sim):,} simulated X-rays (seed {SEED})")
print(sim.groupby("site", sort=False).agg(xrays=("pneumonia", "size"), pneumonia=("pneumonia", "sum"),
                                          rate=("pneumonia", "mean")).round(4).to_string())
print("infiltration rate by pneumonia status:", sim.groupby("pneumonia").infiltration.mean().round(3).to_dict())
