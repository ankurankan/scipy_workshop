"""Synthetic data for the collider (Berkson) slide.

Food quality and location quality are drawn independently; a restaurant
survives if food + location > 1.1. Among all restaurants r ~ 0, among
survivors r < 0. Writes restaurants_survived.dat and restaurants_closed.dat.
"""
import random
import statistics as st
from pathlib import Path

SEED, N, THRESHOLD = 129, 80, 1.1

random.seed(SEED)
pts = [(round(random.uniform(0.04, 0.96), 2), round(random.uniform(0.04, 0.96), 2))
       for _ in range(N)]
survived = [p for p in pts if p[0] + p[1] > THRESHOLD]
closed = [p for p in pts if p[0] + p[1] <= THRESHOLD]

out = Path(__file__).parent
for name, rows in [("survived", survived), ("closed", closed)]:
    lines = ["food location"] + [f"{x} {y}" for x, y in rows]
    (out / f"restaurants_{name}.dat").write_text("\n".join(lines) + "\n")

xs, ys = zip(*survived)
b = st.covariance(xs, ys) / st.variance(xs)
a = st.mean(ys) - b * st.mean(xs)
print(f"all: n={len(pts)} r={st.correlation(*zip(*pts)):.2f}")
print(f"survived: n={len(survived)} r={st.correlation(xs, ys):.2f}")
print(f"fit (survived): location = {a:.3f} + {b:.3f} * food, food in [{min(xs)}, {max(xs)}]")
