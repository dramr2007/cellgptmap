"""Checks on simulated data: the controls and the baseline comparison must catch a model that only repeats the
average, and must credit a model that carries real cell-specific signal."""
import numpy as np, cellgemma_bridge as B

rng = np.random.default_rng(1)
G = [f"G{i}" for i in range(300)]

# 1. Fingerprint controls. Model A: random residuals (noise). Model B: residual fixed per (cell, drug) plus small noise.
def sim(signal):
    rows = []
    core = {(u, d): set(rng.choice([f"+G{i}" for i in range(150)] + [f"-G{i}" for i in range(150, 300)], 40, replace=False))
            for u in range(8) for d in range(4)}
    for (u, d), s in core.items():
        for rep in (0, 1):
            noise = set(rng.choice([f"+G{i}" for i in range(150)], 40, replace=False))
            keep = set(list(s)[: int(40 * signal)])
            rows.append(dict(unit=u, drug=d, rep=rep, signed=keep | set(list(noise)[: 40 - len(keep)])))
    return B.fingerprint_controls(rows, n_boot=500)
noise, real = sim(0.0), sim(0.8)
print("noise model:", noise["cell_signal"], noise["drug_signal"])
print("real model: ", real["cell_signal"], real["drug_signal"])
assert not noise["cell_signal"]["passes"] and not noise["drug_signal"]["passes"]
assert real["cell_signal"]["passes"] and real["drug_signal"]["passes"]

# 2. Ground truth vs mean shift. True delta = shared shift + perturbation-specific part.
shared = rng.normal(0, 1, 300); n = 60
spec = rng.normal(0, 1, (n, 300)); true = shared + spec + rng.normal(0, 0.5, (n, 300))
train = shared + rng.normal(0, 1, (200, 300))
ms = B.mean_shift_baseline(train)
good = shared + 0.7 * spec + rng.normal(0, 0.7, (n, 300))
copycat = ms + rng.normal(0, 0.05, (n, 300))
rg, rc = B.compare_to_baseline(good, ms, true, n_boot=500), B.compare_to_baseline(copycat, ms, true, n_boot=500)
print("good model:", rg["pearson_delta"], rg["top50_signed_precision"]["beats_baseline"])
print("copycat:   ", rc["pearson_delta"])
assert rg["pearson_delta"]["beats_baseline"] and rg["top50_signed_precision"]["beats_baseline"]
assert not rc["pearson_delta"]["beats_baseline"]

# 3. Parsing and ranking helpers.
v = B.signed_to_vector(B.parse_signed_ranked("+g1 -G2 junk +G999"), G)
assert v[1] == 1 and abs(v[2] + 1 / np.sqrt(2)) < 1e-6 and (v != 0).sum() == 2
pr = B.drug_ranking_precision(np.eye(5, 20) + rng.normal(0, .01, (5, 20)), np.eye(5, 20), k=1)
assert pr["precision_at_k"] == 1.0
print("all checks passed")
