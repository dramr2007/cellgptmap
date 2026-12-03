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

# 4. Comparators on a simulated screen: 40 cell lines from 8 organs x 6 drugs.
#    True delta = drug effect + organ effect for that drug + a part driven by the cell line's untreated state.
rng = np.random.default_rng(7); n_genes, n_cl, n_dr = 120, 40, 6
organ = np.repeat(np.arange(8), 5); ctrl = rng.normal(0, 1, (n_cl, n_genes)) + np.repeat(rng.normal(0, 1, (8, n_genes)), 5, 0)
drug_eff = rng.normal(0, 1, (n_dr, n_genes)); org_eff = rng.normal(0, .6, (8, n_dr, n_genes)); W = rng.normal(0, .15, (n_dr, n_genes, n_genes))
rows = [(c, d) for c in range(n_cl) for d in range(n_dr)]
Ydel = np.array([drug_eff[d] + org_eff[organ[c], d] + ctrl[c] @ W[d] + rng.normal(0, .3, n_genes) for c, d in rows])
cl = np.array([c for c, _ in rows]); dr = np.array([d for _, d in rows]); og = organ[cl]
test = og == 0; tr = ~test                                   # hold out a whole organ
Xtr, Xte = ctrl[cl[tr]], ctrl[cl[test]]
pm = B.perturbation_mean_predict(Ydel[tr], dr[tr], dr[test])
rd = B.ridge_baseline_predict(Xtr, Ydel[tr], dr[tr], Xte, dr[test])
nn = B.nearest_neighbour_predict(Xtr, Ydel[tr], dr[tr], Xte, dr[test], og[tr], og[test])
ms = B.mean_shift_baseline(Ydel[tr])
score = lambda P: round(float(B.pearson_delta(P, Ydel[test]).mean()), 3)
print("held-out organ, Pearson delta: mean shift", score(np.broadcast_to(ms, pm.shape)), "| per-drug mean", score(pm), "| ridge", score(rd), "| nearest neighbour", score(nn))
assert score(pm) > score(np.broadcast_to(ms, pm.shape)), "per-drug mean must beat the global mean shift when drugs differ"
assert score(rd) > score(pm), "ridge must use the cell-state-driven part"
# nearest neighbour must never copy from the held-out organ: with only organ 0 in training it falls back to the drug mean
fb = B.nearest_neighbour_predict(ctrl[cl[test]], Ydel[test], dr[test], Xte, dr[test], og[test], og[test])
assert np.allclose(fb, B.perturbation_mean_predict(Ydel[test], dr[test], dr[test])), "same-organ neighbours leaked"

# 5. Cluster bootstrap is wider than a row bootstrap when rows within a cell line move together.
cl_eff = np.repeat(rng.normal(0, .3, 40), 6); m = .05 + cl_eff + rng.normal(0, .05, 240); b0 = np.zeros(240)
w_cluster = np.diff(B.cluster_bootstrap_diff(m, b0, cl, n_boot=1000)["ci_95"])[0]
w_rows = np.diff(B._boot_ci(m - b0, 1000))[0]
print(f"CI width: rows {w_rows:.3f} vs cell lines {w_cluster:.3f}")
assert w_cluster > 1.5 * w_rows

# 6. A model that is just ridge plus noise must not 'beat all'; an oracle must.
oracle = Ydel[test] + rng.normal(0, .1, Ydel[test].shape)
r_or = B.compare_to_baselines(oracle, {"mean_shift": ms, "per_drug_mean": pm, "ridge": rd, "nearest_neighbour": nn}, Ydel[test], cl[test], n_boot=500)
r_rd = B.compare_to_baselines(rd + rng.normal(0, .05, rd.shape), {"mean_shift": ms, "per_drug_mean": pm, "ridge": rd, "nearest_neighbour": nn}, Ydel[test], cl[test], n_boot=500)
print("oracle beats all:", r_or["pearson_delta"]["beats_all"], "| ridge copy beats all:", r_rd["pearson_delta"]["beats_all"])
assert r_or["pearson_delta"]["beats_all"] and not r_rd["pearson_delta"]["beats_all"]

# 7. Negative control: histology unrelated to the data must rarely pass.
Xn = rng.normal(0, 1, (120, 30)); orn = np.repeat(np.arange(4), 30); hn = rng.choice(["squamous", "adenocarcinoma", "other"], 120)
nc = B.shuffled_histology_negative_control(Xn, orn, hn, n_shuffles=10)
print("negative control:", nc); assert nc["control_valid"]
print("all comparator checks passed")
