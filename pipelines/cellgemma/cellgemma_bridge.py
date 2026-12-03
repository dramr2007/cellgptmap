"""CellGPT x CellGemma bridge: tumour cells from open single-cell data -> CellGemma cell-state embeddings
and predicted drug-response fingerprints -> cross-tumour similarity tests.

Preprocessing follows the CellGemma model card: pseudobulk, keep model genes, library-size normalise, log1p,
uppercase symbols, top 1,000 expressed genes ranked high to low.
Research use only. Predictions are not lab results and not treatment recommendations.
"""
import re
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- units: patient-level and within-tumour subpopulations
def lognorm(counts, target=1e4):
    """Library-size normalise each row to `target` and log1p. Works on dense or sparse rows."""
    X = counts.tocsr().astype(np.float32) if sp.issparse(counts) else np.asarray(counts, dtype=np.float32)
    lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1
    if sp.issparse(X):
        X = sp.diags(target / lib) @ X; X.data = np.log1p(X.data); return X
    return np.log1p(X * (target / lib)[:, None])


def make_units(counts, donor, max_sub=3, min_cells=30, seed=0):
    """Split each donor's malignant cells into up to `max_sub` subpopulations (k-means on log-normalised PCA),
    each with at least `min_cells` cells, and pseudobulk them (sum of raw counts).
    Returns (pseudobulk counts [units x genes], unit donor, unit index within donor, cells per unit)."""
    donor = np.asarray(donor); X = counts.tocsr() if sp.issparse(counts) else np.asarray(counts)
    PB, D, S, N = [], [], [], []
    for d in sorted(set(donor)):
        idx = np.where(donor == d)[0]
        if len(idx) < min_cells:
            continue
        k = int(min(max_sub, len(idx) // min_cells))
        lab = np.zeros(len(idx), int)
        if k > 1:
            L = lognorm(X[idx]); nc = min(20, L.shape[1] - 1, len(idx) - 1)
            Z = TruncatedSVD(nc, random_state=seed).fit_transform(L) if sp.issparse(L) else PCA(nc, random_state=seed).fit_transform(L)
            lab = KMeans(k, n_init=5, random_state=seed).fit_predict(Z)
            small = [c for c in range(k) if (lab == c).sum() < min_cells]
            if small:                                   # merge undersized subpopulations into the largest
                big = np.bincount(lab).argmax(); lab[np.isin(lab, small)] = big
                lab = np.unique(lab, return_inverse=True)[1]
        for c in range(lab.max() + 1):
            sel = idx[lab == c]
            PB.append(np.asarray(X[sel].sum(0)).ravel()); D.append(d); S.append(c); N.append(len(sel))
    return np.vstack(PB).astype(np.float32), np.array(D), np.array(S), np.array(N)


# ---------------------------------------------------------------- CellGemma prompt pieces
def source_sentence(expr, genes, top_k=1000):
    """Top-K expressed genes, highest first (model card format)."""
    order = np.argsort(expr)[::-1]
    return " ".join(genes[i] for i in order[:top_k] if expr[i] > 0)


def align_genes(unit_genes, model_genes):
    """Column indices that map model genes onto the data's genes (uppercase symbols). Missing genes stay zero."""
    pos = {g.upper(): i for i, g in enumerate(unit_genes)}
    return np.array([pos.get(g.upper(), -1) for g in model_genes])


def to_model_space(logexpr, col_index):
    out = np.zeros((logexpr.shape[0], len(col_index)), dtype=np.float32)
    ok = col_index >= 0
    out[:, ok] = logexpr[:, col_index[ok]]
    return out


# ---------------------------------------------------------------- similarity tests (neighbours never from the same patient)
def knn_excluding_group(X, group, k=10, block=2000):
    """k nearest neighbours by cosine after z-scoring, never from the same group (patient)."""
    U = StandardScaler().fit_transform(np.asarray(X, dtype=float))
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    group = np.asarray(group); nb = np.zeros((len(U), k), int)
    for s in range(0, len(U), block):
        S = U[s:s + block] @ U.T
        S[group[s:s + block, None] == group[None, :]] = -9
        nb[s:s + block] = np.argpartition(-S, k - 1, axis=1)[:, :k]
    return nb


def label_agreement(nb, labels):
    """Share of neighbours carrying the same label, against the share expected by label frequency."""
    labels = np.asarray(labels)
    obs = float((labels[nb] == labels[:, None]).mean())
    _, c = np.unique(labels, return_counts=True); p = c / c.sum()
    return dict(observed=round(obs, 3), expected=round(float((p ** 2).sum()), 3))


def histology_of(disease):
    d = str(disease).lower()
    if "squamous" in d: return "squamous"
    if "adenocarcinoma" in d: return "adenocarcinoma"
    return "other"


def cross_organ_histology(X, organ, histology, k=10, n_boot=1000, seed=0):
    """Known-answer test. For each squamous (or adenocarcinoma) unit, take its k nearest neighbours among units from
    OTHER organs only. Is the histology shared more often than the other-organ pool would give by chance?"""
    organ, histology = np.asarray(organ), np.asarray(histology); rng = np.random.default_rng(seed); out = {}
    U = StandardScaler().fit_transform(np.asarray(X, dtype=float)); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    for h in ("squamous", "adenocarcinoma"):
        rows = np.where(histology == h)[0]
        if len(rows) < 10 or len(set(organ[rows])) < 2:
            out[h] = "not enough units of this histology from two or more organs"; continue
        share, exp = [], []
        for i in rows:
            pool = np.where(organ != organ[i])[0]
            if len(pool) < k: continue
            s = U[pool] @ U[i]; top = pool[np.argpartition(-s, k - 1)[:k]]
            share.append((histology[top] == h).mean()); exp.append((histology[pool] == h).mean())
        share, exp = np.array(share), np.array(exp)
        b = [share[j].mean() - exp[j].mean() for j in (rng.integers(0, len(share), len(share)) for _ in range(n_boot))]
        lo, hi = np.percentile(b, [2.5, 97.5])
        out[h] = dict(units=int(len(share)), same_histology_share=round(float(share.mean()), 3),
                      expected=round(float(exp.mean()), 3), difference_ci=[round(float(lo), 3), round(float(hi), 3)], passes=bool(lo > 0))
    return out


# ---------------------------------------------------------------- predicted drug-response fingerprints
def parse_signed(text):
    toks = text.split()
    return {t[0] + t[1:].upper() for t in toks if len(t) > 1 and t[0] in "+-"}


def fingerprint_similarity(fp):
    """fp: dict unit -> dict drug -> set of signed genes. Mean Jaccard over shared drugs, unit x unit."""
    units = list(fp); n = len(units); M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            ds = set(fp[units[i]]) & set(fp[units[j]])
            v = [len(fp[units[i]][d] & fp[units[j]][d]) / max(len(fp[units[i]][d] | fp[units[j]][d]), 1) for d in ds]
            M[i, j] = M[j, i] = np.mean(v) if v else np.nan
    return units, M


def mantel(A, B, n_perm=2000, seed=0):
    """Spearman correlation between two similarity matrices (upper triangles), permutation p-value."""
    from scipy.stats import spearmanr
    iu = np.triu_indices(len(A), 1); a, b = A[iu], B[iu]; ok = ~(np.isnan(a) | np.isnan(b))
    r = spearmanr(a[ok], b[ok]).correlation; rng = np.random.default_rng(seed); cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(len(A)); bp = B[p][:, p][iu][ok]
        cnt += spearmanr(a[ok], bp).correlation >= r
    return dict(rho=round(float(r), 3), p=round((cnt + 1) / (n_perm + 1), 4), pairs=int(ok.sum()))


# ---------------------------------------------------------------- controls: is there signal beyond the mean shift and beyond noise?
# CellGemma's stage-1 text is the residual from the dataset-wide mean shift ("Mean Global prediction"), which is the same
# for every cell and drug. An empty or random residual means the model adds nothing over that average. Sampling at
# temperature 0.7 also makes two runs on the same prompt differ, so repeat agreement is the noise floor every
# between-cell or between-drug difference has to clear.
def _jac(a, b):
    return len(a & b) / max(len(a | b), 1)


def _boot_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if len(x) < 2: return [float("nan"), float("nan")]
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    return [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]


def fingerprint_controls(rows, n_boot=2000, seed=0):
    """rows: dicts with unit, drug, rep and signed (set of '+GENE'/'-GENE'). Needs at least 2 reps per (unit, drug).
    repeat:       same unit, same drug, different sampling run (noise floor; higher = more reproducible)
    between_cells: same drug, different units, first run each
    between_drugs: same unit, different drugs, first run each
    cell_signal = repeat - between_cells, drug_signal = repeat - between_drugs, each per (unit, drug) with a bootstrap CI.
    A signal passes when its CI lies above 0: predictions differ more across cells (or drugs) than across reruns."""
    by = {}
    for r in rows:
        by.setdefault((r["unit"], r["drug"]), {})[r["rep"]] = set(r["signed"])
    units = sorted({u for u, _ in by}); drugs = sorted({d for _, d in by})
    first = {k: v[min(v)] for k, v in by.items()}
    sizes = [len(s) for v in by.values() for s in v.values()]
    rep_j, cell_d, drug_d = {}, [], []
    for k, v in by.items():
        reps = sorted(v)
        if len(reps) >= 2:
            rep_j[k] = np.mean([_jac(v[a], v[b]) for i, a in enumerate(reps) for b in reps[i + 1:]])
    for (u, d), rj in rep_j.items():
        oc = [_jac(first[(u, d)], first[(w, d)]) for w in units if w != u and (w, d) in first]
        od = [_jac(first[(u, d)], first[(u, e)]) for e in drugs if e != d and (u, e) in first]
        if oc: cell_d.append(rj - np.mean(oc))
        if od: drug_d.append(rj - np.mean(od))
    out = dict(predictions=len(sizes), mean_signed_genes=round(float(np.mean(sizes)), 1) if sizes else 0,
               empty_share=round(float(np.mean([s == 0 for s in sizes])), 3) if sizes else None,
               repeat_agreement=round(float(np.mean(list(rep_j.values()))), 3) if rep_j else None)
    for name, x in (("cell_signal", cell_d), ("drug_signal", drug_d)):
        ci = _boot_ci(x, n_boot, seed)
        out[name] = dict(pairs=len(x), mean=round(float(np.mean(x)), 3) if x else None, ci=ci,
                         passes=bool(len(x) >= 2 and ci[0] > 0))
    return out


# ---------------------------------------------------------------- ground truth: CellGemma against the mean-shift baseline
# For splits with measured responses (e.g. Tahoe or sci-Plex cell lines held out from training). Deltas are
# perturbed minus control, gene by gene. The mean-shift baseline predicts the average training delta for everything.
def signed_to_vector(signed_ranked, genes):
    """Ranked '+GENE'/'-GENE' list -> vector over `genes`, weight 1/sqrt(rank) with the sign. Unlisted genes = 0."""
    pos = {g.upper(): i for i, g in enumerate(genes)}; v = np.zeros(len(genes), np.float32)
    for r, t in enumerate(signed_ranked):
        if len(t) > 1 and t[0] in "+-" and t[1:].upper() in pos:
            v[pos[t[1:].upper()]] = (1 if t[0] == "+" else -1) / np.sqrt(r + 1)
    return v


def parse_signed_ranked(text):
    return [t[0] + t[1:].upper() for t in text.split() if len(t) > 1 and t[0] in "+-"]


def mean_shift_baseline(train_deltas):
    return np.asarray(train_deltas, float).mean(0)


def pearson_delta(pred, true):
    """Row-wise Pearson correlation between predicted and measured deltas."""
    P, T = np.atleast_2d(np.asarray(pred, float)), np.atleast_2d(np.asarray(true, float))
    P, T = P - P.mean(1, keepdims=True), T - T.mean(1, keepdims=True)
    return (P * T).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(T, axis=1) + 1e-12)


def topk_signed_precision(pred, true, k=50):
    """Share of the k genes with the largest predicted change that are also among the k largest measured changes,
    moving in the same direction. This is what matters when predictions decide what to test first."""
    P, T = np.atleast_2d(np.asarray(pred, float)), np.atleast_2d(np.asarray(true, float)); out = []
    for p, t in zip(P, T):
        tp, tt = np.argsort(-np.abs(p))[:k], set(np.argsort(-np.abs(t))[:k])
        out.append(np.mean([(g in tt) and np.sign(p[g]) == np.sign(t[g]) and p[g] != 0 for g in tp]))
    return np.array(out)


def compare_to_baseline(pred, baseline, true, k=50, n_boot=2000, seed=0):
    """Paired comparison per held-out perturbation. `baseline` is one vector (mean shift) or a matrix like `pred`.
    The model beats the baseline on a metric only when the bootstrap CI of the paired difference lies above 0."""
    pred, true = np.atleast_2d(pred), np.atleast_2d(true)
    base = np.broadcast_to(np.asarray(baseline, float), pred.shape)
    res = {"perturbations": int(len(pred))}
    for name, f in (("pearson_delta", pearson_delta), (f"top{k}_signed_precision", lambda a, b: topk_signed_precision(a, b, k))):
        m, b = f(pred, true), f(base, true); d = m - b; ci = _boot_ci(d, n_boot, seed)
        res[name] = dict(model=round(float(m.mean()), 3), mean_shift=round(float(b.mean()), 3),
                         difference=round(float(d.mean()), 3), ci=ci, beats_baseline=bool(ci[0] > 0))
    return res


def drug_ranking_precision(pred_score, true_score, k=10):
    """Per cell line: of the k drugs ranked highest by the model, how many are among the k strongest measured
    responders. Rows = cell lines, columns = drugs. Returns the mean and the value a random ranking would get (k/n)."""
    P, T = np.atleast_2d(pred_score), np.atleast_2d(true_score)
    hits = [len(set(np.argsort(-p)[:k]) & set(np.argsort(-t)[:k])) / k for p, t in zip(P, T)]
    return dict(precision_at_k=round(float(np.mean(hits)), 3), random=round(k / P.shape[1], 3), cell_lines=len(hits))


# ---------------------------------------------------------------- simple comparators, fold-safe (H1-H3)
# Every comparator is fitted on the training fold only. Each test row is a (cell line, drug) pair; its prediction uses
# only training rows of the SAME drug, because a delta from one drug says nothing about another.
from sklearn.linear_model import RidgeCV


def _same_drug(drug_train, d):
    return np.where(np.asarray(drug_train) == d)[0]


def perturbation_mean_predict(Y_train_delta, drug_train, drug_test):
    """Per-drug mean delta over the training cell lines; the global mean shift when the drug is unseen.
    A summary-statistic baseline in the spirit of the report's Rhaister, not its exact method."""
    Y = np.asarray(Y_train_delta, np.float32); glob = Y.mean(0)
    return np.vstack([Y[i].mean(0) if len(i := _same_drug(drug_train, d)) else glob for d in drug_test])


def ridge_baseline_predict(X_train_ctrl, Y_train_delta, drug_train, X_test_ctrl, drug_test,
                           alphas=(1.0, 10.0, 100.0, 1000.0), min_rows=3):
    """Per drug: ridge regression from a cell line's untreated expression to its delta under that drug.
    Drugs with fewer than `min_rows` training cell lines fall back to the per-drug mean (or the global mean)."""
    Xtr, Y, Xte = (np.asarray(a, np.float32) for a in (X_train_ctrl, Y_train_delta, X_test_ctrl))
    out = perturbation_mean_predict(Y, drug_train, drug_test)
    for d in sorted(set(drug_test)):
        tr, te = _same_drug(drug_train, d), _same_drug(drug_test, d)
        if len(tr) < min_rows: continue
        sc = StandardScaler().fit(Xtr[tr])
        m = RidgeCV(alphas=alphas).fit(sc.transform(Xtr[tr]), Y[tr])
        out[te] = m.predict(sc.transform(Xte[te]))
    return out.astype(np.float32)


def nearest_neighbour_predict(X_train_ctrl, Y_train_delta, drug_train, X_test_ctrl, drug_test,
                              organs_train=None, organs_test=None):
    """Copy the delta of the most similar untreated training cell line treated with the same drug. With organs given,
    neighbours from the test row's own organ are excluded (leave-one-organ-out safe)."""
    A, B, Y = (np.asarray(a, np.float32) for a in (X_train_ctrl, X_test_ctrl, Y_train_delta))
    sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9; B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-9
    fallback = perturbation_mean_predict(Y, drug_train, drug_test); out = fallback.copy()
    for i, d in enumerate(drug_test):
        ok = _same_drug(drug_train, d)
        if organs_train is not None:
            ok = ok[np.asarray(organs_train)[ok] != np.asarray(organs_test)[i]]
        if len(ok): out[i] = Y[ok[int(np.argmax(A[ok] @ B[i]))]]
    return out


# ---------------------------------------------------------------- statistics that respect dependence
def cluster_bootstrap_diff(model_scores, base_scores, cluster_ids, n_boot=2000, seed=0):
    """Paired bootstrap that resamples whole clusters (cell lines or patients). Rows from one cell line are not
    independent, so resampling rows would give intervals that are too narrow."""
    diffs = np.asarray(model_scores, float) - np.asarray(base_scores, float)
    clusters = np.asarray(cluster_ids); by = [diffs[clusters == c] for c in np.unique(clusters)]
    means = np.array([c.mean() for c in by]); rng = np.random.default_rng(seed)
    boot = [means[rng.integers(0, len(means), len(means))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(mean_diff=round(float(means.mean()), 4), ci_95=[round(float(lo), 4), round(float(hi), 4)],
                n_clusters=int(len(means)), passes=bool(lo > 0.0))


def compare_to_baselines(pred, baselines, true, clusters, k=50, n_boot=2000, seed=0):
    """CellGemma against every simple comparator at once. `baselines`: dict name -> matrix (or one vector).
    Cluster bootstrap over `clusters` (cell line per row). Better than simple only if it beats ALL of them."""
    pred, true = np.atleast_2d(pred), np.atleast_2d(true)
    metrics = {"pearson_delta": pearson_delta, f"top{k}_signed_precision": lambda a, b: topk_signed_precision(a, b, k)}
    res = {"perturbations": int(len(pred)), "cell_lines": int(len(np.unique(clusters)))}
    for mname, f in metrics.items():
        m = f(pred, true); res[mname] = {"model": round(float(m.mean()), 3)}
        for bname, B_ in baselines.items():
            b = f(np.broadcast_to(np.asarray(B_, float), pred.shape), true)
            res[mname][bname] = dict(score=round(float(b.mean()), 3), **cluster_bootstrap_diff(m, b, clusters, n_boot, seed))
        res[mname]["beats_all"] = all(v["passes"] for kk, v in res[mname].items() if isinstance(v, dict))
    return res


# ---------------------------------------------------------------- negative control for the cross-organ test
def shuffled_histology_negative_control(X, organ, histology, k=10, n_shuffles=20, seed=42):
    """Shuffle histology labels across units and rerun the known-answer test. With no real signal it should pass
    about 2.5% of the time; the control is valid when no more than 10% of shuffles pass."""
    rng = np.random.default_rng(seed); passes = tried = 0
    for s in range(n_shuffles):
        res = cross_organ_histology(X, organ, rng.permutation(np.asarray(histology)), k=k, n_boot=300, seed=seed + s)
        for v in res.values():
            if isinstance(v, dict): tried += 1; passes += bool(v["passes"])
    rate = passes / tried if tried else float("nan")
    return dict(shuffles=n_shuffles, tests=tried, false_pass_rate=round(rate, 3), control_valid=bool(tried and rate <= 0.10))
