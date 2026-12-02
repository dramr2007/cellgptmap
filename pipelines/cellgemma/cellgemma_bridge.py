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
