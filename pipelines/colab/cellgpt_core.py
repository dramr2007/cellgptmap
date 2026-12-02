"""CellGPT open-slide pipeline: the seven analysis steps.

1 standardise (resolution + Macenko stain)   5 similar-patient retrieval
2 pretrained encoder (in the notebook)        6 penalised logistic regression with clinical variables
3 tile prototypes (morphological states)      7 calibration + "uncertain" option (conformal)
4 attention-based multiple-instance learning

Research use only. Nothing here is a treatment recommendation.
"""
import math
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- step 1: standardisation
TARGET_MPP = 0.5          # microns per pixel (20x). Every slide is resampled to this before encoding.
TILE = 224


def level0_tile_size(slide_mpp, target_mpp=TARGET_MPP, tile=TILE):
    """Edge of the level-0 square that covers one tile at the target resolution."""
    return int(round(tile * target_mpp / float(slide_mpp or 0.25)))


def macenko_normalize(img, Io=240, alpha=1.0, beta=0.15):
    """Macenko stain normalisation of one RGB uint8 tile to a fixed H&E reference.
    Returns the tile unchanged if it holds too little stained tissue to estimate the stains."""
    HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
    MAX_REF = np.array([1.9705, 1.0308])
    h, w, _ = img.shape
    od = -np.log((img.reshape(-1, 3).astype(np.float64) + 1) / Io)
    keep = od[~np.any(od < beta, axis=1)]
    if keep.shape[0] < 50:
        return img
    try:
        _, vecs = np.linalg.eigh(np.cov(keep.T))
        plane = keep @ vecs[:, 1:3]
        phi = np.arctan2(plane[:, 1], plane[:, 0])
        lo, hi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
        v1 = vecs[:, 1:3] @ np.array([np.cos(lo), np.sin(lo)])
        v2 = vecs[:, 1:3] @ np.array([np.cos(hi), np.sin(hi)])
        HE = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
        conc = np.linalg.lstsq(HE, od.T, rcond=None)[0]
        mx = np.array([np.percentile(conc[0], 99), np.percentile(conc[1], 99)])
        if not np.all(np.isfinite(mx)) or np.any(mx <= 0):
            return img
        conc = conc * (MAX_REF / mx)[:, None]
        out = Io * np.exp(-HE_REF @ conc)
        return np.clip(out.T.reshape(h, w, 3), 0, 255).astype(np.uint8)
    except np.linalg.LinAlgError:
        return img


def tissue_fraction(img):
    """Share of pixels that are coloured and not black (cheap tissue test on a thumbnail or tile)."""
    a = img.astype(np.int16)
    sat = a.max(-1) - a.min(-1)
    return float(((sat > 20) & (a.max(-1) > 40)).mean())


# ---------------------------------------------------------------- step 3: tile prototypes
def fit_prototypes(tile_sample, k=32, seed=0):
    """K-means over a sample of tile embeddings from many slides: the morphological states."""
    return MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=4096).fit(tile_sample)


def slide_composition(tiles, km):
    """Share of a slide's tiles in each state, plus Shannon heterogeneity (0 = one state only)."""
    counts = np.bincount(km.predict(tiles), minlength=km.n_clusters).astype(float)
    p = counts / counts.sum()
    nz = p[p > 0]
    return p, float(-(nz * np.log(nz)).sum() / math.log(km.n_clusters))


# ---------------------------------------------------------------- step 4: attention MIL
def train_abmil(bags, y, groups, n_folds=5, epochs=30, hidden=128, lr=2e-4, wd=1e-3, seed=0, device=None):
    """Gated-attention multiple-instance learning (Ilse et al. 2018), patient-level cross-validation.
    bags: list of (n_tiles, d) float arrays. Returns out-of-fold probabilities (binary y)."""
    import torch, torch.nn as nn
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    y = np.asarray(y).astype(int)
    d = bags[0].shape[1]

    class ABMIL(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(0.25))
            self.a, self.b, self.c = nn.Linear(hidden, hidden // 2), nn.Linear(hidden, hidden // 2), nn.Linear(hidden // 2, 1)
            self.out = nn.Linear(hidden, 1)

        def forward(self, x):
            h = self.fc(x)
            att = torch.softmax(self.c(torch.tanh(self.a(h)) * torch.sigmoid(self.b(h))), dim=0)
            return self.out((att * h).sum(0)).squeeze(-1), att.squeeze(-1)

    oof = np.full(len(bags), np.nan)
    for fold, (tr, te) in enumerate(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(bags, y, groups)):
        torch.manual_seed(seed + fold)
        m = ABMIL().to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
        pos = max(y[tr].sum(), 1)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / pos, dtype=torch.float32, device=device))
        rng = np.random.default_rng(seed + fold)
        for _ in range(epochs):
            m.train()
            for i in rng.permutation(tr):
                x = torch.as_tensor(np.asarray(bags[i], dtype=np.float32), device=device)
                logit, _ = m(x)
                loss = lossf(logit, torch.tensor(float(y[i]), device=device))
                opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            for i in te:
                logit, _ = m(torch.as_tensor(np.asarray(bags[i], dtype=np.float32), device=device))
                oof[i] = torch.sigmoid(logit).item()
    return oof


# ---------------------------------------------------------------- step 5: retrieval
def _unit(X):
    X = np.asarray(X, dtype=np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def retrieval_oof(X, y, groups, k=20, n_folds=5, seed=0):
    """Similarity-weighted response rate among the k most similar training patients (never the same patient).
    Returns out-of-fold score and the mean similarity to those neighbours (used for the uncertain option)."""
    y = np.asarray(y).astype(int); groups = np.asarray(groups)
    score, sim = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        A, B = _unit(sc.transform(X[tr])), _unit(sc.transform(X[te]))
        S = B @ A.T
        kk = min(k, len(tr))
        idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        s = np.take_along_axis(S, idx, 1)
        wts = np.clip(s, 1e-6, None)
        score[te] = (wts * y[tr][idx]).sum(1) / wts.sum(1)
        sim[te] = s.mean(1)
    return score, sim


# ---------------------------------------------------------------- step 6: combined model
def combined_oof(features, y, groups, n_folds=5, seed=1):
    """Ridge-penalised logistic regression on stacked predictors (image scores, heterogeneity, clinical).
    Uses different folds from the base models; penalty chosen inside each training fold."""
    y = np.asarray(y).astype(int)
    F = np.asarray(features, dtype=float)
    oof = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(F, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=8, cv=3, penalty="l2", max_iter=2000, scoring="neg_log_loss"))
        m.fit(F[tr], y[tr])
        oof[te] = m.predict_proba(F[te])[:, 1]
    return oof


# ---------------------------------------------------------------- step 7: calibration + uncertain option
def calibrate_oof(p, y, groups, n_folds=5, seed=2):
    """Isotonic recalibration, fitted on other patients only."""
    y = np.asarray(y).astype(int); out = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(p.reshape(-1, 1), y, groups):
        out[te] = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(p[tr], y[tr]).predict(p[te])
    return out


def conformal_sets(p, y, groups, alpha=0.10, n_folds=5, seed=3):
    """Split-conformal prediction sets. A case is 'uncertain' when both labels stay in its set.
    Returns (decided mask, coverage of the true label, share uncertain)."""
    y = np.asarray(y).astype(int)
    covered, decided = np.zeros(len(y), bool), np.zeros(len(y), bool)
    for tr, te in StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(p.reshape(-1, 1), y, groups):
        nonconf = np.where(y[tr] == 1, 1 - p[tr], p[tr])
        q = np.quantile(nonconf, min(1.0, math.ceil((len(tr) + 1) * (1 - alpha)) / len(tr)))
        in1, in0 = (1 - p[te]) <= q, p[te] <= q
        covered[te] = np.where(y[te] == 1, in1, in0)
        decided[te] = in1 ^ in0
    return decided, float(covered.mean()), float(1 - decided.mean())


# ---------------------------------------------------------------- reporting
def auc_ci(y, p, n_boot=1000, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    ok = ~np.isnan(p); y, p = y[ok], p[ok]
    if len(np.unique(y)) < 2:
        return dict(auc=float("nan"), lo=float("nan"), hi=float("nan"), n=int(len(y)))
    rng, b = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            b.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(auc=float(roc_auc_score(y, p)), lo=float(lo), hi=float(hi), n=int(len(y)))


def atlas_table(slide_emb, slide_ids, cluster_labels, scale=60.0):
    """PCA(3) coordinates in the column layout the Atlas upload already reads: id, x, y, z, cluster."""
    Z = StandardScaler().fit_transform(np.asarray(slide_emb, dtype=float))
    pca = PCA(3, random_state=0).fit(Z)
    P = pca.transform(Z)
    P = P / (np.abs(P).max() + 1e-9) * scale
    rows = ["id,x,y,z,cluster"] + [f"{i},{a:.3f},{b:.3f},{c:.3f},{g}" for i, (a, b, c), g in zip(slide_ids, P, cluster_labels)]
    return "\n".join(rows) + "\n", [float(v) for v in pca.explained_variance_ratio_]


# ---------------------------------------------------------------- pattern discovery: the three conditions
def three_conditions(X, k, known=None, outcome=None, covariates=None, n_boot=100, n_null=30, frac=0.8, seed=0):
    """Is a k-cluster structure a candidate new pattern?
    1. Stable: each cluster is recovered under resampling (mean best-Jaccard >= 0.75, Hennig 2007).
    2. Real: silhouette exceeds what one continuous Gaussian cloud with the same covariance gives (above its 95th percentile).
    3. Informative: cluster membership adds to predicting `outcome` beyond `covariates` (likelihood-ratio test).
       Without an outcome this condition cannot be tested; overlap with `known` labels is reported instead."""
    from scipy import stats
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    X = StandardScaler().fit_transform(np.asarray(X, dtype=float))
    rng = np.random.default_rng(seed)
    ref = KMeans(k, n_init=10, random_state=seed).fit(X)
    lab = ref.labels_
    sub = rng.choice(len(X), min(len(X), 3000), replace=False)
    J = np.zeros((n_boot, k))
    for b in range(n_boot):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        lb = KMeans(k, n_init=3, random_state=seed + b + 1).fit_predict(X[idx])
        for c in range(k):
            a = lab[idx] == c
            J[b, c] = max(((a & (lb == d)).sum() / max((a | (lb == d)).sum(), 1)) for d in range(k))
    jac = J.mean(0)
    sil = float(silhouette_score(X[sub], lab[sub]))
    cov = np.cov(X.T)
    null = []
    for i in range(n_null):
        G = rng.multivariate_normal(np.zeros(X.shape[1]), cov, size=len(sub))
        null.append(silhouette_score(G, KMeans(k, n_init=3, random_state=i).fit_predict(G)))
    null95 = float(np.percentile(null, 95))
    out = dict(k=k, sizes=np.bincount(lab, minlength=k).tolist(), jaccard=[round(float(j), 3) for j in jac],
               cond1_stable=bool(jac.min() >= 0.75), silhouette=round(sil, 3), null_silhouette_95=round(null95, 3),
               cond2_above_null=bool(sil > null95))
    if known is not None:
        known = np.asarray(known)
        out["ari_vs_known"] = round(float(adjusted_rand_score(known, lab)), 3)
        out["purity_vs_known"] = round(float(sum(np.unique(known[lab == c], return_counts=True)[1].max() for c in range(k)) / len(lab)), 3)
    if outcome is not None:
        y = np.asarray(outcome).astype(int)
        D = np.eye(k)[lab][:, 1:]
        base = np.asarray(covariates, dtype=float).reshape(len(y), -1) if covariates is not None else np.zeros((len(y), 0))
        base = StandardScaler().fit_transform(base) if base.shape[1] else base
        def ll(F):
            if F.shape[1] == 0:
                p = np.full(len(y), y.mean())
            else:
                p = LogisticRegression(C=1e6, max_iter=5000).fit(F, y).predict_proba(F)[:, 1]
            p = np.clip(p, 1e-9, 1 - 1e-9)
            return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
        lr = 2 * (ll(np.hstack([base, D])) - ll(base))
        pval = float(stats.chi2.sf(lr, k - 1))
        out.update(lr_chi2=round(lr, 2), lr_df=k - 1, lr_p=pval, cond3_adds_to_outcome=bool(pval < 0.05),
                   outcome_rate_by_cluster=[round(float(y[lab == c].mean()), 3) for c in range(k)])
    else:
        out["cond3_adds_to_outcome"] = None
    out["candidate_new_pattern"] = bool(out["cond1_stable"] and out["cond2_above_null"] and out["cond3_adds_to_outcome"] is True)
    return out, lab


# ---------------------------------------------------------------- tile quality
def sharpness(img):
    """Variance of the Laplacian of the grey tile: low for out-of-focus tiles."""
    g = img.astype(np.float32).mean(-1)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def keep_sharp(tiles, rel=0.3):
    """Drop tiles whose sharpness is below `rel` x the slide's median sharpness. Returns (kept tiles, share dropped)."""
    if not tiles:
        return tiles, 0.0
    s = np.array([sharpness(t) for t in tiles])
    keep = s >= rel * np.median(s)
    return [t for t, k in zip(tiles, keep) if k], float(1 - keep.mean())


# ---------------------------------------------------------------- cross-organ similarity
def neighbour_table(X, labels, k=10, block=2000):
    """For every sample, its k nearest neighbours (cosine, after z-scoring). Returns the neighbour index matrix."""
    U = _unit(StandardScaler().fit_transform(np.asarray(X, dtype=float)))
    nb = np.zeros((len(U), k), dtype=int)
    for s in range(0, len(U), block):
        S = U[s:s + block] @ U.T
        S[np.arange(S.shape[0]), np.arange(s, s + S.shape[0])] = -9
        nb[s:s + block] = np.argpartition(-S, k - 1, axis=1)[:, :k]
    return nb


def neighbour_lift(nb, labels):
    """Lift matrix: how much more often type B appears among type A's cross-type neighbours than its frequency predicts.
    Also returns type-prediction accuracy by neighbour vote and the share of neighbours from another type."""
    labels = np.asarray(labels); names = sorted(set(labels)); li = np.array([names.index(v) for v in labels])
    n = np.bincount(li, minlength=len(names)).astype(float)
    L = np.zeros((len(names), len(names)))
    for a in range(len(names)):
        c = np.bincount(li[nb[li == a].ravel()], minlength=len(names)).astype(float); c[a] = 0
        e = n.copy(); e[a] = 0
        L[a] = (c / c.sum()) / (e / e.sum()) if c.sum() else 0
    vote = np.array([np.bincount(li[r], minlength=len(names)).argmax() for r in nb])
    return names, L, float((vote == li).mean()), float((li[nb] != li[:, None]).mean())


def histology_test(X, types, focus, same_histology, same_organ, k=10):
    """Known-answer check, reported at the level of cancer types (the honest unit: each type is one observation).
    For samples of `focus`, take the k nearest neighbours among all OTHER types and compute each type's lift
    (share among neighbours / share in the pool). Then rank the types. The check passes when every same-histology type
    has lift >= 1.5 and at least 1.5 times the lift of the same-organ, other-histology type."""
    types = np.asarray(types)
    U = _unit(StandardScaler().fit_transform(np.asarray(X, dtype=float)))
    rows = np.where(types == focus)[0]; pool = np.where(types != focus)[0]
    S = U[rows] @ U[pool].T
    kk = min(k, len(pool))
    top = types[pool][np.argpartition(-S, kk - 1, axis=1)[:, :kk]].ravel()
    names = sorted(set(types[pool]))
    lift = {t: float((top == t).mean() / (types[pool] == t).mean()) for t in names}
    order = sorted(names, key=lambda t: -lift[t])
    hist_l = [lift[t] for t in same_histology if t in lift]; org_l = [lift[t] for t in same_organ if t in lift]
    ok = bool(hist_l and org_l and min(hist_l) >= 1.5 and min(hist_l) >= 1.5 * max(org_l))
    return dict(focus=focus, n=int(len(rows)), other_types=len(names),
                same_histology={t: dict(lift=round(lift[t], 2), rank=order.index(t) + 1) for t in same_histology if t in lift},
                same_organ={t: dict(lift=round(lift[t], 2), rank=order.index(t) + 1) for t in same_organ if t in lift},
                top3=[(t, round(lift[t], 2)) for t in order[:3]], passes=ok)


def residualise(X, labels):
    """Remove each type's mean so that what remains is variation shared across types."""
    Z = StandardScaler().fit_transform(np.asarray(X, dtype=float)); labels = np.asarray(labels)
    for v in set(labels):
        Z[labels == v] -= Z[labels == v].mean(0)
    return Z
