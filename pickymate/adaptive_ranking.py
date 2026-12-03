"""Alternative ranking methods. Lower scores always sort first.

Logistic scores are not calibrated probabilities; uncertainty is a heuristic.
All fitting is local to the selected labelled reference sets (including pooled
session references). The original PickyMate ranking remains unchanged.
"""
import numpy as np


def _matrix(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Embeddings must be a finite two-dimensional array.")
    return x


def distance(reference, targets, method):
    reference, targets = _matrix(reference), _matrix(targets)
    if len(reference) < 2:
        raise ValueError("At least two embedded reference particles are required.")
    if not len(targets):
        return np.empty(0)
    if method == "shrinkage":
        from sklearn.covariance import LedoitWolf
        # A regularized covariance handles directions absent from a small
        # reference set. Completely constant reference data has no scale;
        # Euclidean is a sensible fallback in that degenerate case.
        model = LedoitWolf().fit(reference)
        delta = targets - model.location_
        if not np.any(model.precision_):
            return np.sum(delta ** 2, axis=1)
        return np.maximum(0, ((delta @ model.precision_) * delta).sum(axis=1))
    if method == "cosine":
        mu = reference.mean(axis=0)
        norm = np.linalg.norm(mu)
        if norm <= 1e-12:
            raise ValueError("Reference centroid is zero; use another ranking method.")
        scale = np.linalg.norm(targets, axis=1) * norm
        return 1 - np.divide(targets @ mu, scale, out=np.zeros(len(targets)), where=scale > 1e-12)
    if method == "knn":
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=min(5, len(reference)), metric="cosine").fit(reference)
        return nn.kneighbors(targets, return_distance=True)[0].mean(axis=1)
    raise ValueError(f"Unknown ranking method: {method}")


def classifier_scores(positive, negative, targets, uncertainty=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    pos, neg, targets = _matrix(positive), _matrix(negative), _matrix(targets)
    if min(len(pos), len(neg)) < 2:
        raise ValueError("Classifier needs at least two positive and two negative examples.")
    if not len(targets):
        return np.empty(0)
    x = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
    model.fit(scaler.transform(x), y)
    margin = model.decision_function(scaler.transform(targets))
    return np.abs(margin) if uncertainty else -margin


def rank_rows(target_rows, pos_rows, neg_rows, array, *, extra_pos=None,
              extra_neg=None, method="shrinkage", leave_one_out=False):
    array = _matrix(array)
    def pool(rows, extra):
        own = array[[r for _, r in rows]]
        return own if extra is None else np.vstack([own, _matrix(extra)])
    pos, neg = pool(pos_rows, extra_pos), pool(neg_rows, extra_neg)
    if (neg_rows or extra_neg is not None) and len(neg) < 2:
        raise ValueError("At least two embedded negative reference particles are required.")
    targets = array[[r for _, r in target_rows]]
    if method in ("logistic", "uncertainty"):
        if {i for i, _ in target_rows} & {i for i, _ in pos_rows + neg_rows}:
            raise ValueError("Classifier target must be separate from labelled reference sets.")
        values = classifier_scores(pos, neg, targets, method == "uncertainty")
        return dict(zip((i for i, _ in target_rows), map(float, values))), len(pos)
    if len(pos) < 2 or (len(neg) and len(neg) < 2):
        raise ValueError("At least two embedded particles are needed per reference set.")
    if not leave_one_out:
        values = distance(pos, targets, method)
        if len(neg):
            values -= distance(neg, targets, method)
        return dict(zip((i for i, _ in target_rows), map(float, values))), len(pos)
    scores = {}
    for i, row in target_rows:
        p = pool([(j, r) for j, r in pos_rows if j != i], extra_pos)
        n = pool([(j, r) for j, r in neg_rows if j != i], extra_neg)
        if len(p) < 2 or (len(neg) and len(n) < 2):
            continue
        value = distance(p, array[[row]], method)[0]
        if len(n):
            value -= distance(n, array[[row]], method)[0]
        scores[i] = float(value)
    return scores, len(pos)
