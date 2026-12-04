import numpy as np
from scipy.spatial import cKDTree


class Logistic:
    def __init__(self, l2=1.0, iters=60):
        self.l2, self.iters = l2, iters

    def fit(self, X, y):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-6
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd * self.block])
        counts = np.bincount(y, minlength=2)
        sw = np.where(y == 1, len(y) / (2 * max(counts[1], 1)), len(y) / (2 * max(counts[0], 1)))
        reg = np.full(Z.shape[1], self.l2)
        reg[0] = 1e-6
        w = np.zeros(Z.shape[1])

        def loss(v):
            s = Z @ v
            return np.sum(sw * (np.logaddexp(0, s) - y * s)) + 0.5 * np.sum(reg * v * v)

        current = loss(w)
        for _ in range(self.iters):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            g = Z.T @ (sw * (p - y)) + reg * w
            H = (Z * (sw * p * (1 - p))[:, None]).T @ Z + np.diag(reg)
            step = np.linalg.solve(H, g)
            t = 1.0
            while t > 1e-4 and loss(w - t * step) > current:
                t *= 0.5
            w = w - t * step
            new = loss(w)
            if current - new < 1e-9:
                break
            current = new
        self.w = w
        return self

    def proba(self, X):
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd * self.block])
        return 1 / (1 + np.exp(-np.clip(Z @ self.w, -30, 30)))


def block_scales(sizes):
    return np.concatenate([np.full(s, 1.0 / np.sqrt(s)) for s in sizes])


def grouped_folds(groups, labels, k, rng):
    names = list(dict.fromkeys(groups))
    rng.shuffle(names)
    names.sort(key=lambda g: -sum(1 for x in groups if x == g))
    totals = np.zeros((k, 2))
    target = np.maximum(np.bincount(labels, minlength=2), 1)
    assign = {}
    for g in names:
        m = np.array([x == g for x in groups])
        c = np.bincount(labels[m], minlength=2)
        scores = [np.sum(((totals + np.eye(k)[i][:, None] * c) / target) ** 2) for i in range(k)]
        i = int(np.argmin(scores))
        totals[i] += c
        assign[g] = i
    return np.array([assign[g] for g in groups])


def training_mask(folds, fold, positions=None, buffer=0.0):
    train = folds != fold
    if buffer > 0:
        distance, _ = cKDTree(positions[folds == fold]).query(positions)
        train = train & (distance > buffer)
    return train


def cross_validate(blocks, y, folds, l2, positions=None, buffer=0.0):
    X = np.concatenate(blocks, 1)
    scale = block_scales([b.shape[1] for b in blocks])
    out = np.zeros(len(y))
    for f in np.unique(folds):
        train, test = training_mask(folds, f, positions, buffer), folds == f
        model = Logistic(l2)
        model.block = scale
        out[test] = model.fit(X[train], y[train]).proba(X[test])
    return out


def metrics(y, pred):
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "balanced_accuracy": 0.5 * (recall + specificity),
        "accuracy": (tp + tn) / max(len(y), 1),
    }


def bootstrap_interval(y, pred, groups, rng, rounds=1000):
    names = list(dict.fromkeys(groups))
    index = {g: np.nonzero(np.array(groups) == g)[0] for g in names}
    values = []
    for _ in range(rounds):
        pick = rng.choice(len(names), len(names), replace=True)
        idx = np.concatenate([index[names[i]] for i in pick])
        if len(np.unique(y[idx])) == 2:
            values.append(metrics(y[idx], pred[idx])["balanced_accuracy"])
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
