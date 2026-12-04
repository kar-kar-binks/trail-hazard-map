import numpy as np

from .triangulation import triangulate_two


def _conditioner(x):
    c = x.mean(0)
    s = np.sqrt(2) / (np.mean(np.linalg.norm(x - c, axis=1)) + 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def homogeneous(x):
    return np.column_stack([x, np.ones(len(x))])


def project_essential(E):
    U, S, Vt = np.linalg.svd(E)
    s = (S[0] + S[1]) / 2
    return U @ np.diag([s, s, 0]) @ Vt


def essential_eight_point(x1, x2):
    T1, T2 = _conditioner(x1), _conditioner(x2)
    h1, h2 = homogeneous(x1) @ T1.T, homogeneous(x2) @ T2.T
    A = (h2[:, :, None] * h1[:, None, :]).reshape(len(x1), 9)
    _, _, Vt = np.linalg.svd(A, full_matrices=len(x1) < 9)
    E = T2.T @ Vt[-1].reshape(3, 3) @ T1
    E = project_essential(E)
    return E / (np.linalg.norm(E) + 1e-12)


def sampson_distance(E, x1, x2):
    h1, h2 = homogeneous(x1), homogeneous(x2)
    l2 = h1 @ E.T
    l1 = h2 @ E
    num = np.sum(h2 * l2, 1) ** 2
    den = l2[:, 0] ** 2 + l2[:, 1] ** 2 + l1[:, 0] ** 2 + l1[:, 1] ** 2
    return num / np.maximum(den, 1e-18)


def adaptive_iterations(inlier_ratio, sample, confidence, cap):
    p = np.clip(inlier_ratio**sample, 1e-12, 1 - 1e-12)
    return int(min(cap, np.ceil(np.log(1 - confidence) / np.log(1 - p))))


def ransac_essential(x1, x2, thresh, rng, max_iters=4000, confidence=0.999):
    n = len(x1)
    best_inl = np.zeros(n, bool)
    best_cost = np.inf
    if n < 8:
        return None, best_inl
    limit, i = max_iters, 0
    t2 = thresh**2
    while i < limit:
        i += 1
        idx = rng.choice(n, 8, replace=False)
        E = essential_eight_point(x1[idx], x2[idx])
        d = sampson_distance(E, x1, x2)
        cost = np.minimum(d, t2).sum()
        if cost < best_cost:
            inl = d < t2
            if inl.sum() >= 8:
                E_lo = essential_eight_point(x1[inl], x2[inl])
                d_lo = sampson_distance(E_lo, x1, x2)
                if np.minimum(d_lo, t2).sum() < cost:
                    E, d, cost, inl = E_lo, d_lo, np.minimum(d_lo, t2).sum(), d_lo < t2
            best_E, best_inl, best_cost = E, inl, cost
            limit = max(200, adaptive_iterations(inl.mean(), 8, confidence, max_iters))
    return best_E, best_inl


def decompose_essential(E):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    t = U[:, 2]
    return [(U @ W @ Vt, t), (U @ W @ Vt, -t), (U @ W.T @ Vt, t), (U @ W.T @ Vt, -t)]


def recover_pose(E, x1, x2):
    best = None
    for R, t in decompose_essential(E):
        X = triangulate_two(np.eye(3), np.zeros(3), R, t, x1, x2)
        front = (X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)
        if best is None or front.sum() > best[0]:
            best = (front.sum(), R, t, X, front)
    return best[1], best[2], best[3], best[4]
