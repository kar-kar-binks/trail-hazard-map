import numpy as np

from .camera import project, rodrigues, skew


def dlt_pose(X, x):
    mu = X.mean(0)
    s = np.sqrt(3) / (np.mean(np.linalg.norm(X - mu, axis=1)) + 1e-12)
    Xn = (X - mu) * s
    h = np.column_stack([Xn, np.ones(len(X))])
    zero = np.zeros_like(h)
    A = np.concatenate([np.column_stack([h, zero, -x[:, 0, None] * h]), np.column_stack([zero, h, -x[:, 1, None] * h])])
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    P = Vt[-1].reshape(3, 4)
    M, p4 = P[:, :3], P[:, 3]
    U, S, Vt2 = np.linalg.svd(M)
    R = U @ Vt2
    scale = S.mean()
    if np.linalg.det(R) < 0:
        R, scale = -R, -scale
    t_n = p4 / scale
    t = t_n / s - R @ mu
    return R, t


def refine_pose(R, t, X, x, iters=15, huber=2e-3):
    lam = 1e-4
    for _ in range(iters):
        pred, z = project(X, R, t)
        r = pred - x
        e = np.linalg.norm(r, axis=1)
        w = np.sqrt(np.where(e <= huber, 1.0, huber / np.maximum(e, 1e-12)))
        Xc = X @ R.T + t
        iz = 1.0 / np.maximum(Xc[:, 2], 1e-6)
        Jp = np.zeros((len(X), 2, 3))
        Jp[:, 0, 0] = iz
        Jp[:, 1, 1] = iz
        Jp[:, 0, 2] = -Xc[:, 0] * iz**2
        Jp[:, 1, 2] = -Xc[:, 1] * iz**2
        Jr = np.stack([-skew(p) for p in X @ R.T])
        J = np.concatenate([Jp @ Jr, Jp], 2) * w[:, None, None]
        J = J.reshape(-1, 6)
        rr = (r * w[:, None]).ravel()
        H, g = J.T @ J, J.T @ rr
        delta = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
        R_new, t_new = rodrigues(delta[:3]) @ R, t + delta[3:]
        e_new = np.linalg.norm(project(X, R_new, t_new)[0] - x, axis=1)
        if np.sum(np.minimum(e_new, 10 * huber) ** 2) < np.sum(np.minimum(e, 10 * huber) ** 2):
            R, t, lam = R_new, t_new, lam * 0.3
        else:
            lam *= 10
        if np.linalg.norm(delta) < 1e-9:
            break
    return R, t


def ransac_pnp(X, x, thresh, rng, iters=800):
    n = len(X)
    best = None
    best_inl = np.zeros(n, bool)
    if n < 6:
        return None, best_inl
    for _ in range(iters):
        idx = rng.choice(n, 6, replace=False)
        R, t = dlt_pose(X[idx], x[idx])
        pred, z = project(X, R, t)
        inl = (np.linalg.norm(pred - x, axis=1) < thresh) & (z > 0)
        if inl.sum() > best_inl.sum():
            if inl.sum() >= 6:
                R, t = refine_pose(R, t, X[inl], x[inl], iters=5, huber=thresh)
                pred, z = project(X, R, t)
                lo = (np.linalg.norm(pred - x, axis=1) < thresh) & (z > 0)
                if lo.sum() >= inl.sum():
                    inl = lo
            best, best_inl = (R, t), inl
    if best is None or best_inl.sum() < 6:
        return None, best_inl
    R, t = refine_pose(best[0], best[1], X[best_inl], x[best_inl], huber=thresh / 2)
    return (R, t), best_inl
