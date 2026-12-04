import numpy as np
from scipy import sparse

from .camera import rodrigues


def _residuals(Rs, ts, X, cam_idx, pt_idx, obs):
    Xc = np.einsum("nij,nj->ni", Rs[cam_idx], X[pt_idx]) + ts[cam_idx]
    z = np.maximum(Xc[:, 2], 1e-6)
    return Xc[:, :2] / z[:, None] - obs, Xc


def _robust_cost(r, huber):
    e = np.linalg.norm(r, axis=1)
    return float(np.sum(np.where(e <= huber, 0.5 * e**2, huber * (e - 0.5 * huber))))


def bundle_adjust(Rs, ts, X, cam_idx, pt_idx, obs, fixed=(0,), iters=25, huber=2e-3):
    Rs, ts, X = np.array(Rs), np.array(ts), np.array(X)
    nc, npts, m = len(Rs), len(X), len(obs)
    free = np.array([i for i in range(nc) if i not in fixed], int)
    slot = -np.ones(nc, int)
    slot[free] = np.arange(len(free))
    lam = 1e-3
    r, Xc = _residuals(Rs, ts, X, cam_idx, pt_idx, obs)
    cost = _robust_cost(r, huber)
    history = [cost]
    for _ in range(iters):
        e = np.linalg.norm(r, axis=1)
        w = np.sqrt(np.where(e <= huber, 1.0, huber / np.maximum(e, 1e-12)))
        z = np.maximum(Xc[:, 2], 1e-6)
        Jp = np.zeros((m, 2, 3))
        Jp[:, 0, 0] = Jp[:, 1, 1] = 1.0 / z
        Jp[:, 0, 2] = -Xc[:, 0] / z**2
        Jp[:, 1, 2] = -Xc[:, 1] / z**2
        Jp *= w[:, None, None]
        Y = Xc - ts[cam_idx]
        S = np.zeros((m, 3, 3))
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = Y[:, 2], -Y[:, 1], Y[:, 0]
        S[:, 1, 0], S[:, 2, 0], S[:, 2, 1] = -Y[:, 2], Y[:, 1], -Y[:, 0]
        Jc = np.concatenate([Jp @ S, Jp], 2)
        Jx = Jp @ Rs[cam_idx]
        rw = r * w[:, None]
        nf = len(free)
        U = np.zeros((nf, 6, 6))
        V = np.zeros((npts, 3, 3))
        gc = np.zeros((nf, 6))
        gp = np.zeros((npts, 3))
        np.add.at(V, pt_idx, np.einsum("nki,nkj->nij", Jx, Jx))
        np.add.at(gp, pt_idx, np.einsum("nki,nk->ni", Jx, rw))
        mask = slot[cam_idx] >= 0
        ci, pi = slot[cam_idx][mask], pt_idx[mask]
        np.add.at(U, ci, np.einsum("nki,nkj->nij", Jc[mask], Jc[mask]))
        np.add.at(gc, ci, np.einsum("nki,nk->ni", Jc[mask], rw[mask]))
        blocks = np.einsum("nki,nkj->nij", Jc[mask], Jx[mask])
        rows = np.broadcast_to((6 * ci[:, None] + np.arange(6))[:, :, None], blocks.shape)
        cols = np.broadcast_to((3 * pi[:, None] + np.arange(3))[:, None, :], blocks.shape)
        W = sparse.csr_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(6 * nf, 3 * npts))
        improved = False
        for _ in range(6):
            Vd = V + lam * (V * np.eye(3)) + 1e-9 * np.eye(3)
            Vinv = np.linalg.inv(Vd)
            Vs = sparse.bsr_matrix((Vinv, np.arange(npts), np.arange(npts + 1)), shape=(3 * npts, 3 * npts))
            WV = (W @ Vs).tocsr()
            A = -(WV @ W.T).toarray()
            for c in range(nf):
                A[6 * c : 6 * c + 6, 6 * c : 6 * c + 6] += U[c] + lam * np.diag(np.diag(U[c])) + 1e-9 * np.eye(6)
            rhs = -(gc.ravel() - WV @ gp.ravel())
            dc = np.linalg.solve(A, rhs).reshape(nf, 6) if nf else np.zeros((0, 6))
            dp = np.einsum("pij,pj->pi", Vinv, -gp - (W.T @ dc.ravel()).reshape(npts, 3))
            R_new, t_new = Rs.copy(), ts.copy()
            for k, c in enumerate(free):
                R_new[c] = rodrigues(dc[k, :3]) @ Rs[c]
                t_new[c] = ts[c] + dc[k, 3:]
            X_new = X + dp
            r_new, Xc_new = _residuals(R_new, t_new, X_new, cam_idx, pt_idx, obs)
            c_new = _robust_cost(r_new, huber)
            if c_new < cost:
                gain = (cost - c_new) / max(cost, 1e-18)
                Rs, ts, X, r, Xc, cost = R_new, t_new, X_new, r_new, Xc_new, c_new
                lam = max(lam * 0.3, 1e-7)
                improved = True
                break
            lam *= 10
        history.append(cost)
        if not improved or gain < 1e-6:
            break
    return Rs, ts, X, history
