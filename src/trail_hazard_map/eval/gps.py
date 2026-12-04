import numpy as np


def align_rmse(centres, enu):
    G = np.column_stack([enu[:, :2], np.zeros(len(enu))])
    C0, G0 = centres - centres.mean(0), G - G.mean(0)
    U, S, Vt = np.linalg.svd(G0.T @ C0)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = np.sum(S * np.diag(D)) / max(np.sum(C0**2), 1e-12)
    return float(np.sqrt(np.mean(np.sum((scale * C0 @ R.T - G0) ** 2, 1))))


def check(poses, enu_by_id):
    if len(poses) < 3:
        return None
    ids = sorted(poses)
    centres = np.array([-poses[i][0].T @ poses[i][1] for i in ids])
    enu = np.array([enu_by_id[i] for i in ids])
    spread = float(np.sqrt(np.mean(np.sum((enu[:, :2] - enu[:, :2].mean(0)) ** 2, 1))))
    return {"cameras": len(ids), "rmse_m": align_rmse(centres, enu), "spread_m": spread}
