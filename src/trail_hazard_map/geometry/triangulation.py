import numpy as np


def triangulate_two(R1, t1, R2, t2, x1, x2):
    P1 = np.column_stack([R1, t1])
    P2 = np.column_stack([R2, t2])
    A = np.stack(
        [
            x1[:, 0, None] * P1[2] - P1[0],
            x1[:, 1, None] * P1[2] - P1[1],
            x2[:, 0, None] * P2[2] - P2[0],
            x2[:, 1, None] * P2[2] - P2[1],
        ],
        1,
    )
    A /= np.linalg.norm(A, axis=2, keepdims=True) + 1e-12
    _, _, Vt = np.linalg.svd(A)
    X = Vt[:, -1]
    w = np.where(np.abs(X[:, 3]) < 1e-12, 1e-12, X[:, 3])
    return X[:, :3] / w[:, None]


def center(R, t):
    return -R.T @ t


def parallax_deg(X, C1, C2):
    a, b = C1 - X, C2 - X
    cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))
