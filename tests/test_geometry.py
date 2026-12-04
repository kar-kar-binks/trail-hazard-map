import numpy as np

from trail_hazard_map.geometry import planesweep as ps
from trail_hazard_map.geometry.bundle import bundle_adjust
from trail_hazard_map.geometry.camera import project, rodrigues, rotation_angle_deg
from trail_hazard_map.geometry.epipolar import ransac_essential, recover_pose
from trail_hazard_map.geometry.ground import analyse
from trail_hazard_map.geometry.pnp import ransac_pnp
from trail_hazard_map.geometry.triangulation import triangulate_two


def scene(rng, n=200):
    return np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-2, 2, n), rng.uniform(4, 10, n)])


def pose():
    return rodrigues(np.array([0.02, 0.08, -0.01])), np.array([-0.9, 0.05, 0.2])


def test_essential_recovers_pose_with_outliers():
    rng = np.random.default_rng(0)
    X = scene(rng)
    R, t = pose()
    x1, _ = project(X, np.eye(3), np.zeros(3))
    x2, _ = project(X, R, t)
    x2 = x2 + rng.normal(0, 2e-4, x2.shape)
    x2[:50] = rng.uniform(-0.5, 0.5, (50, 2))
    E, inl = ransac_essential(x1, x2, 2e-3, rng)
    Re, te, _, front = recover_pose(E, x1[inl], x2[inl])
    assert rotation_angle_deg(Re @ R.T) < 0.5
    assert np.degrees(np.arccos(te @ t / np.linalg.norm(t))) < 2.0
    assert front.mean() > 0.98


def test_triangulation_and_pnp():
    rng = np.random.default_rng(1)
    X = scene(rng)
    R, t = pose()
    x1, _ = project(X, np.eye(3), np.zeros(3))
    x2, _ = project(X, R, t)
    assert np.abs(triangulate_two(np.eye(3), np.zeros(3), R, t, x1, x2) - X).max() < 1e-6
    noisy = x2.copy()
    noisy[:60] = rng.uniform(-0.5, 0.5, (60, 2))
    (Rp, tp), inl = ransac_pnp(X, noisy, 3e-3, rng)
    assert rotation_angle_deg(Rp @ R.T) < 0.1 and np.linalg.norm(tp - t) < 0.01
    assert inl[60:].all()


def test_bundle_adjustment_reduces_error():
    rng = np.random.default_rng(2)
    X = scene(rng, 80)
    poses = [(np.eye(3), np.zeros(3)), pose(), (rodrigues(np.array([0.0, 0.15, 0.0])), np.array([-1.8, 0.0, 0.4]))]
    ci = np.repeat(np.arange(3), len(X))
    pi = np.tile(np.arange(len(X)), 3)
    obs = np.concatenate([project(X, R, t)[0] for R, t in poses])
    Rs = [poses[0][0]] + [rodrigues(rng.normal(0, 0.01, 3)) @ R for R, _ in poses[1:]]
    ts = [poses[0][1]] + [t + rng.normal(0, 0.03, 3) for _, t in poses[1:]]
    _, _, _, history = bundle_adjust(Rs, ts, X + rng.normal(0, 0.05, X.shape), ci, pi, obs, iters=40)
    assert history[-1] < 1e-4 * history[0]


def textured(rng, shape):
    from trail_hazard_map.features.image import gaussian

    t = gaussian(rng.random(shape), 1.0)
    return (t - t.min()) / (t.max() - t.min())


def test_plane_sweep_recovers_fronto_plane():
    rng = np.random.default_rng(3)
    K = np.array([[200.0, 0, 80], [0, 200, 60], [0, 0, 1]])
    ref = textured(rng, (120, 160))
    R, t = np.eye(3), np.array([-0.2, 0.0, 0.0])
    _, p = ps.pixel_rays(ref.shape, K)
    H = ps.plane_homography(K, K, R, t, np.array([0, 0, 1.0]), 5.0)
    src, _ = ps.warp(ref, np.linalg.inv(H), p)
    depth, _, mask, _ = ps.sweep(ref, [(src, R, t)], K, ps.depth_planes(2.0, 20.0, 64), window=9, min_score=0.7)
    assert mask.mean() > 0.7
    assert abs(np.median(depth[mask]) - 5.0) < 0.2


def test_ground_analysis_on_flat_ground():
    rng = np.random.default_rng(4)
    K = np.array([[200.0, 0, 80], [0, 200, 60], [0, 0, 1]])
    rays, _ = ps.pixel_rays((120, 160), K)
    depth = np.where(rays[1] > 0.02, 1.6 / np.maximum(rays[1], 0.02), 30.0)
    mask = rays[1] > 0.03
    out = analyse(depth, mask, K, rng)
    assert out["features"][0] < 1.0
    assert out["features"][2] < 0.02
    assert abs(out["camera_height_units"] - 1.6) < 0.05
