import collections
import json
from pathlib import Path

import numpy as np

from trail_hazard_map.geometry.camera import rodrigues
from trail_hazard_map.geometry.sfm import two_view

from .pose import angles, rotation
from .stage import part_name, split_of


def log_rotation(R):
    cosine = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cosine)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-6:
        return axis / 2.0
    if np.pi - theta < 1e-3:
        values, vectors = np.linalg.eigh((R + R.T) / 2.0)
        return vectors[:, -1] * theta
    return axis * theta / (2.0 * np.sin(theta))


def robust_mean(candidates, weights, start, iterations=12, floor=np.radians(0.3)):
    R = start
    for _ in range(iterations):
        deltas = np.array([log_rotation(C @ R.T) for C in candidates])
        w = np.asarray(weights) / np.maximum(np.linalg.norm(deltas, axis=1), floor)
        step = (w[:, None] * deltas).sum(0) / w.sum()
        R = rodrigues(step) @ R
        if np.linalg.norm(step) < 1e-7:
            break
    return R


def average_rotations(nodes, edges, anchors, rounds=40):
    links = collections.defaultdict(list)
    for a, b, relative, weight in edges:
        links[b].append((a, relative, weight))
        links[a].append((b, relative.T, weight))
    estimate, hops = {}, {}
    frontier = sorted((n for n in nodes if n in anchors), key=lambda n: -anchors[n][1])
    for n in frontier:
        estimate[n], hops[n] = anchors[n][0], 0
    queue = collections.deque(frontier)
    while queue:
        n = queue.popleft()
        for other, relative_to_n, _ in links[n]:
            if other not in estimate:
                estimate[other] = relative_to_n.T @ estimate[n]
                hops[other] = hops[n] + 1
                queue.append(other)
    for _ in range(rounds):
        for n in nodes:
            if n not in estimate:
                continue
            candidates, weights = [], []
            if n in anchors:
                candidates.append(anchors[n][0])
                weights.append(anchors[n][1])
            for other, relative, weight in links[n]:
                if other in estimate:
                    candidates.append(relative @ estimate[other])
                    weights.append(weight)
            if candidates:
                estimate[n] = robust_mean(candidates, weights, estimate[n])
    return estimate, hops


def walks(ctx):
    orientation = json.loads(Path(ctx.cfg["orientation"]).read_text())
    groups = collections.defaultdict(list)
    for p in ctx.photos:
        groups[p.sequence].append(p)
    for photos in groups.values():
        photos.sort(key=lambda p: orientation.get(p.photo_id, {}).get("captured_at", 0))
    return dict(groups)


def relative_rotations(ctx, rng_for, log=print):
    cfg = ctx.cfg
    c = cfg["fuse"]
    index, count = cfg.get("shard", (0, 1))
    folder = Path(cfg["register"]["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    whole = folder / "relative.json"
    done = json.loads(whole.read_text()) if whole.exists() else {}
    path = folder / part_name("relative", index, count)
    if count > 1:
        done = {}
    for n, (name, photos) in enumerate(sorted(walks(ctx).items(), key=lambda kv: (-len(kv[1]), kv[0]))[index::count]):
        if name in done:
            continue
        found = []
        ctx.cache.clear()
        for i, a in enumerate(photos):
            for b in photos[i + 1 : i + 1 + c["reach"]]:
                if np.linalg.norm(a.enu - b.enu) > c["max_distance_m"]:
                    continue
                result = two_view(ctx.view(a), ctx.view(b), cfg, rng_for(cfg, "relative", a.photo_id, b.photo_id))
                if result is not None and result["n_inliers"] >= c["min_inliers"]:
                    found.append([a.photo_id, b.photo_id, result["R"].tolist(), result["n_inliers"]])
            ctx.cache.pop(a.photo_id, None)
        done[name] = found
        path.write_text(json.dumps(done))
        log(f"relative rotations {n + 1}: {name[:8]} {len(found)} pairs among {len(photos)} photos")
    return done


def fuse(ctx, split, rng_for, name="aligned", output="fused", log=print):
    cfg = ctx.cfg
    c = cfg["fuse"]
    folder = Path(cfg["register"]["folder"])
    aligned = json.loads((folder / f"{name}_{split}.json").read_text())
    relative = relative_rotations(ctx, rng_for, log)
    out = {}
    for sequence, photos in walks(ctx).items():
        if split_of(photos[0]) != split:
            continue
        nodes = [p.photo_id for p in photos]
        anchors = {}
        for node in nodes:
            entry = aligned.get(node)
            if entry and entry["score"] >= cfg["register"]["min_score"]:
                R = rotation(*np.radians([entry["yaw"], entry["pitch"], entry["roll"]]))
                anchors[node] = (R, c["anchor_weight"] * entry["score"])
        edges = [(a, b, np.array(R), min(inliers / 100.0, 1.0)) for a, b, R, inliers in relative.get(sequence, [])]
        estimate, hops = average_rotations(nodes, edges, anchors)
        for node, R in estimate.items():
            if hops[node] <= c["max_hops"]:
                yaw, pitch, roll = np.degrees(angles(R))
                out[node] = {"yaw": float(yaw), "pitch": float(pitch), "roll": float(roll), "hops": int(hops[node])}
    (folder / f"{output}_{split}.json").write_text(json.dumps(out))
    log(f"fusion {split}: {len(out)} photos have an orientation")
    return out
