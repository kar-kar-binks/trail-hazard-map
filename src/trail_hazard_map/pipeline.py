import collections
import json
import time
import zlib
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy import ndimage

from .data.manifest import load
from .eval import colmap_compare, gps
from .features.matching import match
from .features.image import blur_score, gaussian, load_rgb, to_gray
from .features.sift import extract
from .geometry import planesweep as ps
from .geometry.camera import mapillary_camera, undistort
from .geometry.ground import FEATURE_NAMES, analyse
from .geometry.sfm import Reconstruction, View, two_view
from .geometry.triangulation import center
from .learning.classifier import bootstrap_interval, cross_validate, grouped_folds, metrics
from .learning.texture import texture_features
from .viz import app, figures, render


def log(message, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.1f}s] {message}", flush=True)


def rng_for(cfg, *keys):
    return np.random.default_rng([cfg["seed"]] + [zlib.crc32(str(k).encode()) for k in keys])


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2))


def sequences(photos):
    groups = collections.defaultdict(list)
    for p in photos:
        groups[p.sequence].append(p)
    return dict(sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])))


class Context:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = Path(cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.photos = load(cfg)
        self.cache = {}

    def image(self, p):
        rgb = load_rgb(p.path, self.cfg["max_side"])
        return rgb, to_gray(rgb)

    def camera(self, p, width, height):
        meta_file = p.path.with_suffix(".json")
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        return mapillary_camera(width, height, meta, self.cfg["focal_ratio"])

    def view(self, p):
        if p.photo_id not in self.cache:
            _, gray = self.image(p)
            h, w = gray.shape
            f = self.cfg["features"]
            kp, desc = extract(gray, f["max_keypoints"], f["levels"])
            self.cache[p.photo_id] = View(p.photo_id, kp, desc, self.camera(p, w, h), p.enu)
        return self.cache[p.photo_id]


def audit(ctx):
    all_photos = load(ctx.cfg, only_available=False)
    blur = [blur_score(ctx.image(p)[1]) for p in ctx.photos]
    seqs = sequences(ctx.photos)
    report = {
        "labelled_rows": len(all_photos),
        "usable_images": len(ctx.photos),
        "usable_by_label": dict(collections.Counter(p.label for p in ctx.photos)),
        "sequences_with_images": len(seqs),
        "sequences_with_3_or_more": sum(len(v) >= 3 for v in seqs.values()),
        "segments_with_images": len({p.segment for p in ctx.photos}),
        "median_blur_score": float(np.median(blur)),
    }
    save_json(ctx.out / "audit.json", report)
    log(f"audit: {report}")


def reconstruct(ctx):
    results, scenes = [], []
    (ctx.out / "sfm").mkdir(exist_ok=True)
    for name, photos in sequences(ctx.photos).items():
        if len(photos) < 3:
            continue
        ctx.cache.clear()
        views = [ctx.view(p) for p in photos]
        rec = Reconstruction(views, ctx.cfg, rng_for(ctx.cfg, "sfm", name))
        if not rec.run():
            results.append({"sequence": name, "views": len(views), "registered": 0})
            log(f"sfm {name}: no initial pair among {len(views)} views")
            continue
        summary = {"sequence": name, **rec.summary()}
        summary["gps_check"] = gps.check({photos[i].photo_id: rec.poses[i] for i in rec.poses}, {p.photo_id: p.enu for p in photos})
        results.append(summary)
        log(f"sfm {name}: {summary['registered']}/{summary['views']} views, {summary['points']} points, {summary['median_reproj_px']:.2f} px")
        rgbs = [ctx.image(p)[0] for p in photos]
        X = np.array(rec.X)
        colors = np.zeros((len(X), 3))
        for n, tr in enumerate(rec.tracks):
            v, k = next(iter(tr.items()))
            x, y = np.round(views[v].kp[k]).astype(int)
            colors[n] = rgbs[v][min(y, rgbs[v].shape[0] - 1), min(x, rgbs[v].shape[1] - 1)] * 255
        mid = np.median(X, 0)
        spread = np.linalg.norm(X - mid, axis=1)
        keep = spread < np.percentile(spread, 97)
        shown = np.nonzero(keep)[0]
        shown = shown[:: max(1, len(shown) // 4000)]
        figures.write_ply(ctx.out / "sfm" / f"{name}.ply", X[keep], colors[keep])
        poses = {photos[i].photo_id: [rec.poses[i][0].tolist(), rec.poses[i][1].tolist()] for i in rec.poses}
        save_json(ctx.out / "sfm" / f"{name}.json", poses)
        scenes.append(
            {
                "name": f"{name} ({len(rec.poses)} cameras)",
                "sequence": name,
                "points": np.round(X[shown], 3).tolist(),
                "colors": [",".join(str(int(v)) for v in c) for c in colors[shown]],
                "cameras": [{"id": photos[i].photo_id, "C": np.round(center(*rec.poses[i]), 3).tolist(), "label": photos[i].label, "pred": None} for i in sorted(rec.poses)],
                "info": f"{len(X)} points, median reprojection {summary['median_reproj_px']:.2f} px",
            }
        )
    save_json(ctx.out / "sfm.json", results)
    save_json(ctx.out / "scenes.json", scenes)


def compare_colmap(ctx, limit=6):
    rows = []
    seqs = sequences(ctx.photos)
    for name, photos in list(seqs.items())[:limit]:
        pose_file = ctx.out / "sfm" / f"{name}.json"
        if not pose_file.exists():
            continue
        ours = {k: (np.array(v[0]), np.array(v[1])) for k, v in json.loads(pose_file.read_text()).items()}
        h, w = load_rgb(photos[0].path).shape[:2]
        try:
            theirs = colmap_compare.run_colmap([p.path for p in photos], ctx.camera(photos[0], w, h), ctx.out / "colmap" / name)
        except Exception as e:
            rows.append({"sequence": name, "error": str(e)[:200]})
            log(f"colmap {name}: failed ({str(e)[:100]})")
            continue
        row = {"sequence": name, "views": len(photos), "ours_registered": len(ours), "colmap_registered": len(theirs)}
        row.update(colmap_compare.compare(ours, theirs) or {})
        enu = {p.photo_id: p.enu for p in photos}
        row["ours_gps"], row["colmap_gps"] = gps.check(ours, enu), gps.check(theirs, enu)
        rows.append(row)
        log(f"colmap {name}: {row}")
    save_json(ctx.out / "colmap.json", rows)


def halve(gray, K):
    K = K.copy()
    K[:2] *= 0.5
    return gaussian(gray, 0.8)[::2, ::2], K


def resample(gray, source, target):
    flat = undistort(gray, source)
    if abs(source.f - target.f) < 1e-6:
        return flat
    ys, xs = np.mgrid[: gray.shape[0], : gray.shape[1]].astype(float)
    scale = source.f / target.f
    return ndimage.map_coordinates(flat, [(ys - target.cy) * scale + source.cy, (xs - target.cx) * scale + source.cx], order=1, mode="nearest")


def dense_pair(ctx, ref_gray, src_gray, K, tv, rng):
    c = ctx.cfg["planesweep"]
    R, t = tv["R"], tv["t"]
    z = tv["X"][:, 2]
    z = z[z > 0]
    near, far = np.percentile(z, 2) * 0.5, np.percentile(z, 98) * 1.3
    near = max(near, 0.3)
    far = max(far, near * 4)
    planes = ps.depth_planes(near, far, c["planes"])
    options = (c["window"], c["min_score"], c["min_margin"])
    depth, score, mask, _ = ps.sweep(ref_gray, [(src_gray, R, t)], K, planes, *options)
    first = analyse(depth, mask, K, rng)
    if first is not None:
        oriented = ps.oriented_planes(-first["normal"], np.linspace(0.75 * first["d"], 1.25 * first["d"], 25))
        depth2, score2, mask2, _ = ps.sweep(ref_gray, [(src_gray, R, t)], K, oriented, *options)
        better = mask2 & (score2 > score)
        depth = np.where(better, depth2, depth)
        score = np.where(better, score2, score)
        mask = mask | better
    other, _, other_mask, _ = ps.sweep(src_gray, [(ref_gray, R.T, -R.T @ t)], K, planes, *options)
    checked = ps.left_right_mask(depth, mask, K, R, t, other, other_mask, tol=0.15)
    return depth, score, mask, checked


def geometry(ctx, figure_count=6):
    seqs = sequences(ctx.photos)
    features, masks, pair_rows = {}, {}, []
    (ctx.out / "figures").mkdir(exist_ok=True)
    made = 0
    for name, photos in seqs.items():
        ctx.cache.clear()
        for p in photos:
            partners = sorted((np.linalg.norm(p.enu - q.enu), q.photo_id, q) for q in photos if q is not p)
            partners = [q for d, _, q in partners if d <= ctx.cfg["sfm"]["pair_max_m"]][: ctx.cfg["planesweep"]["partners"]]
            rng = rng_for(ctx.cfg, "geometry", p.photo_id)
            best = None
            for q in partners:
                tv = two_view(ctx.view(p), ctx.view(q), ctx.cfg, rng)
                if tv is not None:
                    value = len(tv["matches"]) * min(tv["parallax_deg"], 5.0)
                    if best is None or value > best[0]:
                        best = (value, q, tv)
            row = {"photo": p.photo_id, "sequence": name, "partners_tried": len(partners), "two_view": best is not None}
            if best is not None:
                _, q, tv = best
                row["partner"] = q.photo_id
                rgb, gray = ctx.image(p)
                src = ctx.image(q)[1]
                if src.shape == gray.shape:
                    cam, other_cam = ctx.view(p).cam, ctx.view(q).cam
                    small, K = halve(undistort(gray, cam), cam.K)
                    depth, _, mask, checked = dense_pair(ctx, small, halve(resample(src, other_cam, cam), cam.K)[0], K, tv, rng)
                    use = checked if checked.mean() > 0.08 else mask
                    result = analyse(depth, use, K, rng)
                    row.update({"inliers": tv["n_inliers"], "matches": tv["n_matches"], "parallax_deg": tv["parallax_deg"], "reproj_px": tv["reproj_px"], "depth_coverage": float(mask.mean()), "consistent_coverage": float(checked.mean()), "ground_found": result is not None})
                    if result is not None:
                        features[p.photo_id] = result["features"]
                        masks[p.photo_id] = result["ground_mask"]
                        app.save_cloud(ctx.out / "app" / "clouds", p.photo_id, depth, use, result["ground_mask"], undistort(rgb, cam)[::2, ::2], K, result["camera_height_units"], rng_for(ctx.cfg, "cloud", p.photo_id))
                        if made < figure_count and result["features"][1] > 0.25:
                            figures.depth_panel(ctx.out / "figures" / f"depth_{made}.png", rgb[::2, ::2], depth, use, result["ground_mask"], result["height"])
                            qrgb = ctx.image(q)[0]
                            m = tv["matches"]
                            figures.matches(ctx.out / "figures" / f"matches_{made}.png", rgb, qrgb, ctx.view(p).kp[m[:, 0]], ctx.view(q).kp[m[:, 1]])
                            made += 1
            pair_rows.append(row)
            log(f"  {p.photo_id}: two-view {row['two_view']}, ground {row.get('ground_found', False)}")
        log(f"geometry {name}: {sum(r['sequence'] == name and r.get('ground_found', False) for r in pair_rows)}/{len(photos)} photos with ground geometry")
    save_json(ctx.out / "pairs.json", pair_rows)
    ids = sorted(features)
    np.savez_compressed(ctx.out / "geometry.npz", ids=np.array(ids), features=np.array([features[i] for i in ids]), masks=np.array([np.packbits(masks[i]) for i in ids], dtype=object), shapes=np.array([masks[i].shape for i in ids]), names=np.array(FEATURE_NAMES), allow_pickle=True)


def load_geometry(ctx):
    z = np.load(ctx.out / "geometry.npz", allow_pickle=True)
    out = {}
    for pid, f, m, shape in zip(z["ids"], z["features"], z["masks"], z["shapes"]):
        mask = np.unpackbits(m.astype(np.uint8))[: shape[0] * shape[1]].reshape(shape).astype(bool)
        out[str(pid)] = (f, mask)
    return out


def appearance(ctx):
    from .learning.dino import Dino, global_descriptor, masked_pool, patch_weights

    model = Dino(ctx.cfg)
    log(f"DINOv2 on {model.device}")
    geo = load_geometry(ctx)
    ids, glob, tex, pooled, lower = [], [], [], [], []
    for p in ctx.photos:
        rgb, gray = ctx.image(p)
        cls, patches = model(rgb)
        ids.append(p.photo_id)
        glob.append(global_descriptor(cls, patches))
        tex.append(texture_features(rgb, gray))
        trapezoid = np.zeros(gray.shape)
        trapezoid[gray.shape[0] // 2 :] = 1
        lower.append(masked_pool(patches, patch_weights(trapezoid, model.grid)))
        mask = geo[p.photo_id][1] if p.photo_id in geo else trapezoid
        pooled.append(masked_pool(patches, patch_weights(mask.astype(float), model.grid)))
    np.savez_compressed(ctx.out / "appearance.npz", ids=np.array(ids), glob=np.array(glob), texture=np.array(tex), pooled=np.array(pooled), lower=np.array(lower))
    log(f"appearance features for {len(ids)} photos")


def evaluate(ctx, subset, tables, rng_key):
    y = np.array([p.label for p in subset])
    groups = [p.sequence for p in subset]
    rng = rng_for(ctx.cfg, rng_key)
    folds = grouped_folds(groups, y, ctx.cfg["learning"]["folds"], rng)
    majority = np.zeros(len(y), int)
    for f in np.unique(folds):
        majority[folds == f] = int(np.mean(y[folds != f]) >= 0.5)
    rows = [{"method": "majority class", **metrics(y, majority), "ci95": bootstrap_interval(y, majority, groups, rng)}]
    preds = {}
    for name, blocks in tables.items():
        p = cross_validate(blocks, y, folds, ctx.cfg["learning"]["l2"])
        pred = (p >= 0.5).astype(int)
        preds[name] = pred
        rows.append({"method": name, **metrics(y, pred), "ci95": bootstrap_interval(y, pred, groups, rng)})
    splits = [grouped_folds(groups, y, ctx.cfg["learning"]["folds"], rng_for(ctx.cfg, rng_key, i)) for i in range(ctx.cfg["learning"]["repeats"])]
    for row in rows[1:]:
        scores = [metrics(y, (cross_validate(tables[row["method"]], y, f, ctx.cfg["learning"]["l2"]) >= 0.5).astype(int))["balanced_accuracy"] for f in splits]
        row["split_mean"], row["split_std"] = float(np.mean(scores)), float(np.std(scores))
    rows[0]["split_mean"], rows[0]["split_std"] = 0.5, 0.0
    return rows, preds, folds


def train(ctx):
    geo = load_geometry(ctx)
    z = np.load(ctx.out / "appearance.npz")
    index = {str(i): n for n, i in enumerate(z["ids"])}

    def pick(key, subset):
        return z[key][[index[p.photo_id] for p in subset]]

    everything = ctx.photos
    with_geo = [p for p in ctx.photos if p.photo_id in geo]
    tables_all = {
        "texture (LBP, colour, gradients)": [pick("texture", everything)],
        "DINOv2 whole image": [pick("glob", everything)],
        "DINOv2 lower-half pooled": [pick("lower", everything)],
    }
    G = np.array([geo[p.photo_id][0] for p in with_geo])
    tables_geo = {
        "texture (LBP, colour, gradients)": [pick("texture", with_geo)],
        "DINOv2 whole image": [pick("glob", with_geo)],
        "DINOv2 lower-half pooled": [pick("lower", with_geo)],
        "DINOv2 pooled on 3D ground": [pick("pooled", with_geo)],
        "3D geometry only": [G],
        "DINOv2 whole image + 3D geometry": [pick("glob", with_geo), G],
        "DINOv2 3D ground + 3D geometry": [pick("pooled", with_geo), G],
    }
    rows_all, _, _ = evaluate(ctx, everything, tables_all, "all")
    rows_geo, preds, _ = evaluate(ctx, with_geo, tables_geo, "geo")
    result = {
        "all_photos": {"n": len(everything), "positives": int(sum(p.label for p in everything)), "sequences": len({p.sequence for p in everything}), "rows": rows_all},
        "photos_with_geometry": {"n": len(with_geo), "positives": int(sum(p.label for p in with_geo)), "sequences": len({p.sequence for p in with_geo}), "rows": rows_geo},
    }
    save_json(ctx.out / "results.json", result)
    for key, v in result.items():
        log(f"{key}: n={v['n']} positives={v['positives']}")
        for r in v["rows"]:
            log(f"  {r['method']:36s} bal.acc {r['balanced_accuracy']:.3f} splits {r['split_mean']:.3f}+-{r['split_std']:.3f} [{r['ci95'][0]:.2f},{r['ci95'][1]:.2f}] P {r['precision']:.2f} R {r['recall']:.2f} F1 {r['f1']:.2f}")
    figures.results_chart(ctx.out / "figures" / "results.png", rows_geo)
    save_json(ctx.out / "predictions.json", {p.photo_id: {"geometry": int(preds["3D geometry only"][i]), "appearance": int(preds["DINOv2 whole image"][i])} for i, p in enumerate(with_geo)})
    scenes = json.loads((ctx.out / "scenes.json").read_text())
    lookup = {p.photo_id: int(v) for p, v in zip(with_geo, preds["DINOv2 3D ground + 3D geometry"])}
    for s in scenes:
        for c in s["cameras"]:
            c["pred"] = lookup.get(c["id"])
    figures.write_viewer(ctx.out / "viewer.html", scenes)


def demo(ctx, count=3):
    rows = [r for r in json.loads((ctx.out / "pairs.json").read_text()) if r.get("ground_found")]
    rows.sort(key=lambda r: -(r["consistent_coverage"] * min(r["parallax_deg"], 6.0)))
    lookup = {p.photo_id: p for p in ctx.photos}
    frames, stills, used = [], [], set()
    for r in rows:
        if r["sequence"] in used:
            continue
        used.add(r["sequence"])
        p, q = lookup[r["photo"]], lookup[r["partner"]]
        rng = rng_for(ctx.cfg, "geometry", p.photo_id)
        tv = two_view(ctx.view(p), ctx.view(q), ctx.cfg, rng)
        rgb, gray = ctx.image(p)
        cam, other_cam = ctx.view(p).cam, ctx.view(q).cam
        small, K = halve(undistort(gray, cam), cam.K)
        depth, _, mask, checked = dense_pair(ctx, small, halve(resample(ctx.image(q)[1], other_cam, cam), cam.K)[0], K, tv, rng)
        colour = undistort(rgb, cam)[::2, ::2]
        views = render.orbit(depth, checked if checked.mean() > 0.2 else mask, colour, K)
        frames += [render.side_by_side(colour, v) for v in views]
        stills.append(np.concatenate([render.side_by_side(colour, views[6]), render.side_by_side(colour, views[18])[:, -views[0].shape[1] :]], 1))
        if len(used) == count:
            break
    assets = Path("assets")
    assets.mkdir(exist_ok=True)
    far_field(ctx)
    render.save_gif(assets / "demo.gif", [f[::2, ::2] for f in frames])
    plt.imsave(ctx.out / "figures" / "novel_views.png", np.concatenate(stills, 0))
    log(f"demo: {len(frames)} frames from {len(used)} scenes")


def far_field(ctx, min_distance=100.0):
    best = None
    for name, photos in list(sequences(ctx.photos).items())[:3]:
        for i, a in enumerate(photos):
            for b in photos[i + 1 :]:
                distance = float(np.linalg.norm(a.enu - b.enu))
                if distance < min_distance:
                    continue
                m = match(ctx.view(a).desc, ctx.view(b).desc, ctx.cfg["features"]["ratio"])
                if best is None or len(m) > len(best[2]):
                    best = (a, b, m, distance)
    if best is None:
        return
    a, b, m, distance = best
    figures.matches(ctx.out / "figures" / "far_field.png", ctx.image(a)[0], ctx.image(b)[0], ctx.view(a).kp[m[:, 0]], ctx.view(b).kp[m[:, 1]])
    save_json(ctx.out / "far_field.json", {"matches": int(len(m)), "distance_m": distance})
    log(f"far field: {len(m)} matches between photos {distance:.0f} m apart")


def explorer(ctx):
    z = np.load(ctx.out / "geometry.npz", allow_pickle=True)
    features = {str(i): f.astype(float) for i, f in zip(z["ids"], z["features"])}
    predictions = json.loads((ctx.out / "predictions.json").read_text())
    records = app.write_app(ctx.out / "app", ctx.photos, features, z["names"], predictions, lambda p: ctx.image(p)[0])
    log(f"explorer: {len(records)} photos, {sum(r['cloud'] for r in records)} with 3D, open {ctx.out / 'app' / 'index.html'}")


STAGES = {"audit": audit, "sfm": reconstruct, "colmap": compare_colmap, "geometry": geometry, "appearance": appearance, "train": train, "demo": demo, "app": explorer}
