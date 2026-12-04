import json
from pathlib import Path

import numpy as np

from .fuse import log_rotation
from .pose import rotation
from .stage import split_of


def entry_rotation(entry):
    return rotation(*np.radians([entry["yaw"], entry["pitch"], entry["roll"]]))


def compass_rotation(value):
    return rotation(np.radians(value), 0.0, 0.0)


def method_rotations(cfg, aligned, orientation, ids, threshold):
    compass = {i: compass_rotation(orientation[i]["compass_angle"]) for i in ids if orientation.get(i, {}).get("compass_angle") is not None}
    ours = {i: entry_rotation(aligned[i]) for i in ids if aligned.get(i) and aligned[i]["score"] >= threshold}
    return compass, ours


def pair_errors(pairs, rotations):
    out = []
    for sequence, a, b, relative in pairs:
        if a in rotations and b in rotations:
            predicted = rotations[b] @ rotations[a].T
            out.append((sequence, float(np.degrees(np.linalg.norm(log_rotation(relative @ predicted.T))))))
    return out


def grouped_median(errors, rng, rounds=1000):
    if not errors:
        return None
    groups = sorted({g for g, _ in errors})
    values = {g: np.array([e for h, e in errors if h == g]) for g in groups}
    draws = [np.median(np.concatenate([values[groups[i]] for i in rng.choice(len(groups), len(groups))])) for _ in range(rounds)]
    every = np.array([e for _, e in errors])
    return {
        "n": len(every),
        "walks": len(groups),
        "median": float(np.median(every)),
        "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "within2": float(np.mean(every < 2.0)),
        "within5": float(np.mean(every < 5.0)),
    }


def annotations(folder):
    marks = {}
    for path in sorted(Path(folder).glob("*.json")):
        for photo_id, entries in json.loads(path.read_text()).items():
            marks.setdefault(photo_id, []).extend(entries)
    return marks


def peak_errors(marks, rotations, cameras, groups):
    out = []
    for photo_id, entries in marks.items():
        if photo_id not in rotations or photo_id not in cameras:
            continue
        camera = cameras[photo_id]
        for mark in entries:
            if mark["type"] != "peak":
                continue
            normal = camera.normalize(np.array([[mark["x"], mark["y"]]], float))[0]
            ray = np.array([normal[0], normal[1], 1.0])
            seen = rotations[photo_id].T @ (ray / np.linalg.norm(ray))
            az, el = np.radians(mark["azimuth"]), np.radians(mark["elevation"])
            truth = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
            out.append((groups[photo_id], float(np.degrees(np.arccos(np.clip(seen @ truth, -1, 1))))))
    return out


def evaluate(ctx, split, rng_for, log=print):
    cfg = ctx.cfg
    folder = Path(cfg["register"]["folder"])
    orientation = json.loads(Path(cfg["orientation"]).read_text())
    photos = [p for p in ctx.photos if split_of(p) == split]
    ids = [p.photo_id for p in photos]
    sequence = {p.photo_id: p.sequence for p in photos}
    relative = json.loads((folder / "relative.json").read_text())
    pairs = [(name, a, b, np.array(R)) for name, found in relative.items() for a, b, R, _ in found if a in sequence and b in sequence]
    cameras = {}
    for p in photos:
        _, gray = ctx.image(p)
        cameras[p.photo_id] = ctx.camera(p, gray.shape[1], gray.shape[0])
    marks = annotations(cfg["evaluate"]["annotations"])
    threshold = cfg["register"]["min_score"]
    result = {"split": split, "photos": len(photos), "walks": len(set(sequence.values())), "methods": [], "curve": []}
    variants = [("Phone compass, level camera", None), ("Skyline alignment, colour sky rule", "classic"), ("Traced skyline (dynamic programming), then alignment", "traced"), ("Skyline alignment, learned sky (ours)", "aligned"), ("Learned sky, no compass (ours)", "blind")]
    for label, name in variants:
        path = folder / f"{name}_{split}.json"
        if name is not None and not path.exists():
            continue
        entries = {} if name is None else json.loads(path.read_text())
        compass, ours = method_rotations(cfg, entries, orientation, ids, threshold)
        rotations = compass if name is None else ours
        row = {"method": label, "covered": len(rotations), "consistency": grouped_median(pair_errors(pairs, rotations), rng_for(cfg, "eval", label)), "peaks": grouped_median(peak_errors(marks, rotations, cameras, sequence), rng_for(cfg, "peaks", label))}
        if name is not None:
            matched = {i: R for i, R in compass.items() if i in ours}
            row["compass_same_photos"] = grouped_median(pair_errors(pairs, matched), rng_for(cfg, "same", label))
            row["compass_peaks_same"] = grouped_median(peak_errors(marks, matched, cameras, sequence), rng_for(cfg, "peaks same", label))
        result["methods"].append(row)
    path = folder / f"fused_{split}.json"
    if path.exists():
        fused = {i: entry_rotation(e) for i, e in json.loads(path.read_text()).items()}
        result["methods"].append({"method": "Alignment fused along the walk (ours)", "covered": len(fused), "consistency": None, "peaks": grouped_median(peak_errors(marks, fused, cameras, sequence), rng_for(cfg, "peaks", "fused"))})
    aligned = json.loads((folder / f"aligned_{split}.json").read_text())
    for value in cfg["evaluate"]["thresholds"]:
        _, ours = method_rotations(cfg, aligned, orientation, ids, value)
        errors = pair_errors(pairs, ours)
        result["curve"].append({"threshold": value, "coverage": len(ours) / len(photos), "pairs": len(errors), "median": float(np.median([e for _, e in errors])) if errors else None})
    corrections = [abs(float(np.degrees(np.angle(np.exp(1j * np.radians(e["yaw"] - e["compass"])))))) for e in aligned.values() if e and e["score"] >= threshold and e["compass"] is not None]
    result["compass_correction_median_deg"] = float(np.median(corrections)) if corrections else None
    (folder / f"evaluation_{split}.json").write_text(json.dumps(result, indent=2))
    for row in result["methods"]:
        text = f"{row['method']:40s} covers {row['covered']}"
        for key, title in (("consistency", "pair error"), ("compass_same_photos", "compass on same photos"), ("peaks", "summit error")):
            if row.get(key):
                text += f" | {title} {row[key]['median']:.2f} deg (n={row[key]['n']})"
        log(text)
    for point in result["curve"]:
        log(f"  threshold {point['threshold']}: coverage {point['coverage']:.2f}, pair error {point['median']}, pairs {point['pairs']}")
    return result
