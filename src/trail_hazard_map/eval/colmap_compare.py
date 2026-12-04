import shutil
import subprocess
from pathlib import Path

import numpy as np

from trail_hazard_map.geometry.camera import rotation_angle_deg


def quat_to_matrix(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_images(path):
    lines = [l for l in Path(path).read_text().splitlines() if not l.startswith("#")]
    poses = {}
    for line in lines[0::2]:
        p = line.split()
        if len(p) < 10:
            continue
        poses[Path(p[9]).stem] = (quat_to_matrix(np.array(p[1:5], float)), np.array(p[5:8], float))
    return poses


def run_colmap(paths, camera, work):
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    (work / "images").mkdir(parents=True)
    (work / "sparse").mkdir()
    for p in paths:
        shutil.copy(p, work / "images" / Path(p).name)
    db = str(work / "db.db")
    images = str(work / "images")
    commands = [
        ["colmap", "feature_extractor", "--database_path", db, "--image_path", images, "--ImageReader.single_camera", "1", "--ImageReader.camera_model", "RADIAL", "--ImageReader.camera_params", f"{camera.f},{camera.cx},{camera.cy},{camera.k1},{camera.k2}", "--SiftExtraction.max_num_features", "2500"],
        ["colmap", "exhaustive_matcher", "--database_path", db],
        ["colmap", "mapper", "--database_path", db, "--image_path", images, "--output_path", str(work / "sparse"), "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0"],
    ]
    for c in commands:
        subprocess.run(c, check=True, capture_output=True, timeout=3600)
    models = sorted((work / "sparse").iterdir())
    best = {}
    for m in models:
        subprocess.run(["colmap", "model_converter", "--input_path", str(m), "--output_path", str(m), "--output_type", "TXT"], check=True, capture_output=True)
        poses = read_images(m / "images.txt")
        if len(poses) > len(best):
            best = poses
    shutil.rmtree(work / "images", ignore_errors=True)
    Path(db).unlink(missing_ok=True)
    return best


def relative(pa, pb):
    R = pb[0] @ pa[0].T
    return R, pb[1] - R @ pa[1]


def compare(ours, theirs):
    common = sorted(set(ours) & set(theirs))
    rot, trans = [], []
    for i, a in enumerate(common):
        for b in common[i + 1 :]:
            R1, t1 = relative(ours[a], ours[b])
            R2, t2 = relative(theirs[a], theirs[b])
            rot.append(rotation_angle_deg(R1 @ R2.T))
            cos = t1 @ t2 / (np.linalg.norm(t1) * np.linalg.norm(t2) + 1e-12)
            trans.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    if not rot:
        return None
    return {"common": len(common), "pairs": len(rot), "median_rotation_deg": float(np.median(rot)), "median_translation_dir_deg": float(np.median(trans))}
