import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image


def encode(array):
    return base64.b64encode(array.tobytes()).decode()


def save_cloud(folder, photo_id, depth, mask, ground, colour, K, camera_height, rng, count=4000):
    ys, xs = np.nonzero(mask)
    z = depth[ys, xs]
    keep = z < np.percentile(z, 93)
    ys, xs, z = ys[keep], xs[keep], z[keep]
    if len(z) > count:
        pick = rng.choice(len(z), count, replace=False)
        ys, xs, z = ys[pick], xs[pick], z[pick]
    P = (np.column_stack([xs, ys, np.ones(len(xs))]) @ np.linalg.inv(K).T) * z[:, None] / camera_height
    data = {
        "xyz": encode(np.clip(np.round(P * 100), -32000, 32000).astype("<i2")),
        "rgb": encode(np.clip(colour[ys, xs] * 255, 0, 255).astype(np.uint8)),
        "ground": encode(ground[ys, xs].astype(np.uint8)),
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{photo_id}.js").write_text(f"window.receiveCloud({json.dumps(photo_id)},{json.dumps(data)});")


def write_app(folder, photos, features, names, predictions, load_image):
    folder = Path(folder)
    (folder / "photos").mkdir(parents=True, exist_ok=True)
    records = []
    for p in photos:
        target = folder / "photos" / f"{p.photo_id}.jpg"
        im = Image.fromarray((load_image(p) * 255).astype(np.uint8))
        im.thumbnail((480, 480))
        im.save(target, quality=80)
        shape = features.get(p.photo_id)
        guess = predictions.get(p.photo_id, {})
        records.append(
            {
                "id": p.photo_id,
                "lat": p.lat,
                "lon": p.lon,
                "seq": p.sequence,
                "label": p.label,
                "geometry": guess.get("geometry"),
                "appearance": guess.get("appearance"),
                "cloud": (folder / "clouds" / f"{p.photo_id}.js").exists() and shape is not None,
                "features": None if shape is None else {str(n).replace("_", " "): round(float(v), 2) for n, v in zip(names, shape)},
            }
        )
    (folder / "data.js").write_text(f"window.PHOTOS={json.dumps(records)};")
    (folder / "index.html").write_text(Path(__file__).with_name("app.html").read_text())
    return records
