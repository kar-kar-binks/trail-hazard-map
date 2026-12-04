import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Photo:
    photo_id: str
    lon: float
    lat: float
    sequence: str
    segment: str
    label: int
    path: Path = None
    enu: np.ndarray = None


def usable_image(path):
    try:
        with Image.open(path) as im:
            g = np.asarray(im.convert("L"), float)
    except OSError:
        return False
    return g.std() > 12.0 and np.mean(g > 245) < 0.9


def to_enu(lon, lat, lon0, lat0):
    return np.array([(lon - lon0) * 111320.0 * np.cos(np.radians(lat0)), (lat - lat0) * 110574.0])


def load(cfg, only_available=True):
    with open(cfg["manifest"]) as f:
        rows = list(csv.DictReader(f))
    lon0 = float(np.mean([float(r["lon"]) for r in rows]))
    lat0 = float(np.mean([float(r["lat"]) for r in rows]))
    photos = []
    for r in rows:
        p = Photo(r["photo_id"], float(r["lon"]), float(r["lat"]), r["sequence_id"], r["segment_id"], int(r["label_swiss"]))
        p.enu = to_enu(p.lon, p.lat, lon0, lat0)
        for d in cfg["image_dirs"]:
            candidate = Path(d) / f"{p.photo_id}.jpg"
            if candidate.exists() and usable_image(candidate):
                p.path = candidate
                break
        photos.append(p)
    return [p for p in photos if p.path is not None] if only_available else photos
