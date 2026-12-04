import sqlite3
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
TABLE = "tlm_strassen_strasse"


def download(url, target):
    target = Path(target)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.with_suffix(".zip")
    urllib.request.urlretrieve(url, archive)
    with zipfile.ZipFile(archive) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".gpkg"))
        target.write_bytes(z.read(member))
    archive.unlink()
    return target


def linestring(blob):
    start = 8 + ENVELOPE_BYTES[(blob[3] >> 1) & 7]
    order = "<" if blob[start] == 1 else ">"
    kind, count = struct.unpack(order + "II", blob[start + 1 : start + 9])
    dims = 2 + {0: 0, 1: 1, 2: 1, 3: 2}[kind // 1000]
    values = np.frombuffer(blob, dtype=order + "f8", count=count * dims, offset=start + 9)
    return values.reshape(count, dims)[:, :2]


def point_to_line(point, line):
    a, b = line[:-1], line[1:]
    d = b - a
    s = np.clip(np.sum((point - a) * d, 1) / np.maximum(np.sum(d * d, 1), 1e-12), 0.0, 1.0)
    return float(np.min(np.linalg.norm(a + s[:, None] * d - point, axis=1)))


class Trails:
    def __init__(self, path):
        self.db = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)

    def near(self, east, north, radius):
        query = f"select t.uuid, t.wanderwege, t.geom from rtree_{TABLE}_geom r join {TABLE} t on t.id = r.id where r.maxx >= ? and r.minx <= ? and r.maxy >= ? and r.miny <= ?"
        point = np.array([east, north])
        rows = self.db.execute(query, (east - radius, east + radius, north - radius, north + radius))
        found = [(point_to_line(point, linestring(blob)), kind, uuid) for uuid, kind, blob in rows if kind]
        return sorted(f for f in found if f[0] <= radius)

    def within(self, east, north, radius):
        query = f"select t.wanderwege, t.geom from rtree_{TABLE}_geom r join {TABLE} t on t.id = r.id where r.maxx >= ? and r.minx <= ? and r.maxy >= ? and r.miny <= ?"
        rows = self.db.execute(query, (east - radius, east + radius, north - radius, north + radius))
        return [(kind, linestring(blob)) for kind, blob in rows if kind]


def densify(line, spacing):
    step = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(step)])
    count = max(int(np.ceil(along[-1] / spacing)) + 1, 2)
    wanted = np.linspace(0.0, along[-1], count)
    return np.column_stack([np.interp(wanted, along, line[:, 0]), np.interp(wanted, along, line[:, 1])])
