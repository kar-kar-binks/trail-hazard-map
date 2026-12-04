import json
import urllib.error
from pathlib import Path

from .manifest import load
from .mapillary import read_token, request

FIELDS = "computed_rotation,computed_geometry,captured_at,compass_angle"


def fetch_orientation(cfg):
    path = Path(cfg["orientation"])
    known = json.loads(path.read_text()) if path.exists() else {}
    wanted = [p.photo_id for p in load(cfg, only_available=False) if "compass_angle" not in known.get(p.photo_id, {})]
    if not wanted:
        return known
    token = read_token()
    if not token:
        raise SystemExit("Set MAPILLARY_TOKEN to download camera orientations.")
    for n, photo_id in enumerate(wanted):
        try:
            entry = json.loads(request(f"https://graph.mapillary.com/{photo_id}?fields={FIELDS}", token))
            known[photo_id] = {"compass_angle": None, **known.get(photo_id, {}), **entry}
        except (urllib.error.URLError, ValueError, OSError) as e:
            print(photo_id, str(e)[:100])
        if n % 100 == 99:
            path.write_text(json.dumps(known))
    path.write_text(json.dumps(known))
    return known
