import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from .manifest import load, usable_image

FIELDS = "id,thumb_1024_url,camera_type,camera_parameters,captured_at,computed_compass_angle,width,height"


def request(url, token=None, timeout=60):
    headers = {"User-Agent": "trail-hazard-map/0.2"}
    if token:
        headers["Authorization"] = f"OAuth {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
        return r.read()


def read_token(env_file=".env"):
    token = os.environ.get("MAPILLARY_TOKEN")
    path = Path(env_file)
    if not token and path.exists():
        for line in path.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "MAPILLARY_TOKEN":
                token = value.strip().strip("'\"")
    return token


def can_read(token):
    reply = request("https://graph.mapillary.com/images?fields=id&limit=1&bbox=8.540,47.376,8.542,47.3775", token)
    return bool(json.loads(reply).get("data"))


def fetch(cfg, limit=None):
    token = read_token()
    if not token:
        raise SystemExit("Set MAPILLARY_TOKEN (free, from mapillary.com/dashboard/developers) and run again.")
    out = Path(cfg["image_dirs"][0])
    out.mkdir(parents=True, exist_ok=True)
    if not can_read(token):
        raise SystemExit("The token is accepted but returns no images. Enable the READ permission for the application on mapillary.com/dashboard/developers, then try again.")
    photos = load(cfg, only_available=False)
    done, failed = 0, []
    for p in photos[:limit]:
        target = out / f"{p.photo_id}.jpg"
        meta_path = out / f"{p.photo_id}.json"
        if target.exists() and meta_path.exists() and usable_image(target):
            done += 1
            continue
        try:
            meta = json.loads(request(f"https://graph.mapillary.com/{p.photo_id}?fields={FIELDS}", token))
            data = request(meta.pop("thumb_1024_url"))
            if data[:2] != b"\xff\xd8":
                raise ValueError("not a JPEG")
            target.write_bytes(data)
            if not usable_image(target):
                target.unlink()
                raise ValueError("blank or placeholder image")
            meta_path.write_text(json.dumps(meta))
            done += 1
        except (urllib.error.URLError, ValueError, KeyError, OSError) as e:
            failed.append((p.photo_id, str(e)[:120]))
    print(f"downloaded or present: {done}, failed: {len(failed)}")
    for pid, err in failed[:10]:
        print(" ", pid, err)
    return done, failed
