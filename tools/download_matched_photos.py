import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "processed" / "matched_ground_truth_qc_pass.csv"
OUT = ROOT / "data" / "processed" / "matched_photos_qc_pass"
EXISTING = ROOT / "data" / "processed" / "mapillary_thumbs"
MAX_SIDE = 512
JPEG_QUALITY = 85
WORKERS = 3


def _save_image(raw: bytes, dest: Path) -> bool:
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return False
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return dest.exists() and dest.stat().st_size > 1000


def download_one(photo_id: str) -> tuple[str, str]:
    dest = OUT / f"{photo_id}.jpg"
    if dest.exists() and dest.stat().st_size > 1000:
        return photo_id, "exists"
    for src in (EXISTING / f"{photo_id}.jpg", EXISTING / f"{photo_id}_shot.png"):
        if src.exists() and src.stat().st_size > 1000:
            try:
                im = Image.open(src).convert("RGB")
                im.thumbnail((MAX_SIDE, MAX_SIDE))
                dest.parent.mkdir(parents=True, exist_ok=True)
                im.save(dest, format="JPEG", quality=JPEG_QUALITY, optimize=True)
                return photo_id, "copied"
            except Exception:
                pass

    best = {"n": 0, "b": None}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 800, "height": 600})

        def on_resp(resp):
            try:
                ct = (resp.headers or {}).get("content-type", "")
                url = resp.url.lower()
                if any(x in url for x in ("icon", "logo", "sprite", "favicon", "emoji", "svg")):
                    return
                if not (
                    "image" in ct
                    or "fbcdn" in url
                    or "scontent" in url
                    or url.endswith((".jpg", ".jpeg", ".webp", ".png"))
                ):
                    return
                body = resp.body()
                if not body or len(body) < 8000:
                    return
                if len(body) > best["n"]:
                    try:
                        Image.open(io.BytesIO(body)).convert("RGB")
                    except Exception:
                        return
                    best["n"] = len(body)
                    best["b"] = body
            except Exception:
                return

        page.on("response", on_resp)
        page.goto(
            f"https://www.mapillary.com/app/?pKey={photo_id}&focus=photo",
            wait_until="domcontentloaded",
            timeout=90000,
        )
        for _ in range(48):
            page.wait_for_timeout(250)
            if best["n"] >= 20000:
                break
        shot = None
        if best["b"] is None or best["n"] < 8000:
            shot = page.screenshot(type="jpeg", quality=80)
        browser.close()

    if best["b"] is not None and _save_image(best["b"], dest):
        return photo_id, "cdn"
    if shot is not None:
        try:
            im = Image.open(io.BytesIO(shot)).convert("RGB")
            w, h = im.size
            crop = im.crop((int(0.08 * w), int(0.12 * h), int(0.92 * w), int(0.88 * h)))
            crop.thumbnail((MAX_SIDE, MAX_SIDE))
            dest.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dest, format="JPEG", quality=JPEG_QUALITY, optimize=True)
            if dest.exists() and dest.stat().st_size > 1000:
                return photo_id, "shot"
        except Exception:
            pass
    return photo_id, "fail"


def main():
    df = pd.read_csv(CSV)
    ids = [str(int(x)) if float(x).is_integer() else str(x) for x in df["photo_id"].tolist()]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"downloading {len(ids)} qc_pass photos -> {OUT}")
    t0 = time.time()
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(download_one, pid): pid for pid in ids}
        done = 0
        for fut in as_completed(futs):
            pid, status = fut.result()
            done += 1
            if status == "fail":
                fail += 1
            else:
                ok += 1
            if done % 25 == 0 or done == len(ids):
                print(f"  {done}/{len(ids)} ok={ok} fail={fail} elapsed={time.time()-t0:.0f}s")
    manifest = df.copy()
    manifest["photo_file"] = manifest["photo_id"].map(lambda x: f"{int(x)}.jpg" if float(x).is_integer() else f"{x}.jpg")
    manifest["photo_path"] = manifest["photo_file"].map(lambda f: f"matched_photos_qc_pass/{f}")
    manifest.to_csv(OUT / "manifest.csv", index=False)
    print(f"done ok={ok} fail={fail} dir={OUT}")


if __name__ == "__main__":
    main()
