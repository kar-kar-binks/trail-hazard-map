from pathlib import Path

from trail_hazard_map.data.ingest_mapillary import ingest_mapillary
from trail_hazard_map.data.ingest_osm_segments import ingest_osm_segments
from trail_hazard_map.data.ingest_swiss_trails import ingest_swiss_trails
from trail_hazard_map.data.io_util import read_table
from trail_hazard_map.data.join_labels import join_labels
from trail_hazard_map.data.match_photos import match_photos
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def build_ground_truth(force=False, refetch_raw=False, use_demo_photos=True):
    ensure_dirs()
    swiss = ingest_swiss_trails(force=refetch_raw)
    segs = ingest_osm_segments(force=refetch_raw)
    labeled = join_labels(swiss_path=swiss, segments_path=segs, force=force or refetch_raw)
    ingest_mapillary(force=force or refetch_raw)
    gt = match_photos(
        segments_path=Path(str(labeled)).with_suffix(".gpkg"),
        use_demo_if_empty=use_demo_photos,
        force=force or refetch_raw,
    )

    seg_df = read_table(Path(labeled))
    gt_df = read_table(Path(gt))
    n = len(seg_df)
    n_lab = int(seg_df["label_swiss"].notna().sum())
    report = {
        "swiss_trails": str(swiss),
        "segments": str(segs),
        "segments_labeled": str(labeled),
        "ground_truth": str(gt),
        "n_segments": n,
        "n_segments_labeled_swiss": n_lab,
        "pct_segments_labeled": round(100.0 * n_lab / max(n, 1), 2),
        "n_label_conflicts": int(seg_df["label_conflict"].fillna(False).sum()),
        "n_photos": len(gt_df),
        "n_photos_qc_pass": int(gt_df["qc_pass"].sum()) if len(gt_df) else 0,
    }
    write_manifest("build_ground_truth", **report)
    print("Swiss Valais ground-truth build complete")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return report


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="build-ground-truth")
    ap.add_argument("--force", action="store_true", help="rebuild joins/matches; reuse cached OSM/swiss downloads")
    ap.add_argument("--refetch-raw", action="store_true", help="re-download swiss zip and Overpass OSM extract")
    ap.add_argument("--no-demo-photos", action="store_true")
    args = ap.parse_args(argv)
    build_ground_truth(
        force=args.force,
        refetch_raw=args.refetch_raw,
        use_demo_photos=not args.no_demo_photos,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
