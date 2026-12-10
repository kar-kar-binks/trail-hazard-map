import argparse
from pathlib import Path

import yaml


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trail-hazard-map")
    ap.add_argument(
        "stage",
        choices=[
            "fetch",
            "match",
            "classic",
            "traced",
            "sky",
            "register",
            "blind",
            "relative",
            "merge",
            "fuse",
            "evaluate",
            "surface",
            "synthetic",
            "report",
            "app",
            "serve",
            "all",
            "build-gt",
            "build-conditions",
            "build-training",
            "ingest-photos",
            "ingest-osm-aois",
            "match-photos-segments",
            "enrich-photo-weather",
            "build-us",
        ],
    )
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--refetch-raw", action="store_true")
    ap.add_argument("--no-demo-photos", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--netc-pages", type=int, default=400)
    ap.add_argument("--no-unify", action="store_true")
    # ingest-photos
    ap.add_argument("--size", default="MI", choices=("SI", "MI", "BI"))
    ap.add_argument("--max-outings", type=int, default=None)
    ap.add_argument("--max-photos", type=int, default=8000, help="0 = unlimited for C2C photos")
    ap.add_argument("--max-photos-per-outing", type=int, default=3, help="0 = all images on outing")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--countries", nargs="*", default=None)
    ap.add_argument("--skip-c2c", action="store_true")
    ap.add_argument("--mapillary-fill", action="store_true")
    ap.add_argument("--mapillary-max-outings", type=int, default=500)
    ap.add_argument("--mapillary-max-photos", type=int, default=3000)
    ap.add_argument("--mapillary-max-per-outing", type=int, default=5)
    ap.add_argument("--mapillary-countries", nargs="*", default=["Switzerland"])
    ap.add_argument("--assemble", action="store_true")
    # ingest-osm-aois
    ap.add_argument("--rebuild-aois", action="store_true")
    ap.add_argument("--max-aois", type=int, default=None)
    ap.add_argument("--aoi-ids", nargs="*", default=None)
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--match-photos", action="store_true")
    # match-photos-segments
    ap.add_argument("--max-dist-m", type=float, default=25.0)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg["shard"] = tuple(int(v) for v in args.shard.split("/"))
    if args.stage == "fetch":
        from .data.mapillary import fetch

        fetch(cfg)
        return 0
    if args.stage == "build-gt":
        from .data.build_ground_truth import build_ground_truth

        build_ground_truth(
            force=args.force,
            refetch_raw=args.refetch_raw,
            use_demo_photos=not args.no_demo_photos,
        )
        return 0
    if args.stage == "build-conditions":
        from .data.build_conditions import build_conditions

        build_conditions(
            force=args.force,
            fetch_c2c_details=not args.list_only,
            unify=not args.no_unify,
            netc_pages=args.netc_pages,
        )
        return 0
    if args.stage == "build-training":
        from .data.build_training_dataset import build_training_dataset

        build_training_dataset(
            force=args.force,
            fetch_c2c_details=not args.list_only,
            netc_pages=args.netc_pages,
        )
        return 0
    if args.stage == "ingest-photos":
        if not args.skip_c2c:
            from trail_hazard_map.data.ingest_camptocamp_photos import ingest_camptocamp_photos

            ingest_camptocamp_photos(
                force=args.force,
                size=args.size,
                max_outings=args.max_outings,
                max_photos_per_outing=args.max_photos_per_outing,
                max_photos=args.max_photos,
                countries=args.countries,
                resume=not args.no_resume,
            )
        if args.mapillary_fill:
            from trail_hazard_map.data.ingest_mapillary_near_outings import ingest_mapillary_near_outings

            ingest_mapillary_near_outings(
                force=args.force,
                max_outings=args.mapillary_max_outings,
                max_photos_per_outing=args.mapillary_max_per_outing,
                max_photos=args.mapillary_max_photos,
                countries=tuple(args.mapillary_countries or ()),
            )
        if args.assemble:
            from trail_hazard_map.data.assemble_training import assemble_training_samples

            assemble_training_samples(force=True)
        return 0
    if args.stage == "ingest-osm-aois":
        from trail_hazard_map.data.ingest_osm_aois import ingest_osm_aois

        ingest_osm_aois(
            force=args.force,
            max_aois=args.max_aois,
            aoi_ids=args.aoi_ids,
            rebuild_aois=args.rebuild_aois,
            sleep_s=args.sleep,
        )
        if args.match_photos:
            from trail_hazard_map.data.match_photos_segments import match_photos_to_segments

            match_photos_to_segments(force=True)
        return 0
    if args.stage == "match-photos-segments":
        from trail_hazard_map.data.match_photos_segments import match_photos_to_segments

        match_photos_to_segments(force=args.force, max_dist_m=args.max_dist_m)
        return 0
    if args.stage == "enrich-photo-weather":
        from trail_hazard_map.data.enrich_photo_weather import enrich_photo_weather

        enrich_photo_weather(force=True, assemble=args.assemble)
        return 0
    if args.stage == "build-us":
        from trail_hazard_map.data.build_us_dataset import build_us_dataset

        build_us_dataset(
            aoi_ids=args.aoi_ids,
            force=args.force,
            max_download=args.max_photos if args.max_photos > 0 else 25000,
            assemble=not args.no_unify,
        )
        return 0
    if args.stage == "match":
        from .data.match import match

        match(cfg)
        return 0
    if args.stage == "merge":
        from .registration.stage import merge

        merge(cfg)
        return 0
    if args.stage == "serve":
        from .viz.server import serve

        serve(cfg, args.port, args.lan)
        return 0
    from . import pipeline

    ctx = pipeline.Context(cfg)
    if args.stage in ("classic", "traced", "blind"):
        pipeline.register_stage(ctx, args.split, args.stage)
    elif args.stage == "register":
        pipeline.register_stage(ctx, args.split)
    elif args.stage == "relative":
        pipeline.relative_stage(ctx)
    elif args.stage == "sky":
        pipeline.sky_stage(ctx)
    elif args.stage == "fuse":
        pipeline.fuse_stage(ctx, args.split)
    elif args.stage == "evaluate":
        pipeline.evaluate_stage(ctx, args.split)
    elif args.stage == "surface":
        pipeline.surface_stage(ctx)
    elif args.stage == "synthetic":
        pipeline.synthetic_stage(ctx)
    elif args.stage == "report":
        pipeline.report_stage(ctx)
    elif args.stage == "app":
        pipeline.app_stage(ctx)
    else:
        pipeline.run_all(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
