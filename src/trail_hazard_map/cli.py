import argparse
import sys
from pathlib import Path

import yaml


def load_config(path):
    return yaml.safe_load(Path(path).read_text())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="trail-hazard-map")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--config", default="config.yaml")
    d.add_argument("--out", default=None)
    g = sub.add_parser("build-gt")
    g.add_argument("--force", action="store_true", help="rebuild joins/matches; reuse cached OSM/swiss downloads")
    g.add_argument("--refetch-raw", action="store_true", help="re-download swiss zip and Overpass OSM extract")
    g.add_argument("--no-demo-photos", action="store_true")
    c = sub.add_parser(
        "build-conditions",
        help="Expand condition grades (Camptocamp multi-country + NETC) + SLF + weather + unified training table",
    )
    c.add_argument("--force", action="store_true", help="re-download and rebuild condition outputs")
    c.add_argument(
        "--list-only",
        action="store_true",
        help="Camptocamp list metadata only (skip weather/conditions detail pages)",
    )
    c.add_argument("--netc-pages", type=int, default=400, help="New England trail-condition index pages")
    c.add_argument("--no-unify", action="store_true", help="skip unified training_samples table")
    t = sub.add_parser("build-training", help="Build unified training_samples table from all sources")
    t.add_argument("--force", action="store_true")
    t.add_argument("--list-only", action="store_true")
    t.add_argument("--netc-pages", type=int, default=400)
    r = sub.add_parser("run")
    r.add_argument("--trail")
    r.add_argument("--area")
    r.add_argument("--images")
    r.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    if args.cmd == "demo":
        from trail_hazard_map.demo.pipeline import run_demo

        cfg = load_config(args.config)
        run_demo(cfg, args.out or Path(cfg["out_dir"]) / "demo")
        return 0
    if args.cmd == "build-gt":
        from trail_hazard_map.data.build_ground_truth import build_ground_truth

        build_ground_truth(
            force=args.force,
            refetch_raw=args.refetch_raw,
            use_demo_photos=not args.no_demo_photos,
        )
        return 0
    if args.cmd == "build-conditions":
        from trail_hazard_map.data.build_conditions import build_conditions

        build_conditions(
            force=args.force,
            fetch_c2c_details=not args.list_only,
            unify=not args.no_unify,
            netc_pages=args.netc_pages,
        )
        return 0
    if args.cmd == "build-training":
        from trail_hazard_map.data.build_training_dataset import build_training_dataset

        build_training_dataset(
            force=args.force,
            fetch_c2c_details=not args.list_only,
            netc_pages=args.netc_pages,
        )
        return 0
    print("run needs the GPU stack (Mapillary, VGGT, gsplat, Grounded-SAM-2); not part of the demo build. Use: trail-hazard-map demo", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
