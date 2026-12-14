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
        ],
    )
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--lan", action="store_true")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg["shard"] = tuple(int(v) for v in args.shard.split("/"))
    if args.stage == "fetch":
        from .data.mapillary import fetch

        fetch(cfg)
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
