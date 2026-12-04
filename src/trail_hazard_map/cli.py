import argparse
from pathlib import Path

import yaml


def main(argv=None):
    from .pipeline import STAGES, Context

    ap = argparse.ArgumentParser(prog="trail-hazard-map")
    ap.add_argument("stage", choices=["fetch", "all", "report"] + list(STAGES))
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.stage == "fetch":
        from .data.mapillary import fetch

        fetch(cfg)
        return 0
    if args.stage == "report":
        from .viz.report_tables import write_tables

        write_tables(cfg)
        return 0
    ctx = Context(cfg)
    for name in STAGES if args.stage == "all" else [args.stage]:
        STAGES[name](ctx)
    if args.stage == "all":
        from .viz.report_tables import write_tables

        write_tables(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
