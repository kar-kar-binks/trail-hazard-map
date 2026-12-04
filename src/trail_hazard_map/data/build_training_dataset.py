"""Ingest all condition sources and assemble unified training_samples."""

from trail_hazard_map.data.assemble_training import assemble_training_samples
from trail_hazard_map.data.enrich_outings import enrich_camptocamp_outings
from trail_hazard_map.data.ingest_camptocamp import ingest_camptocamp
from trail_hazard_map.data.ingest_netc import ingest_netc
from trail_hazard_map.data.ingest_slf_danger import ingest_slf_danger
from trail_hazard_map.data.join_conditions import join_conditions
from trail_hazard_map.data.paths import ensure_dirs


def build_training_dataset(force=False, fetch_c2c_details=True, netc_pages=400):
    ensure_dirs()
    c2c = ingest_camptocamp(force=force, fetch_details=fetch_c2c_details)
    danger = ingest_slf_danger(force=force)
    enrich_camptocamp_outings(c2c_path=c2c, danger_path=danger, force=force)
    ingest_netc(force=force, max_pages=netc_pages)
    join_conditions(c2c_path=c2c, danger_path=danger, force=force)
    return assemble_training_samples(force=True)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="build-training-dataset")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--netc-pages", type=int, default=400)
    args = ap.parse_args(argv)
    build_training_dataset(
        force=args.force,
        fetch_c2c_details=not args.list_only,
        netc_pages=args.netc_pages,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
