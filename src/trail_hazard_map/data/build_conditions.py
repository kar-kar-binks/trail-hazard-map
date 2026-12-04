from trail_hazard_map.data.assemble_training import assemble_training_samples
from trail_hazard_map.data.enrich_outings import enrich_camptocamp_outings
from trail_hazard_map.data.ingest_camptocamp import ingest_camptocamp
from trail_hazard_map.data.ingest_netc import ingest_netc
from trail_hazard_map.data.ingest_slf_danger import ingest_slf_danger
from trail_hazard_map.data.join_conditions import join_conditions
from trail_hazard_map.data.paths import ensure_dirs, write_manifest


def build_conditions(force=False, fetch_c2c_details=True, unify=True, netc_pages=400):
    ensure_dirs()
    c2c = ingest_camptocamp(force=force, fetch_details=fetch_c2c_details)
    danger = ingest_slf_danger(force=force)
    outings = enrich_camptocamp_outings(c2c_path=c2c, danger_path=danger, force=force)
    netc = ingest_netc(force=force, max_pages=netc_pages)
    joined = join_conditions(c2c_path=c2c, danger_path=danger, force=force)
    report = {
        "camptocamp": str(c2c),
        "slf_danger": str(danger),
        "camptocamp_conditions": str(outings),
        "netc": str(netc),
        "matched_conditions": str(joined),
    }
    if unify:
        unified = assemble_training_samples(force=True)
        report["training_samples"] = unified.get("out")
        report["n_training_samples"] = unified.get("n_samples")
    write_manifest("build_conditions", **{k: v for k, v in report.items() if v is not None})
    print("Weather-condition labels build complete")
    for k, v in report.items():
        print(f"  {k}: {v}")
    return report


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="build-conditions")
    ap.add_argument("--force", action="store_true", help="re-download and rebuild outputs")
    ap.add_argument(
        "--list-only",
        action="store_true",
        help="Camptocamp list metadata only (skip weather/conditions detail pages)",
    )
    ap.add_argument("--netc-pages", type=int, default=400, help="NETC index pages to scrape (~50 reports/page)")
    ap.add_argument("--no-unify", action="store_true", help="skip unified training_samples table")
    args = ap.parse_args(argv)
    build_conditions(
        force=args.force,
        fetch_c2c_details=not args.list_only,
        unify=not args.no_unify,
        netc_pages=args.netc_pages,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
