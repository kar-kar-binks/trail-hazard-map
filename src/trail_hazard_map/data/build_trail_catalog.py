import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas
import pandas
import pyarrow
from pyarrow import parquet
from pyogrio import open_arrow

from .config_swiss import PROCESSED as processed_directory
from .config_us import US_AOIS as united_states_regions


regional_files = {
    "mattertal": {
        "trail_map": "segments_labeled.gpkg",
        "photo_matches": "matched_ground_truth_conditions.parquet",
        "match_flag": "qc_pass",
    },
    "europe": {
        "trail_map": "osm_segments_europe.gpkg",
        "photo_matches": "photos_matched_segments.parquet",
        "match_flag": "matched",
    },
    "united_states": {
        "trail_map": "us_segments_labeled.gpkg",
        "photo_matches": "us_matched_ground_truth_qc_pass.parquet",
        "match_flag": "qc_pass",
    },
}

saved_weather_columns = ["wx_temp_c", "wx_precip_mm", "wx_snowfall_cm"]

report_columns = ["document_id", "date_start", "title", "conditions", "condition_rating"]

photo_columns = [
    "photo_id", "segment_id", "source", "photo_path", "downloaded", "photo_url", "mapillary_url",
    "media_url", "raw_id", "license", "lat", "lon", "capture_date", "captured_at", "match_dist_m",
    "outing_id", "c2c_document_id",
]

trail_columns = [
    "segment_id", "name", "length_m", "aoi_id", "hiking_region", "countries", "geom_source",
    "swiss_class", "sac_scale", "terrain_class", "terrain_class_source",
]

map_sources = {
    "osm": "OpenStreetMap",
    "usfs": "U.S. Forest Service",
    "nps": "National Park Service",
}

weather_type = pyarrow.struct([
    ("temperature_celsius", pyarrow.float64()),
    ("precipitation_millimeters", pyarrow.float64()),
    ("snowfall_centimeters", pyarrow.float64()),
])

photo_type = pyarrow.struct([
    ("photo_id", pyarrow.string()),
    ("source", pyarrow.string()),
    ("path", pyarrow.string()),
    ("url", pyarrow.string()),
    ("license", pyarrow.string()),
    ("latitude", pyarrow.float64()),
    ("longitude", pyarrow.float64()),
    ("date", pyarrow.date32()),
    ("match_distance_meters", pyarrow.float64()),
    ("weather", weather_type),
])

report_type = pyarrow.struct([
    ("report_id", pyarrow.int64()),
    ("url", pyarrow.string()),
    ("date", pyarrow.date32()),
    ("title", pyarrow.string()),
    ("conditions", pyarrow.string()),
    ("relationship", pyarrow.string()),
    ("weather", weather_type),
])

map_file_metadata = {
    "version": "1.0.0",
    "primary_column": "geometry",
    "columns": {"geometry": {"encoding": "WKB", "geometry_types": []}},
}

catalog_schema = pyarrow.schema([
    ("segment_id", pyarrow.string()),
    ("region", pyarrow.string()),
    ("area_name", pyarrow.string()),
    ("countries", pyarrow.string()),
    ("trail_name", pyarrow.string()),
    ("map_source", pyarrow.string()),
    ("trail_grade", pyarrow.string()),
    ("trail_grade_source", pyarrow.string()),
    ("length_meters", pyarrow.float64()),
    ("latitude", pyarrow.float64()),
    ("longitude", pyarrow.float64()),
    ("geometry", pyarrow.binary()),
    ("photos", pyarrow.list_(photo_type)),
    ("reports", pyarrow.list_(report_type)),
], metadata={b"geo": json.dumps(map_file_metadata).encode()})


def read_saved_rows(path, columns, match_column=None):
    if not path.exists():
        return []

    available_columns = parquet.ParquetFile(path).schema_arrow.names
    selected_columns = []
    for name in columns:
        if name in available_columns:
            selected_columns.append(name)

    filters = None
    if match_column:
        filters = [(match_column, "=", True)]

    return parquet.read_table(path, columns=selected_columns, filters=filters).to_pylist()


def saved_weather(record):
    temperature = record.get("wx_temp_c")
    precipitation = record.get("wx_precip_mm")
    snowfall = record.get("wx_snowfall_cm")

    if temperature is None and precipitation is None and snowfall is None:
        return None

    return {
        "temperature_celsius": temperature,
        "precipitation_millimeters": precipitation,
        "snowfall_centimeters": snowfall,
    }


def record_date(value):
    parsed_date = pandas.to_datetime(value, errors="coerce")
    if pandas.isna(parsed_date):
        return None

    return parsed_date.date()


def read_camptocamp_reports(data_directory):
    path = data_directory / "camptocamp_outings_conditions.parquet"
    if not path.exists():
        path = data_directory / "camptocamp_outings.parquet"

    columns = report_columns + saved_weather_columns
    reports_by_id = {}
    for report in read_saved_rows(path, columns):
        reports_by_id[report["document_id"]] = report

    return reports_by_id


def photo_path(photo, region, data_directory):
    saved_path = photo.get("photo_path")
    if not saved_path or photo.get("downloaded") is False:
        return None

    if region == "united_states":
        return str(Path("data/processed/us_photos") / Path(saved_path).name)

    if Path(saved_path).parent == Path("matched_photos_qc_pass"):
        if (data_directory / saved_path).is_file():
            return str(Path("data/processed") / saved_path)

        image_filename = f"{photo['photo_id']}.jpg"
        if (data_directory.parent / "images" / image_filename).is_file():
            return str(Path("data/images") / image_filename)
        return None

    folder = "data/processed"
    if photo.get("source") == "camptocamp":
        folder = "data/raw"

    return str(Path(folder) / saved_path)


def group_photos_and_reports(photo_matches, match_flag, region, outing_reports):
    columns = photo_columns + saved_weather_columns
    photos_by_segment = {}
    reports_by_segment = {}

    for photo in read_saved_rows(photo_matches, columns, match_flag):
        segment_id = photo["segment_id"]
        if not segment_id:
            continue

        source = photo.get("source")
        url = photo.get("photo_url") or photo.get("mapillary_url") or photo.get("media_url")
        if not url and source == "mapillary" and photo.get("raw_id"):
            url = f"https://www.mapillary.com/app/?pKey={photo['raw_id']}"

        if segment_id not in photos_by_segment:
            photos_by_segment[segment_id] = {}

        photos_by_segment[segment_id][photo["photo_id"]] = {
            "photo_id": photo["photo_id"],
            "source": source,
            "path": photo_path(photo, region, photo_matches.parent),
            "url": url,
            "license": photo.get("license"),
            "latitude": photo.get("lat"),
            "longitude": photo.get("lon"),
            "date": record_date(photo.get("capture_date") or photo.get("captured_at")),
            "match_distance_meters": photo.get("match_dist_m"),
            "weather": saved_weather(photo),
        }

        report_id = photo.get("outing_id") or photo.get("c2c_document_id")
        report = outing_reports.get(report_id)
        if report is None:
            continue

        if segment_id not in reports_by_segment:
            reports_by_segment[segment_id] = {}

        segment_reports = reports_by_segment[segment_id]
        relationship = "nearby_outing"
        if source == "camptocamp":
            relationship = "same_outing"
        elif report_id in segment_reports:
            continue

        segment_reports[report_id] = {
            "report_id": report["document_id"],
            "url": f"https://www.camptocamp.org/outings/{report['document_id']}",
            "date": record_date(report.get("date_start")),
            "title": report.get("title"),
            "conditions": report.get("conditions") or report.get("condition_rating"),
            "relationship": relationship,
            "weather": saved_weather(report),
        }

    return photos_by_segment, reports_by_segment


def write_trail_rows(writer, trail_map, region, photos_by_segment, reports_by_segment):
    united_states_areas = {}
    for area in united_states_regions:
        united_states_areas[area["aoi_id"]] = area["name"]

    row_count = 0

    with open_arrow(trail_map, columns=trail_columns, use_pyarrow=True) as (metadata, batches):
        for batch in batches:
            segments = batch.to_pandas()
            map_lines = segments.pop(metadata["geometry_name"])
            geometry = geopandas.GeoSeries.from_wkb(map_lines, crs=metadata["crs"])

            points = geometry.representative_point().to_crs("OGC:CRS84")
            x = points.x
            y = points.y

            photos = []
            reports = []
            for segment_id in segments["segment_id"]:
                segment_photos = photos_by_segment.get(segment_id, {})
                segment_reports = reports_by_segment.get(segment_id, {})
                photos.append(list(segment_photos.values()))
                reports.append(list(segment_reports.values()))

            result = pandas.DataFrame({
                "segment_id": segments["segment_id"],
                "region": region,
                "trail_name": segments["name"],
                "length_meters": segments["length_m"],
                "latitude": y,
                "longitude": x,
                "geometry": geometry.to_crs("OGC:CRS84").to_wkb(),
                "photos": photos,
                "reports": reports,
            })

            if region == "europe":
                result["map_source"] = "OpenStreetMap"
                result["area_name"] = segments["hiking_region"]
                result["countries"] = segments["countries"]
                result["trail_grade"] = segments["sac_scale"]
                result["trail_grade_source"] = "OpenStreetMap"

            elif region == "united_states":
                area_ids = segments["aoi_id"]
                result["map_source"] = segments["geom_source"].map(map_sources)
                result["area_name"] = area_ids.map(united_states_areas).fillna(area_ids)
                result["countries"] = "United States"
                result["trail_grade"] = segments["terrain_class"]
                result["trail_grade_source"] = segments["terrain_class_source"]

            else:
                result["map_source"] = "OpenStreetMap"
                result["area_name"] = "Mattertal"
                result["countries"] = "Switzerland"
                result["trail_grade"] = segments["swiss_class"]
                result["trail_grade_source"] = "swisstopo"

            result.loc[result["trail_grade"].isna(), "trail_grade_source"] = None
            table = pyarrow.Table.from_pandas(result, schema=catalog_schema, preserve_index=False)
            writer.write_table(table)
            row_count += len(result)

    return row_count


def build_trail_catalog(data_directory, output_path, regions):
    outing_reports = read_camptocamp_reports(data_directory)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_path.parent) as temporary_directory:
        temporary_path = Path(temporary_directory) / output_path.name

        with parquet.ParquetWriter(temporary_path, catalog_schema) as writer:
            for region in regions:
                files = regional_files[region]
                trail_map = data_directory / files["trail_map"]
                photo_matches = data_directory / files["photo_matches"]

                photos, reports = group_photos_and_reports(
                    photo_matches, files["match_flag"], region, outing_reports,
                )

                row_count = write_trail_rows(writer, trail_map, region, photos, reports)
                print(f"{region}: {row_count:,} segments", flush=True)

        temporary_path.replace(output_path)


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Build a trail catalog from saved maps, photos, and reports.")
    parser.add_argument("--region", choices=regional_files, help="Build one region. The default builds all regions.")
    parser.add_argument("--output", type=Path, help="Path for the GeoParquet file.")
    options = parser.parse_args(arguments)

    if options.region:
        regions = [options.region]
        filename = f"trail_catalog_{options.region}.parquet"
    else:
        regions = regional_files
        filename = "trail_catalog.parquet"

    output_path = options.output
    if output_path is None:
        output_path = processed_directory / filename

    build_trail_catalog(processed_directory, output_path, regions)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
