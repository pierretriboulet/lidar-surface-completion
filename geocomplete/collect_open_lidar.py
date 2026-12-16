"""Collect small, reproducible multi-region samples from the public Open LiDAR Data COPC bucket.

The catalogue is curated from flai-ai/open-lidar-data/README.md. COPC files are
queried remotely (HTTP range requests); only selected 400 m crops are read.
Each source has a distinct region split to avoid geographic leakage.
"""
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests

BUCKET = "https://open-lidar-data.s3.eu-central-1.amazonaws.com"
CATALOG_URL = "https://github.com/flai-ai/open-lidar-data"
DATASETS = [
    dict(site="be_liege", region="be_liege", split="train",
         prefix="data/BE/SPW/LIEGE_2021-2022/copc/", epsg=3812,
         license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/deed.fr",
         attribution="SPW, LiDAR point cloud 2021-2022"),
    dict(site="be_brabant", region="be_brabant", split="train",
         prefix="data/BE/SPW/BRABANT_2021-2022/copc/", epsg=3812,
         license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/deed.fr",
         attribution="SPW, LiDAR point cloud 2021-2022"),
    dict(site="be_namur", region="be_namur", split="train",
         prefix="data/BE/SPW/NAMUR_2021-2022/copc/", epsg=3812,
         license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/deed.fr",
         attribution="SPW, LiDAR point cloud 2021-2022"),
    dict(site="de_geosn", region="de_saxony", split="train",
         prefix="data/DE/GeoSN/lidar_2015-2023/copc/", epsg=25833,
         license="Data licence Germany - attribution (dl-de/by-2-0)",
         license_url="https://www.govdata.de/dl-de/by-2-0",
         attribution="GeoSN"),
    dict(site="ch_swiss_2023", region="switzerland", split="train",
         prefix="data/CH/Swiss_federal_authorities/swisssurface3d_2023/copc/", epsg=2056,
         license="swisstopo free geodata terms",
         license_url="https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices",
         attribution="Federal Office of Topography swisstopo"),
    dict(site="ee_maa_2023", region="estonia", split="val",
         prefix="data/EE/Maa_amet/ALS_2023_tava/copc/", epsg=3301,
         license="Estonian Land Board open data licence",
         license_url="https://geoportaal.maaamet.ee/docs/Avaandmed/Licence-of-open-data-of-Estonian-Land-Board.pdf",
         attribution="Estonian Land Board"),
    dict(site="fi_nls_2023", region="finland", split="val",
         prefix="data/FI/NLS/05p_year_2023/copc/", epsg=3067,
         license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
         attribution="National Land Survey of Finland"),
    dict(site="nl_ahn4", region="nl_ahn4", split="val",
         prefix="data/NL/AHN/AHN4_2020-2022/copc/", epsg=28992,
         license="AHN open data; see source terms", license_url=CATALOG_URL,
         attribution="Actueel Hoogtebestand Nederland (AHN)"),
    dict(site="dk_dhm", region="dk_dhm", split="val",
         prefix="data/DK/SDFI/DHM_2018-2022/copc/", epsg=25832,
         license="Danish free geographical data terms", license_url="https://dataforsyningen.dk/asset/PDF/rettigheder_vilkaar/Vilkaar%20for%20brug%20af%20frie%20geografiske%20data.pdf",
         attribution="Danish Agency for Data Supply and Infrastructure"),
    dict(site="uk_defra_2022", region="uk_defra_2022", split="test",
         prefix="data/UK/DEFRA/LIDAR_2022/copc/", epsg=27700,
         license="Open Government Licence v3.0", license_url="https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/",
         attribution="Environment Agency"),
    dict(site="fr_ign_2021", region="fr_ign_2021", split="test",
         prefix="data/FR/IGN/Lidar_2021/copc/", epsg=2154,
         license="IGN data terms", license_url="https://geoservices.ign.fr/cgu-licences",
         attribution="Institut national de l'information géographique et forestière (IGN)"),
    dict(site="lu_lidar_2019", region="lu_lidar_2019", split="test",
         prefix="data/LU/Gouvernement_LUX/Lidar_2019/copc/", epsg=2169,
         license="CC0 1.0", license_url="https://creativecommons.org/publicdomain/zero/1.0/",
         attribution="Government of Luxembourg"),
    dict(site="es_cnig_2021", region="es_cnig_2021", split="test",
         prefix="data/ES/CNIG/Lidar_2015-2021_epsg25829/copc/", epsg=25829,
         license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
         attribution="Centro Nacional de Información Geográfica (CNIG)"),
    dict(site="ie_dublin_2015", region="dublin_city", split="test",
         prefix="data/IE/NYU_EDU/Dublin_City_2015/copc/", epsg=29902,
         license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
         attribution="Dublin City LiDAR 2015"),
    dict(site="si_clss_2024", region="slovenia", split="test",
         prefix="data/SI/GURS/CLSS_2024/copc/", epsg=3794,
         license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/deed.sl",
         attribution="Surveying and Mapping Authority of the Republic of Slovenia (GURS)"),
]


def parse_s3_keys(xml_bytes):
    root = ET.fromstring(xml_bytes)
    return [node.text for node in root.findall(".//{*}Contents/{*}Key") if node.text]


def list_copc_urls(prefix, limit=30, session=requests):
    """List a bounded number of COPC objects in one public S3 prefix."""
    params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
    keys = []
    token = None
    while len(keys) < limit:
        if token:
            params["continuation-token"] = token
        response = session.get(BUCKET + "/", params=params, timeout=60)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        keys.extend(k for k in parse_s3_keys(response.content)
                    if k.lower().endswith((".copc.laz", ".copc.las", ".laz", ".las")))
        truncated = root.findtext(".//{*}IsTruncated") == "true"
        token = root.findtext(".//{*}NextContinuationToken")
        if not truncated or not token:
            break
    return [BUCKET + "/" + quote(k, safe="/") for k in keys[:limit]]


def rasterize_window(xyz, bounds, crop_m=512, cell_m=2):
    """Build a fixed-origin highest-return DSM; NaN means no point in a cell."""
    size = int(round(crop_m / cell_m))
    if size < 8 or not np.isclose(size * cell_m, crop_m):
        raise ValueError("crop size must be an integer number of cells")
    x0, y0 = bounds
    ix = np.floor((xyz[:, 0] - x0) / cell_m).astype(np.int64)
    iy = np.floor((xyz[:, 1] - y0) / cell_m).astype(np.int64)
    valid = (ix >= 0) & (iy >= 0) & (ix < size) & (iy < size) & np.isfinite(xyz).all(axis=1)
    grid = np.full((size, size), -np.inf, dtype=np.float32)
    np.maximum.at(grid, (iy[valid], ix[valid]), xyz[valid, 2].astype(np.float32))
    grid[~np.isfinite(grid)] = np.nan
    return grid


def resolve_catalog_crs(actual, epsg):
    """Use embedded CRS when present; otherwise rely on the curated project catalogue."""
    from pyproj import CRS
    expected = CRS.from_epsg(epsg)
    if not expected.is_projected or any(
        not np.isclose(axis.unit_conversion_factor, 1.0)
        for axis in expected.axis_info[:2]
    ):
        raise ValueError("catalogue CRS must be projected in metres")
    if actual is not None and actual.to_epsg() != epsg and not actual.equals(expected):
        raise ValueError(f"embedded CRS {actual.to_string()} conflicts with catalogue EPSG:{epsg}")
    return expected, actual is not None


def collect_one(spec, output, crop_m=400, resolution_m=1.0, max_candidates=30,
                min_points=10000, min_coverage=0.15):
    import laspy
    from laspy.copc import Bounds, CopcReader
    from pyproj import CRS

    expected = CRS.from_epsg(spec["epsg"])
    urls = list_copc_urls(spec["prefix"], max_candidates)
    print("S3 candidates for", spec["site"], len(urls), urls[:3], flush=True)
    for url in urls:
        try:
            head = requests.head(url, timeout=30)
            head.raise_for_status()
            with CopcReader.open(url, http_num_threads=4) as reader:
                actual = reader.header.parse_crs()
                try:
                    expected, embedded_crs = resolve_catalog_crs(actual, spec["epsg"])
                except ValueError as exc:
                    print("CRS mismatch:", str(exc), flush=True)
                    continue
                if not embedded_crs:
                    print("COPC has no embedded CRS; using curated catalogue EPSG:",
                          spec["epsg"], flush=True)
                mins = np.asarray(reader.header.mins[:2], dtype=float)
                maxs = np.asarray(reader.header.maxs[:2], dtype=float)
                if np.any(maxs - mins < crop_m):
                    print("Tile too small:", (maxs - mins).tolist(), "crop", crop_m, flush=True)
                    continue
                center = (mins + maxs) / 2
                lower = center - crop_m / 2
                upper = center + crop_m / 2
                bounds = Bounds(mins=lower, maxs=upper)
                points = reader.query(bounds=bounds, resolution=resolution_m)
                if len(points) < min_points or len(points) > 5_000_000:
                    print("Point count outside limits:", len(points), flush=True)
                    continue
                xyz = np.column_stack((points.x, points.y, points.z)).astype(np.float64)
                grid = rasterize_window(xyz, lower, crop_m=crop_m, cell_m=2)
                coverage = float(np.isfinite(grid).mean())
                if coverage < min_coverage:
                    print("Crop too sparse:", coverage, "points", len(points), flush=True)
                    continue
                path = output / (spec["site"] + ".npy")
                np.save(path, grid)
                h = hashlib.sha256(path.read_bytes()).hexdigest()
                source = dict(provider="Flai Open LiDAR Data", catalog=CATALOG_URL,
                              object_url=url, etag=head.headers.get("ETag"),
                              last_modified=head.headers.get("Last-Modified"),
                              content_length=head.headers.get("Content-Length"),
                              license=spec["license"], license_url=spec["license_url"],
                              attribution=spec["attribution"], epsg=spec["epsg"],
                              embedded_crs=embedded_crs,
                              crs_source="COPC header" if embedded_crs else CATALOG_URL,
                              crop_bounds=[float(lower[0]), float(lower[1]),
                                           float(upper[0]), float(upper[1])],
                              copc_resolution_m=resolution_m,
                              queried_points=len(points), coverage=coverage)
                return dict(site=spec["site"], region=spec["region"], split=spec["split"],
                            path=path.name, cell_m=2, raster_sha256=h, source=source)
        except Exception as exc:
            print("Candidate skipped:", url, type(exc).__name__, str(exc)[:240], flush=True)
    raise RuntimeError("No suitable COPC tile found for " + spec["site"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/open-lidar"))
    parser.add_argument("--crop-m", type=int, default=400)
    parser.add_argument("--resolution-m", type=float, default=1.0)
    parser.add_argument("--max-candidates", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-missing", action="store_true", help="Record failures; accept partial catalog with all three splits")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from .training_state import atomic_json
    progress=args.output/"collection-progress.json"
    config=dict(crop_m=args.crop_m,resolution_m=args.resolution_m,max_candidates=args.max_candidates)
    if args.resume and progress.exists():
        state=json.loads(progress.read_text())
        if state["config"]!=config:
            raise ValueError("Collection configuration changed; choose another folder")
        manifest=state["records"]
        for row in manifest:
            if hashlib.sha256((args.output/row["path"]).read_bytes()).hexdigest()!=row["raster_sha256"]:
                raise ValueError("Stored raster checksum mismatch: "+row["site"])
    else:
        if progress.exists() or (args.output/"manifest.json").exists():
            raise FileExistsError("Use --resume or a new output directory")
        manifest=[]
    completed={row["site"] for row in manifest}
    failures={}
    for spec in DATASETS:
        if spec["site"] in completed:
            continue
        print("Collecting", spec["site"], spec["split"], flush=True)
        try:
            record = collect_one(spec, args.output, args.crop_m, args.resolution_m,
                                 args.max_candidates)
        except Exception as exc:
            failures[spec["site"]]=str(exc)
            atomic_json(failures,args.output/"collection-failures.json")
            if not args.allow_missing:
                raise
            print("Collection failed:",spec["site"],str(exc),flush=True)
            continue
        manifest.append(record)
        atomic_json(dict(config=config,records=manifest),progress)
        print(spec["site"], "coverage", round(record["source"]["coverage"], 3),
              "points", record["source"]["queried_points"], flush=True)
    atomic_json(failures,args.output/"collection-failures.json")
    if {r["split"] for r in manifest}!={"train","val","test"}:
        raise RuntimeError("Collection does not contain all splits")
    atomic_json(manifest,args.output/"manifest.json")
    print("Wrote", args.output / "manifest.json")


if __name__ == "__main__":
    main()
