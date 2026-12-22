"""End-to-end pipeline: target area -> zones -> population/OSM -> checkpoint -> outputs."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from shapely.geometry import mapping

from .areas import (
    DEFAULT_TARGET_ZONES,
    MAX_ZONES_DEFAULT,
    Zone,
    bbox_polygon,
    find_city_boundary,
    grid_zones,
    point_fallback_bbox,
    zone_bounds,
)
from .geocode import (
    GeocoderLike,
    PhotonGeocoder,
    select_candidate,
)
from .inputs import (
    FEATURE_NAMES,
    INPUT_WIDTH,
    build_node_features,
    build_probability_frame,
    predict_probabilities,
)
from .model import DEFAULT_CHECKPOINT, DeepGravityNet, load_model
from .osm import DEFAULT_TILE_DEG, compute_features_from_pbf, compute_features_overpass
from .overpass import OverpassClient, OverpassLike, default_urls
from .plots import plot_all
from .population import PopulationClientLike, WorldPopClient

DEFAULT_YEAR = 2020
MIN_YEAR = 2015
MAX_YEAR = 2030
POPULATION_CITATION = (
    "WorldPop R2025A v1 (Global2, 100 m), DOI 10.5258/SOTON/WP00839 "
    "(https://hub.worldpop.org/doi/10.5258/SOTON/WP00839), CC BY 4.0"
)
MODEL_CITATION = (
    "Simini, Barlacchi, Luca, Pappalardo (2021), A Deep Gravity model for mobility flows "
    "generation, https://www.nature.com/articles/s41467-021-26752-4"
)
OSM_ATTRIBUTION = "© OpenStreetMap contributors, ODbL 1.0"


class InputError(ValueError):
    """Invalid CLI input or unusable target area."""


@dataclass
class PredictionResult:
    output_dir: Path
    probabilities_csv: Path
    zones_geojson: Path
    summary_json: Path
    plot_paths: list[Path]
    summary: dict[str, Any]
    dataframe: Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _progress(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)


def _resolve_target(
    *,
    city: str | None,
    bbox: tuple[float, float, float, float] | None,
    country: str | None,
    pick: int | None,
    geocoder: GeocoderLike,
    overpass: OverpassLike | None,
    notes: list[str],
) -> tuple[Any, dict[str, Any], OverpassLike]:
    if bbox is not None:
        values = tuple(float(value) for value in bbox)
        if len(values) != 4:
            raise InputError("--bbox needs west south east north")
        try:
            target = bbox_polygon(*values)
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        if overpass is None:
            overpass = OverpassClient(
                urls=default_urls(
                    lat=(values[1] + values[3]) / 2.0,
                    lon=(values[0] + values[2]) / 2.0,
                )
            )
        return target, {"source": "bbox", "bbox": list(values)}, overpass

    assert city is not None
    query = city.strip()
    if not query:
        raise InputError("--city must not be empty")
    candidates = geocoder.search(query, country_code=country, limit=5)
    candidate = select_candidate(candidates, query, pick)
    if candidate.lat is None or candidate.lon is None:
        raise InputError("the geocoder returned no coordinates for the selected city")
    notes.append(
        f"geocoded {query!r} to {candidate.display_name!r} "
        f"({candidate.lat:.4f}, {candidate.lon:.4f})"
    )
    if len(candidates) > 1:
        alternatives = [item.display_name for item in candidates if item.index != candidate.index][
            :4
        ]
        note = (
            f"auto-selected candidate {candidate.index} of {len(candidates)} "
            f"({candidate.display_name}); pass --pick N to choose another"
        )
        if alternatives:
            note += " (other matches: " + "; ".join(alternatives) + ")"
        notes.append(note)
    geocoder_info = {
        "display_name": candidate.display_name,
        "name": candidate.name,
        "country_code": candidate.country_code,
        "lat": candidate.lat,
        "lon": candidate.lon,
        "candidate_index": candidate.index,
        "candidate_count": len(candidates),
    }
    if overpass is None:
        overpass = OverpassClient(urls=default_urls(lat=candidate.lat, lon=candidate.lon))
    boundary = find_city_boundary(
        overpass, name=candidate.name or query, lat=candidate.lat, lon=candidate.lon
    )
    if boundary is not None:
        notes.append(
            f"boundary OSM relation {boundary.osm_id} ({boundary.display_name}, "
            f"admin_level={boundary.admin_level})"
        )
        return (
            boundary.geometry,
            {
                "source": boundary.source,
                "display_name": boundary.display_name,
                "osm_id": boundary.osm_id,
                "admin_level": boundary.admin_level,
                "geocoder": geocoder_info,
                "notes": list(boundary.notes),
            },
            overpass,
        )
    fallback = point_fallback_bbox(candidate.lon, candidate.lat)
    notes.append(
        "no administrative boundary relation matched the city name; using an ~11 km box "
        "around the geocoded point (pass --bbox to control the extent)"
    )
    return (
        bbox_polygon(*fallback),
        {
            "source": "point_fallback_bbox",
            "bbox": list(fallback),
            "geocoder": geocoder_info,
            "notes": ["no administrative boundary relation matched the city name"],
        },
        overpass,
    )


def run_prediction(
    *,
    city: str | None = None,
    bbox: tuple[float, float, float, float] | None = None,
    country: str | None = None,
    pick: int | None = None,
    year: int = DEFAULT_YEAR,
    target_zones: int = DEFAULT_TARGET_ZONES,
    cell_km: float | None = None,
    out_dir: str | Path = "deepgravity_output",
    osm_pbf: str | Path | None = None,
    osm_tile_deg: float = DEFAULT_TILE_DEG,
    osm_cache_dir: str | Path | None = None,
    origin: str | None = None,
    top_n: int = 10,
    max_zones: int = MAX_ZONES_DEFAULT,
    device: str = "cpu",
    seed: int = 1234,
    checkpoint: str | Path | None = None,
    geocoder: GeocoderLike | None = None,
    overpass: OverpassLike | None = None,
    population_client: PopulationClientLike | None = None,
    progress: Callable[[str], None] | None = None,
) -> PredictionResult:
    """Run the full DeepGravity pipeline and write CSV/GeoJSON/plots/summary."""
    if bool(city) == bool(bbox):
        raise InputError("pass exactly one of --city or --bbox")
    if not (MIN_YEAR <= year <= MAX_YEAR):
        raise InputError(f"--year must be between {MIN_YEAR} and {MAX_YEAR}")
    if top_n < 1:
        raise InputError("--top-n must be positive")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    notes: list[str] = []
    owns_geocoder = geocoder is None
    owns_overpass = overpass is None
    owns_population = population_client is None
    geocoder_obj: GeocoderLike = geocoder or PhotonGeocoder()
    overpass_obj: OverpassLike | None = overpass
    population_obj: PopulationClientLike = population_client or WorldPopClient()
    try:
        target_geometry, boundary_info, overpass_obj = _resolve_target(
            city=city,
            bbox=bbox,
            country=country,
            pick=pick,
            geocoder=geocoder_obj,
            overpass=overpass_obj,
            notes=notes,
        )

        _progress(progress, "Building grid zones...")
        try:
            zones: list[Zone] = grid_zones(
                target_geometry,
                target_zones=target_zones,
                cell_km=cell_km,
                max_zones=max_zones,
            )
        except ValueError as exc:
            raise InputError(str(exc)) from exc
        _progress(progress, f"  {len(zones)} zones built")

        _progress(progress, f"Fetching WorldPop population for {year}...")
        population = population_obj.batch_population(zones, year)
        zero_zones = sum(1 for value in population.values() if value <= 0)
        if zero_zones:
            notes.append(
                f"{zero_zones} zones have zero WorldPop population; the model input floors "
                "log(population) at log(1e-6)"
            )

        if osm_pbf is not None:
            pbf_path = Path(osm_pbf).expanduser()
            if not pbf_path.is_file():
                raise InputError(f"--osm-pbf not found: {pbf_path}")
            _progress(progress, f"Computing OSM features from {pbf_path.name}...")
            features, osm_stats = compute_features_from_pbf(zones, pbf_path, progress=progress)
        else:
            osm_bbox = zone_bounds(zones)
            _progress(progress, "Fetching OSM features via Overpass...")
            features, osm_stats = compute_features_overpass(
                zones,
                osm_bbox,
                overpass_obj,
                tile_deg=osm_tile_deg,
                progress=progress,
                cache_dir=osm_cache_dir,
            )

        _progress(progress, "Loading checkpoint and predicting probabilities...")
        model: DeepGravityNet = load_model(checkpoint or DEFAULT_CHECKPOINT, device=device)
        zone_ids = [zone.zone_id for zone in zones]
        centroids = {zone.zone_id: zone.centroid for zone in zones}
        node_features = build_node_features(zone_ids, population, features)
        probability_matrix = predict_probabilities(model, zone_ids, node_features, centroids)
        names = {zone.zone_id: zone.name for zone in zones}
        frame = build_probability_frame(zone_ids, probability_matrix, names=names)

        output_dir = Path(out_dir).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        _progress(progress, f"Writing outputs to {output_dir}...")

        probabilities_csv = output_dir / "probabilities.csv"
        frame.to_csv(probabilities_csv, index=False, encoding="utf-8")

        features_csv = output_dir / "features_named.csv"
        feature_frame = {
            "oa_ID": zone_ids,
            **{
                name: [features[zone_id][index] for zone_id in zone_ids]
                for index, name in enumerate(FEATURE_NAMES)
            },
        }
        import pandas as pd

        pd.DataFrame(feature_frame).to_csv(features_csv, index=False, encoding="utf-8")

        population_csv = output_dir / "population.csv"
        pd.DataFrame(
            [
                {
                    "oa_ID": zone.zone_id,
                    "name": zone.name,
                    "population": float(population.get(zone.zone_id, 0.0)),
                    "year": year,
                    "source": "WorldPop API v3 /batch (Global2 R2025A, 100 m)",
                }
                for zone in zones
            ]
        ).to_csv(population_csv, index=False, encoding="utf-8")

        zones_geojson = output_dir / "zones.geojson"
        features_collection = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {
                        "oa_ID": zone.zone_id,
                        "name": zone.name,
                        "population": float(population.get(zone.zone_id, 0.0)),
                        "population_year": year,
                        "area_km2": round(zone.area_km2, 6),
                        "centroid_lon": zone.centroid_lon,
                        "centroid_lat": zone.centroid_lat,
                        **{
                            name: float(features[zone.zone_id][index])
                            for index, name in enumerate(FEATURE_NAMES)
                        },
                    },
                    "geometry": mapping(zone.geometry),
                }
                for zone in zones
            ],
        }
        zones_geojson.write_text(
            json.dumps(features_collection, ensure_ascii=False), encoding="utf-8"
        )

        plot_paths = plot_all(
            zones,
            population,
            frame,
            output_dir,
            origin=origin,
            top_n=top_n,
        )

        checkpoint_path = Path(checkpoint) if checkpoint is not None else DEFAULT_CHECKPOINT
        origin_sums = frame.groupby("origin")["probability"].sum()
        covered_area_km2 = sum(zone.area_km2 for zone in zones)
        summary_path = output_dir / "summary.json"
        notes.append(
            "Predictions are destination probabilities from the New York-trained DeepGravity "
            "checkpoint transferred to this area; they are not calibrated local flow counts."
        )
        notes.append(
            "Zones are a square grid clipped to the target area; zone size and shape influence "
            "the result."
        )
        summary: dict[str, Any] = {
            "status": "ok",
            "input": {
                "city": city,
                "bbox": list(bbox) if bbox is not None else None,
                "country": country,
                "year": year,
            },
            "boundary": boundary_info,
            "zones": {
                "count": len(zones),
                "target_zones": target_zones,
                "cell_km": cell_km,
                "covered_area_km2": round(covered_area_km2, 3),
                "method": "square grid clipped to the target area; cells <10% inside dropped",
            },
            "population": {
                "year": year,
                "source": "WorldPop API v3 /batch (Global2 R2025A, 100 m)",
                "total": float(sum(population.values())),
                "zones_with_zero_population": zero_zones,
            },
            "osm_features": osm_stats,
            "model": {
                "name": "DeepGravity NN_MultinomialRegression",
                "checkpoint": checkpoint_path.name,
                "checkpoint_sha256": _sha256(checkpoint_path),
                "device": str(device),
                "input_width": INPUT_WIDTH,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
            },
            "od": {
                "origins": len(zone_ids),
                "destinations": len(zone_ids),
                "rows": int(len(frame)),
                "probability_sum_min_by_origin": float(origin_sums.min()),
                "probability_sum_max_by_origin": float(origin_sums.max()),
            },
            "plot_origin": origin
            or max(zone_ids, key=lambda zone_id: float(population.get(zone_id, 0.0))),
            "plots": [str(path.name) for path in plot_paths],
            "outputs": {
                "probabilities_csv": str(probabilities_csv),
                "features_csv": str(features_csv),
                "population_csv": str(population_csv),
                "zones_geojson": str(zones_geojson),
                "summary_json": str(summary_path),
                "plots": [str(path) for path in plot_paths],
            },
            "citation": {
                "model": MODEL_CITATION,
                "population": POPULATION_CITATION,
                "osm": OSM_ATTRIBUTION,
            },
            "notes": notes,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        _progress(progress, f"Done: {len(frame)} OD probability rows")
        return PredictionResult(
            output_dir=output_dir,
            probabilities_csv=probabilities_csv,
            zones_geojson=zones_geojson,
            summary_json=summary_path,
            plot_paths=plot_paths,
            summary=summary,
            dataframe=frame,
        )
    finally:
        if owns_geocoder:
            geocoder_obj.close()
        if owns_overpass and overpass_obj is not None:
            overpass_obj.close()
        if owns_population:
            population_obj.close()
