"""Builds the 39-number input of the DeepGravity checkpoint and runs inference.

Input layout for an ordered pair of zones (origin, destination):
``[log(pop_origin), 18 features_origin, log(pop_destination), 18 features_destination, distance]``
where the distance follows the reference implementation's convention (see
:func:`reference_distance`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch

FEATURE_NAMES: list[str] = [
    "commercial_landuse",
    "food_point",
    "food_polygon",
    "health_point",
    "health_polygon",
    "industrial_landuse",
    "main_road_line",
    "natural_landuse",
    "other_road_line",
    "residential_landuse",
    "residential_road_line",
    "retail_landuse",
    "retail_point",
    "retail_polygon",
    "education_point",
    "education_polygon",
    "transport_point",
    "transport_polygon",
]
N_FEATURES = len(FEATURE_NAMES)
INPUT_WIDTH = 2 * (1 + N_FEATURES) + 1  # 39
EARTH_RADIUS_KM = 6371.01


def reference_distance(first: Sequence[float], second: Sequence[float]) -> float:
    """Distance in km exactly as the reference DeepGravity pipeline computes it.

    Centroids are stored as ``[lon, lat]``, but the reference ``earth_distance``
    unpacks its arguments as ``(lat, lng)``.  Matching that convention is
    required to reproduce the reference predictions made with the shipped
    New York checkpoint (see tests/test_reference.py).
    """
    lat1, lng1 = (value * math.pi / 180.0 for value in first[:2])
    lat2, lng2 = (value * math.pi / 180.0 for value in second[:2])
    dlat, dlng = lat1 - lat2, lng1 - lng2
    inner = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, inner))))


def build_node_features(
    zone_ids: Sequence[str],
    population: Mapping[str, float],
    features: Mapping[str, Sequence[float]],
) -> dict[str, list[float]]:
    """Return ``[log(max(pop, 1e-6)), *18 features]`` for every zone (19 values)."""
    node: dict[str, list[float]] = {}
    for zone_id in zone_ids:
        if zone_id not in features:
            raise KeyError(f"missing OSM features for zone {zone_id}")
        vector = [float(value) for value in features[zone_id]]
        if len(vector) != N_FEATURES:
            raise ValueError(f"zone {zone_id} has {len(vector)} features, expected {N_FEATURES}")
        pop = float(population.get(zone_id, 0.0))
        node[zone_id] = [math.log(max(pop, 1e-6)), *vector]
    return node


def build_od_features(
    origins: Sequence[str],
    destinations: Sequence[str],
    node_features: Mapping[str, Sequence[float]],
    centroids: Mapping[str, Sequence[float]],
) -> torch.Tensor:
    """Tensor of shape ``(len(origins), len(destinations), 39)``."""
    rows: list[list[list[float]]] = []
    for origin in origins:
        origin_node = node_features[origin]
        origin_centroid = centroids[origin]
        rows.append(
            [
                [
                    *origin_node,
                    *node_features[destination],
                    reference_distance(origin_centroid, centroids[destination]),
                ]
                for destination in destinations
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


def predict_probabilities(
    model: torch.nn.Module,
    zone_ids: Sequence[str],
    node_features: Mapping[str, Sequence[float]],
    centroids: Mapping[str, Sequence[float]],
    *,
    batch_size: int = 32,
) -> np.ndarray:
    """Return the ``len(zone_ids) x len(zone_ids)`` row-stochastic probability matrix."""
    ids = list(zone_ids)
    n = len(ids)
    device = next(model.parameters()).device
    result = np.zeros((n, n), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = ids[start : start + batch_size]
            features = build_od_features(batch, ids, node_features, centroids)
            logits = model(features.to(device)).squeeze(-1)
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
            result[start : start + len(batch)] = probabilities
    return result


def build_probability_frame(
    zone_ids: Sequence[str],
    probabilities: np.ndarray,
    *,
    names: Mapping[str, str] | None = None,
    tile_id: str = "AREA",
) -> pd.DataFrame:
    """Long-format table with one row per origin-destination pair."""
    ids = list(zone_ids)
    rows: list[dict[str, object]] = []
    for origin_index, origin in enumerate(ids):
        origin_probabilities = probabilities[origin_index]
        order = np.argsort(-origin_probabilities, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        for destination_index, destination in enumerate(ids):
            rows.append(
                {
                    "tile": tile_id,
                    "origin": origin,
                    "origin_name": (names or {}).get(origin, origin),
                    "destination": destination,
                    "destination_name": (names or {}).get(destination, destination),
                    "probability": float(origin_probabilities[destination_index]),
                    "rank_within_origin": int(ranks[destination_index]),
                }
            )
    return pd.DataFrame(rows)
