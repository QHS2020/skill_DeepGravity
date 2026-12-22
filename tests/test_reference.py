import json
import math

import numpy as np
import pytest

from deepgravity.inputs import (
    FEATURE_NAMES,
    INPUT_WIDTH,
    build_node_features,
    predict_probabilities,
    reference_distance,
)
from deepgravity.model import FEATURE_SCHEMA_PATH, load_model


def test_checkpoint_matches_reference_predictions(reference_fixture):
    zones = reference_fixture["zones"]
    ids = [zone["id"] for zone in zones]
    population = {zone["id"]: zone["population"] for zone in zones}
    features = {zone["id"]: zone["features"] for zone in zones}
    centroids = {zone["id"]: zone["centroid"] for zone in zones}

    assert reference_fixture["feature_names"] == FEATURE_NAMES
    model = load_model()
    assert sum(parameter.numel() for parameter in model.parameters()) == 455041

    node_features = build_node_features(ids, population, features)
    assert all(len(vector) == 19 for vector in node_features.values())
    assert INPUT_WIDTH == 39

    probabilities = predict_probabilities(model, ids, node_features, centroids)
    assert probabilities.shape == (191, 191)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)

    assert reference_fixture["reference_destinations"] == ids
    worst = 0.0
    for origin, expected in zip(
        reference_fixture["reference_origins"],
        reference_fixture["reference_probabilities"],
        strict=True,
    ):
        index = ids.index(origin)
        worst = max(worst, float(np.max(np.abs(probabilities[index] - np.array(expected)))))
    assert worst < 1e-5


def test_feature_names_match_shipped_schema():
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["feature_order"] == FEATURE_NAMES
    assert len(FEATURE_NAMES) == 18


def test_reference_distance_matches_reference_convention(reference_fixture):
    zones = reference_fixture["zones"]
    first = zones[0]["centroid"]
    second = zones[-1]["centroid"]
    assert reference_distance(first, first) == 0.0
    assert reference_distance(first, second) == pytest.approx(
        reference_distance(second, first), rel=1e-12
    )

    def expected(first_point, second_point):
        a_lat, a_lng = (value * math.pi / 180.0 for value in first_point)
        b_lat, b_lng = (value * math.pi / 180.0 for value in second_point)
        dlat, dlng = a_lat - b_lat, a_lng - b_lng
        inner = (
            math.sin(dlat / 2.0) ** 2
            + math.cos(a_lat) * math.cos(b_lat) * math.sin(dlng / 2.0) ** 2
        )
        return 6371.01 * 2.0 * math.asin(math.sqrt(inner))

    assert reference_distance(first, second) == pytest.approx(expected(first, second), rel=1e-12)

    # The reference treats [lon, lat] as (lat, lng); a true haversine differs.
    a_lon, a_lat = map(math.radians, first)
    b_lon, b_lat = map(math.radians, second)
    true_inner = (
        math.sin((b_lat - a_lat) / 2.0) ** 2
        + math.cos(a_lat) * math.cos(b_lat) * math.sin((b_lon - a_lon) / 2.0) ** 2
    )
    true_distance = 6371.01 * 2.0 * math.asin(math.sqrt(true_inner))
    assert abs(reference_distance(first, second) - true_distance) > 1.0
