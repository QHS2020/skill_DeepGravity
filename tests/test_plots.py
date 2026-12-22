import numpy as np
from shapely.geometry import box

from deepgravity.areas import Zone
from deepgravity.inputs import build_probability_frame
from deepgravity.plots import plot_all


def make_zones() -> list[Zone]:
    zones: list[Zone] = []
    index = 1
    for col in range(3):
        for row in range(2):
            x0 = 120.15 + col * 0.01
            y0 = 30.24 + row * 0.01
            zone_id = f"Z{index:04d}"
            zones.append(
                Zone(
                    zone_id=zone_id,
                    name=zone_id,
                    geometry=box(x0, y0, x0 + 0.01, y0 + 0.01),
                    area_m2=1_000_000.0,
                    centroid_lon=x0 + 0.005,
                    centroid_lat=y0 + 0.005,
                )
            )
            index += 1
    return zones


def test_plot_all_writes_four_pngs(tmp_path):
    zones = make_zones()
    ids = [zone.zone_id for zone in zones]
    rng = np.random.default_rng(0)
    raw = rng.random((len(ids), len(ids)))
    raw[np.arange(len(ids)), np.arange(len(ids))] += 2.0
    probabilities = raw / raw.sum(axis=1, keepdims=True)
    frame = build_probability_frame(ids, probabilities)
    population = {zone_id: 1000.0 * (index + 1) for index, zone_id in enumerate(ids)}

    paths = plot_all(zones, population, frame, tmp_path, top_n=2)
    names = [path.name for path in paths]
    assert names == [
        "population.png",
        "origin_probabilities.png",
        "od_flows.png",
        "probability_heatmap.png",
    ]
    for path in paths:
        assert path.exists()
        assert path.stat().st_size > 5000

    # default origin is the most populated zone
    paths_default = plot_all(zones, population, frame, tmp_path / "default", top_n=1)
    assert len(paths_default) == 4

    explicit = plot_all(zones, population, frame, tmp_path / "explicit", origin="Z0002", top_n=2)
    assert len(explicit) == 4


def test_plot_all_rejects_unknown_origin(tmp_path):
    zones = make_zones()
    ids = [zone.zone_id for zone in zones]
    probabilities = np.full((len(ids), len(ids)), 1.0 / len(ids))
    frame = build_probability_frame(ids, probabilities)
    try:
        plot_all(zones, {zone_id: 1.0 for zone_id in ids}, frame, tmp_path, origin="NOPE")
    except ValueError as exc:
        assert "unknown origin" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
