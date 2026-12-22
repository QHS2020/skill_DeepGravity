"""Matplotlib plots mirroring the DeepGravity-Hangzhou example notebook."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

from .areas import Zone, zone_bounds


def _set_fonts() -> None:
    from matplotlib import font_manager

    names = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next(
        (
            name
            for name in (
                "Noto Sans CJK SC",
                "Noto Serif CJK SC",
                "WenQuanYi Micro Hei",
                "Droid Sans Fallback",
            )
            if name in names
        ),
        None,
    )
    plt.rcParams["font.family"] = ["DejaVu Sans"] + ([cjk] if cjk else [])
    plt.rcParams["axes.unicode_minus"] = False


def _geometry_paths(geometry: object) -> list[MplPath]:
    geom_type = getattr(geometry, "geom_type", "")
    if geom_type == "MultiPolygon":
        polygons = list(geometry.geoms)
    elif geom_type == "Polygon":
        polygons = [geometry]
    else:
        return []
    paths: list[MplPath] = []
    for polygon in polygons:
        vertices: list[tuple[float, float]] = []
        codes: list[int] = []
        for ring in [polygon.exterior, *polygon.interiors]:
            coords = list(ring.coords)
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            vertices.extend((float(x), float(y)) for x, y in coords)
            codes.extend(
                [MplPath.MOVETO] + [MplPath.LINETO] * (len(coords) - 2) + [MplPath.CLOSEPOLY]
            )
        paths.append(MplPath(vertices, codes))
    return paths


def _finalize_map_axes(ax: plt.Axes, zones: Sequence[Zone]) -> None:
    west, south, east, north = zone_bounds(list(zones))
    pad_x = max((east - west) * 0.02, 1e-4)
    pad_y = max((north - south) * 0.02, 1e-4)
    ax.set_xlim(west - pad_x, east + pad_x)
    ax.set_ylim(south - pad_y, north + pad_y)
    mean_lat = (south + north) / 2.0
    ax.set_aspect(1.0 / max(math.cos(math.radians(mean_lat)), 1e-3))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")


def _draw_choropleth(
    ax: plt.Axes,
    zones: Sequence[Zone],
    values: Sequence[float] | None,
    *,
    cmap: str,
    norm: Normalize | LogNorm | None = None,
    background: str = "#f4f4f4",
    edgecolor: str = "white",
    linewidth: float = 0.4,
) -> None:
    for index, zone in enumerate(zones):
        if values is None or norm is None:
            color = background
        else:
            value = float(values[index])
            if norm.vmin is not None and value < norm.vmin:
                value = float(norm.vmin)
            color = plt.get_cmap(cmap)(norm(value))
        for path in _geometry_paths(zone.geometry):
            ax.add_patch(PathPatch(path, facecolor=color, edgecolor=edgecolor, linewidth=linewidth))


def _save(fig: plt.Figure, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _rank_marker(ax: plt.Axes, x: float, y: float, rank: int, *, size: float) -> None:
    ax.text(
        x,
        y,
        str(rank),
        fontsize=size,
        ha="center",
        va="center",
        fontweight="bold",
        zorder=8,
        bbox={
            "boxstyle": "circle,pad=0.22",
            "fc": "white",
            "ec": "#333333",
            "lw": 0.5,
            "alpha": 0.95,
        },
    )


def _centroids(zones: Sequence[Zone]) -> dict[str, tuple[float, float]]:
    return {zone.zone_id: (zone.centroid_lon, zone.centroid_lat) for zone in zones}


def plot_population_map(
    zones: Sequence[Zone],
    population: Mapping[str, float],
    output_path: Path,
    *,
    title: str | None = None,
) -> Path:
    """Choropleth of zone population with a log colour scale when values span widely."""
    values = np.array([max(float(population.get(zone.zone_id, 0.0)), 0.0) for zone in zones])
    positive = values[values > 0]
    if positive.size and positive.max() > positive.min():
        use_log = positive.max() / positive.min() > 20
    else:
        use_log = False
    if use_log:
        norm: Normalize | LogNorm = LogNorm(
            vmin=max(float(positive.min()), 1e-12), vmax=float(values.max())
        )
    else:
        low = float(values.min()) if values.size else 0.0
        high = float(values.max()) if values.size else 1.0
        norm = Normalize(vmin=low, vmax=high if high > low else low + 1.0)
    cmap = "YlOrRd"
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    _draw_choropleth(ax, zones, values, cmap=cmap, norm=norm)
    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    fig.colorbar(
        scalar,
        ax=ax,
        fraction=0.035,
        pad=0.02,
        shrink=0.8,
        label="population" + (" (log scale)" if use_log else ""),
    )
    ax.set_title(title or "Population by zone")
    _finalize_map_axes(ax, zones)
    fig.tight_layout()
    return _save(fig, output_path)


def plot_origin_probabilities(
    zones: Sequence[Zone],
    probabilities: pd.DataFrame,
    origin: str,
    output_path: Path,
    *,
    top_n: int = 10,
) -> Path:
    """Destination-probability map for one origin, with a zoomed top-N panel."""
    centroids = _centroids(zones)
    names = {zone.zone_id: zone.name for zone in zones}
    subset = probabilities.loc[probabilities["origin"] == origin]
    series = subset.set_index("destination")["probability"].astype(float)
    values = np.array(
        [max(float(series.get(zone.zone_id, 0.0)), 1e-12) for zone in zones], dtype=float
    )
    vmin = float(values.min())
    vmax = float(values.max())
    norm: Normalize | LogNorm = LogNorm(vmin=vmin, vmax=vmax if vmax > vmin else vmin * 10.0)
    top_ids = list(series.sort_values(ascending=False).head(top_n).index)
    origin_x, origin_y = centroids[origin]
    xs = [centroids[zone_id][0] for zone_id in [origin, *top_ids]]
    ys = [centroids[zone_id][1] for zone_id in [origin, *top_ids]]
    pad_x = max((max(xs) - min(xs)) * 0.25, 0.005)
    pad_y = max((max(ys) - min(ys)) * 0.25, 0.005)
    x0, x1 = min(xs) - pad_x, max(xs) + pad_x
    y0, y1 = min(ys) - pad_y, max(ys) + pad_y

    cmap = "viridis"
    fig, (ax, ax_zoom) = plt.subplots(
        1, 2, figsize=(14, 6.8), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    for target_ax in (ax, ax_zoom):
        _draw_choropleth(target_ax, zones, values, cmap=cmap, norm=norm, linewidth=0.4)
        for rank, zone_id in enumerate(top_ids, start=1):
            x, y = centroids[zone_id]
            _rank_marker(target_ax, x, y, rank, size=4.5 if target_ax is ax else 6.5)
        target_ax.plot(
            [origin_x],
            [origin_y],
            marker="*",
            markersize=16,
            color="#e41a1c",
            markeredgecolor="black",
            linestyle="none",
            zorder=9,
        )
    _finalize_map_axes(ax, zones)
    ax.set_title(f"Destination probabilities from {names.get(origin, origin)} (full area)")
    ax_zoom.set_xlim(x0, x1)
    ax_zoom.set_ylim(y0, y1)
    ax_zoom.set_title(f"Zoom: origin and top-{top_n} destinations")
    scalar = ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    fig.colorbar(
        scalar,
        ax=ax,
        fraction=0.035,
        pad=0.02,
        shrink=0.8,
        label="predicted probability (log scale)",
    )
    fig.tight_layout()
    return _save(fig, output_path)


def plot_od_flows(
    zones: Sequence[Zone],
    probabilities: pd.DataFrame,
    origin: str,
    output_path: Path,
    *,
    top_n: int = 15,
) -> Path:
    """Line map from one origin to its most probable destinations."""
    centroids = _centroids(zones)
    names = {zone.zone_id: zone.name for zone in zones}
    subset = probabilities.loc[
        (probabilities["origin"] == origin) & (probabilities["destination"] != origin)
    ]
    top = subset.nlargest(top_n, "probability")
    origin_x, origin_y = centroids[origin]
    if top.empty:
        top_rows: list[tuple[str, float]] = []
        peak = 1.0
    else:
        top_rows = [
            (str(row.destination), float(row.probability)) for row in top.itertuples(index=False)
        ]
        peak = max(probability for _, probability in top_rows)
    xs = [origin_x] + [centroids[zone_id][0] for zone_id, _ in top_rows]
    ys = [origin_y] + [centroids[zone_id][1] for zone_id, _ in top_rows]
    pad_x = max((max(xs) - min(xs)) * 0.25, 0.005)
    pad_y = max((max(ys) - min(ys)) * 0.25, 0.005)
    x0, x1 = min(xs) - pad_x, max(xs) + pad_x
    y0, y1 = min(ys) - pad_y, max(ys) + pad_y

    fig, (ax, ax_zoom) = plt.subplots(
        1, 2, figsize=(14, 6.8), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    for target_ax in (ax, ax_zoom):
        _draw_choropleth(
            target_ax,
            zones,
            None,
            cmap="Greys",
            norm=None,
            background="#f4f4f4",
            edgecolor="#cccccc",
            linewidth=0.4,
        )
        for rank, (zone_id, probability) in enumerate(top_rows, start=1):
            target_x, target_y = centroids[zone_id]
            linewidth = 0.8 + 8.0 * probability / peak if peak > 0 else 0.8
            target_ax.plot(
                [origin_x, target_x],
                [origin_y, target_y],
                color="#c0392b",
                linewidth=linewidth,
                alpha=0.75,
                zorder=3,
                solid_capstyle="round",
            )
            _rank_marker(target_ax, target_x, target_y, rank, size=4.5 if target_ax is ax else 6.5)
        target_ax.plot(
            [origin_x],
            [origin_y],
            marker="*",
            markersize=16,
            color="#1f77b4",
            markeredgecolor="black",
            linestyle="none",
            zorder=9,
        )
    _finalize_map_axes(ax, zones)
    ax.set_title(f"Top-{top_n} destination links from {names.get(origin, origin)} (full area)")
    ax_zoom.set_xlim(x0, x1)
    ax_zoom.set_ylim(y0, y1)
    ax_zoom.set_title(f"Zoom: origin and top-{top_n} destinations")
    if top_rows and peak > 0:
        handles = [
            Line2D(
                [0],
                [0],
                color="#c0392b",
                alpha=0.75,
                lw=0.8 + 8.0 * probability / peak,
                label=f"p = {probability:.3f}",
            )
            for probability in (peak, peak / 4.0, peak / 16.0)
        ]
        ax.legend(handles=handles, loc="lower left", fontsize=8, title="line width ~ probability")
    fig.tight_layout()
    return _save(fig, output_path)


def plot_probability_heatmap(
    probabilities: pd.DataFrame,
    output_path: Path,
    *,
    title: str = "Destination probabilities",
) -> Path:
    """Log10 heatmap of the origin x destination probability matrix."""
    matrix = probabilities.pivot(index="origin", columns="destination", values="probability")
    values = np.log10(np.maximum(matrix.to_numpy(dtype=float), 1e-12))
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(values, cmap="viridis", interpolation="nearest", aspect="equal")
    ax.set_xlabel("Destination index")
    ax.set_ylabel("Origin index")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="log10(probability)")
    fig.tight_layout()
    return _save(fig, output_path)


def plot_all(
    zones: Sequence[Zone],
    population: Mapping[str, float],
    probabilities: pd.DataFrame,
    output_dir: Path,
    *,
    origin: str | None = None,
    top_n: int = 10,
) -> list[Path]:
    """Write the four reference-style plots and return their paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zone_ids = [zone.zone_id for zone in zones]
    if origin is None:
        origin = max(zone_ids, key=lambda zone_id: float(population.get(zone_id, 0.0)))
    if origin not in centroid_ids(zones):
        raise ValueError(f"unknown origin zone: {origin}")
    names = {zone.zone_id: zone.name for zone in zones}
    return [
        plot_population_map(zones, population, output_dir / "population.png"),
        plot_origin_probabilities(
            zones, probabilities, origin, output_dir / "origin_probabilities.png", top_n=top_n
        ),
        plot_od_flows(
            zones, probabilities, origin, output_dir / "od_flows.png", top_n=max(top_n + 5, 15)
        ),
        plot_probability_heatmap(
            probabilities,
            output_dir / "probability_heatmap.png",
            title=f"Destination probabilities ({names.get(origin, origin)} highlighted)",
        ),
    ]


def centroid_ids(zones: Sequence[Zone]) -> set[str]:
    return {zone.zone_id for zone in zones}
