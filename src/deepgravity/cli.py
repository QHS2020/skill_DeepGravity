"""Command-line interface: ``deepgravity predict --city ... | --bbox ...``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, NoReturn

import click

from . import __version__
from .geocode import AmbiguousCityError, CityNotFoundError, GeocodeError
from .osm import DEFAULT_TILE_DEG
from .overpass import OverpassError
from .pipeline import DEFAULT_YEAR, InputError, run_prediction
from .population import PopulationError


def _fail(error: str, message: str, *, code: int = 1, **extra: Any) -> NoReturn:
    payload: dict[str, Any] = {"error": error, "message": message}
    payload.update(extra)
    click.echo(json.dumps(payload, indent=2, ensure_ascii=False), err=True)
    raise click.exceptions.Exit(code)


def _stderr_progress(message: str) -> None:
    click.echo(f"[deepgravity] {message}", err=True)


def _osm_cache_dir() -> Path:
    override = os.environ.get("DEEPGRAVITY_OSM_CACHE")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    root = Path(base) if base else Path.home() / ".cache"
    return root / "deepgravity" / "osm"


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, "--version", prog_name="deepgravity")
def cli() -> None:
    """DeepGravity mobility probabilities for a city or bounding box."""


@cli.command("predict")
@click.option("--city", metavar="NAME", help="City name to geocode and resolve to an OSM boundary.")
@click.option(
    "--bbox",
    nargs=4,
    type=float,
    metavar="W S E N",
    help="west south east north in degrees (lon/lat).",
)
@click.option("--country", metavar="CC", help="ISO 3166-1 alpha-2 code to constrain --city.")
@click.option("--pick", type=int, metavar="N", help="1-based geocoder candidate when ambiguous.")
@click.option(
    "--year", type=int, default=DEFAULT_YEAR, show_default=True, help="Population year 2015-2030."
)
@click.option(
    "--zones",
    "target_zones",
    type=int,
    default=150,
    show_default=True,
    help="Approximate number of grid cells covering the target area.",
)
@click.option(
    "--cell-km", type=float, default=None, help="Grid cell side in km (overrides --zones)."
)
@click.option(
    "--out",
    "-o",
    "out_dir",
    type=click.Path(path_type=Path),
    default=Path("deepgravity_output"),
    show_default=True,
    help="Output directory for CSV, GeoJSON, plots and summary.",
)
@click.option(
    "--osm-pbf",
    type=click.Path(path_type=Path),
    default=None,
    help="Use a local .osm.pbf extract instead of the Overpass API (best for large cities).",
)
@click.option(
    "--osm-tile-deg",
    type=float,
    default=DEFAULT_TILE_DEG,
    show_default=True,
    help="Overpass query tile size in degrees.",
)
@click.option(
    "--origin",
    metavar="ZONE_ID",
    default=None,
    help="Origin zone used for the map/flow plots (default: most populated zone).",
)
@click.option(
    "--top-n",
    type=int,
    default=10,
    show_default=True,
    help="Top destinations highlighted in the plots.",
)
@click.option(
    "--max-zones",
    type=int,
    default=800,
    show_default=True,
    help="Refuse grids with more zones than this.",
)
@click.option("--device", default="cpu", show_default=True, help="Torch device (e.g. cpu or cuda).")
@click.option("--seed", type=int, default=1234, show_default=True)
def predict_command(
    city: str | None,
    bbox: tuple[float, float, float, float] | None,
    country: str | None,
    pick: int | None,
    year: int,
    target_zones: int,
    cell_km: float | None,
    out_dir: Path,
    osm_pbf: Path | None,
    osm_tile_deg: float,
    origin: str | None,
    top_n: int,
    max_zones: int,
    device: str,
    seed: int,
) -> None:
    """Predict DeepGravity destination probabilities for a city or bbox."""
    try:
        result = run_prediction(
            city=city,
            bbox=bbox,
            country=country,
            pick=pick,
            year=year,
            target_zones=target_zones,
            cell_km=cell_km,
            out_dir=out_dir,
            osm_pbf=osm_pbf,
            osm_tile_deg=osm_tile_deg,
            osm_cache_dir=_osm_cache_dir(),
            origin=origin,
            top_n=top_n,
            max_zones=max_zones,
            device=device,
            seed=seed,
            progress=_stderr_progress,
        )
    except AmbiguousCityError as exc:
        payload = exc.payload()
        _fail("ambiguous_city", payload["message"], code=2, candidates=payload["candidates"])
    except CityNotFoundError as exc:
        _fail("city_not_found", str(exc), code=2)
    except (InputError, ValueError) as exc:
        _fail("invalid_request", str(exc), code=2)
    except FileNotFoundError as exc:
        _fail("not_found", str(exc), code=2)
    except (GeocodeError, OverpassError, PopulationError) as exc:
        _fail("upstream_error", str(exc), code=1)
    click.echo(json.dumps(result.summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    cli()
