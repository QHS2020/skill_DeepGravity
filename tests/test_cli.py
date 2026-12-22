import json
import types

from click.testing import CliRunner

import deepgravity.cli as cli_module
from deepgravity.geocode import AmbiguousCityError, PlaceCandidate
from deepgravity.overpass import OverpassError
from deepgravity.pipeline import InputError


def test_help_lists_predict():
    result = CliRunner().invoke(cli_module.cli, ["--help"])
    assert result.exit_code == 0
    assert "predict" in result.output


def test_version():
    result = CliRunner().invoke(cli_module.cli, ["--version"])
    assert result.exit_code == 0
    assert "deepgravity" in result.output


def test_predict_requires_selector():
    result = CliRunner().invoke(cli_module.cli, ["predict"])
    assert result.exit_code == 2
    error = json.loads(result.stderr)
    assert error["error"] == "invalid_request"


def test_predict_bbox_requires_four_values():
    result = CliRunner().invoke(cli_module.cli, ["predict", "--bbox", "1", "2", "3"])
    assert result.exit_code == 2
    result = CliRunner().invoke(
        cli_module.cli, ["predict", "--bbox", "1", "2", "3", "4", "--city", "X"]
    )
    assert result.exit_code == 2


def test_predict_success_prints_summary(monkeypatch, tmp_path):
    captured: dict = {}

    def fake_run_prediction(**kwargs):
        captured.update(kwargs)
        return types.SimpleNamespace(summary={"status": "ok", "out": str(tmp_path)})

    monkeypatch.setattr(cli_module, "run_prediction", fake_run_prediction)
    result = CliRunner().invoke(
        cli_module.cli,
        [
            "predict",
            "--bbox",
            "120.15",
            "30.24",
            "120.16",
            "30.25",
            "--zones",
            "9",
            "--out",
            str(tmp_path / "o"),
            "--top-n",
            "3",
            "--year",
            "2020",
            "--origin",
            "Z0001",
        ],
    )
    assert result.exit_code == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert captured["bbox"] == (120.15, 30.24, 120.16, 30.25)
    assert captured["city"] is None
    assert captured["target_zones"] == 9
    assert captured["out_dir"] == tmp_path / "o"
    assert captured["top_n"] == 3
    assert captured["year"] == 2020
    assert captured["origin"] == "Z0001"
    assert captured["osm_tile_deg"] == 0.15
    assert callable(captured["progress"])


def test_predict_ambiguous_city_error(monkeypatch):
    candidates = [
        PlaceCandidate(1, "Springfield", "Springfield, Illinois"),
        PlaceCandidate(2, "Springfield", "Springfield, Missouri"),
    ]

    def raise_ambiguous(**kwargs):
        raise AmbiguousCityError("Springfield", candidates)

    monkeypatch.setattr(cli_module, "run_prediction", raise_ambiguous)
    result = CliRunner().invoke(cli_module.cli, ["predict", "--city", "Springfield"])
    assert result.exit_code == 2
    error = json.loads(result.stderr)
    assert error["error"] == "ambiguous_city"
    assert len(error["candidates"]) == 2


def test_predict_input_and_upstream_errors(monkeypatch):
    def raise_input(**kwargs):
        raise InputError("bad bbox")

    monkeypatch.setattr(cli_module, "run_prediction", raise_input)
    result = CliRunner().invoke(cli_module.cli, ["predict", "--city", "X"])
    assert result.exit_code == 2
    assert json.loads(result.stderr)["error"] == "invalid_request"

    def raise_upstream(**kwargs):
        raise OverpassError("all mirrors failed")

    monkeypatch.setattr(cli_module, "run_prediction", raise_upstream)
    result = CliRunner().invoke(cli_module.cli, ["predict", "--city", "X"])
    assert result.exit_code == 1
    error = json.loads(result.stderr)
    assert error["error"] == "upstream_error"
    assert "all mirrors failed" in error["message"]
