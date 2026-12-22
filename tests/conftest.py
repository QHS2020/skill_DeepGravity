import json
from pathlib import Path

import pytest

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "hangzhou_reference.json"


@pytest.fixture(scope="session")
def reference_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
