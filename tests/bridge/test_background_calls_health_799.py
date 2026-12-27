"""#799: /health carries today's home-wide count of background model calls."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from brain.bridge.server import build_app
from brain.paths import get_home


def _write_counts(hours_today: list[int]) -> None:
    path = get_home() / "usage" / "background_calls.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    today = datetime.now().astimezone().date().isoformat()
    path.write_text(json.dumps({"days": {today: {"counts": {}, "hours": hours_today}}}), encoding="utf-8")


def test_health_reports_todays_background_calls_and_zero_without_a_file(persona_dir: Path) -> None:
    with TestClient(build_app(persona_dir=persona_dir, client_origin="tests")) as c:
        assert c.get("/health").json()["background_calls_today"] == 0
        _write_counts([1] * 10 + [0] * 14)
        assert c.get("/health").json()["background_calls_today"] == 10
