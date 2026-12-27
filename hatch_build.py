"""Wheel build hook: put the build identity (#594) into every wheel.

Release bundles, brain updates from `main` and `scripts/update.sh` all install a wheel that `uv build` made, so this one
place covers them. The wheel's version and file name stay as they are; the checkout is not written to.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_GIT_TIMEOUT_S = 60.0  # a build can wait longer than a starting bridge


def _build_identity(root: Path):
    """brain/build_identity.py, loaded by path: importing the `brain` package needs its dependencies, which a build
    environment does not have."""
    spec = importlib.util.spec_from_file_location("_ce_build_identity", root / "brain" / "build_identity.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # a new __pycache__ could read as a change
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = before
    return module


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        self._tmp = None
        if version == "editable":  # it runs from the checkout, where git answers; a stamp would go stale
            return
        root = Path(self.root)
        identity = _build_identity(root)
        fields = {
            **identity.read_checkout(root, _GIT_TIMEOUT_S),
            "built_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        self._tmp = tempfile.TemporaryDirectory()
        stamp = Path(self._tmp.name) / identity.STAMP_FILE
        stamp.write_text(json.dumps(fields) + "\n", encoding="utf-8")
        build_data["force_include"][str(stamp)] = f"brain/{identity.STAMP_FILE}"

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
