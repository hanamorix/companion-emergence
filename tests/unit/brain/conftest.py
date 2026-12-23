"""Fixtures shared by the brain tests."""

from __future__ import annotations

import builtins

import pytest

from brain.health import json_io as jio
from brain.utils import file_ops


@pytest.fixture
def deny(monkeypatch):
    """deny("needle"): any open() by json_io or file_ops of a path containing the needle raises PermissionError (not a
    directory). deny.clear() ends every denial."""
    real_open = builtins.open
    needles: list[str] = []

    def fake_open(file, *a, **k):
        if any(n in str(file) for n in needles):
            raise PermissionError(13, "denied")
        return real_open(file, *a, **k)

    monkeypatch.setattr(jio, "open", fake_open, raising=False)  # the streaming readers open through json_io
    monkeypatch.setattr(file_ops, "open", fake_open, raising=False)  # the whole-file reads open through file_ops

    def add(needle: str) -> None:
        needles.append(needle)

    add.clear = needles.clear
    return add
