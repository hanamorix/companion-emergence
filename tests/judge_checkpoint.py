"""A made-up stored judge checkpoint: the three files a load cannot do without, a few bytes each. No model is involved."""

from __future__ import annotations

import json
import struct
from pathlib import Path


def safetensors_bytes(data: bytes = b"\0\0\0\0") -> bytes:
    """A whole safetensors file holding ``data`` as one tensor of bytes."""
    header = json.dumps({"w": {"dtype": "U8", "shape": [len(data)], "data_offsets": [0, len(data)]}}).encode()
    return struct.pack("<Q", len(header)) + header + data


def write_checkpoint(folder: Path, data: bytes = b"\0\0\0\0") -> Path:
    """Make ``folder`` with a sound ``config.json``, ``tokenizer.json`` and weights."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_bytes(b'{"a": 1}')
    (folder / "tokenizer.json").write_bytes(b'{"a": 1}')
    (folder / "model.safetensors").write_bytes(safetensors_bytes(data))
    return folder
