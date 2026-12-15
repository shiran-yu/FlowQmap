"""Load a JSON config file as a nested attribute namespace."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


class Config(SimpleNamespace):
    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        with open(path) as f:
            return json.load(f, object_hook=lambda d: cls(**d))
