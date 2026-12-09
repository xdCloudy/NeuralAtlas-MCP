"""Operator-owned settings and path confinement."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter

from .schema import Key, Limits, ModelSpec

MAX_CONFIG = 8 * 1024 * 1024


def read_json(path: Path, limit: int = MAX_CONFIG):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("JSON file exceeds the configured parser limit")
    return json.loads(raw)


def under(root: Path, path: Path) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("Checkpoint file escapes the operator's model root")
    return resolved


@dataclass(frozen=True)
class Settings:
    root: Path
    state: Path
    models: dict[str, ModelSpec]
    limits: Limits

    @classmethod
    def load(cls):
        state = Path(os.environ.get("NEURALATLAS_STATE", "state")).resolve()
        root = Path(os.environ.get("NEURALATLAS_MODELS", "models")).resolve()
        if state.is_relative_to(root) or root.is_relative_to(state):
            raise ValueError("Model and state directories must be disjoint")
        registry = os.environ.get("NEURALATLAS_REGISTRY")
        models = {"fixture": ModelSpec(backend="fixture")}
        if registry:
            registry_data = read_json(Path(registry), 65536)
            models.update(TypeAdapter(dict[Key, ModelSpec]).validate_python(registry_data))
        limits_data = os.environ.get("NEURALATLAS_LIMITS", "{}")
        return cls(root, state, models, Limits.model_validate_json(limits_data))
