"""Catalog of distillation recipes.

The catalog is a data file (`catalog.yaml`, shipped inside the package so it
works with `uvx alambique`); this module only loads and validates it. Override
with `alambique distill --catalog <path>` to try models outside the catalog
without touching the code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from alambique.train.doctor import PROFILES

DEFAULT_CATALOG = Path(__file__).parent / "catalog.yaml"
TEMPLATES = ("hermes", "mistral")
REQUIRED_QLORA = ("r", "alpha", "dropout", "lr", "epochs", "batch_size", "grad_accum")


@dataclass
class Recipe:
    key: str
    hf_id: str
    params_b: float
    model_class: str  # "A" (12 GB GPU) | "B" (light, runs on CPU)
    license: str
    template: str  # tool-call translation family (dataset/templates.py)
    profiles: list[str]
    seq_len: int
    qlora: dict[str, Any]
    tool_weight: int = 1
    gguf_quant: str = "Q4_K_M"
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class CatalogError(ValueError):
    pass


def _recipe(key: str, raw: dict[str, Any]) -> Recipe:
    for required in ("hf_id", "template", "profiles", "seq_len", "qlora"):
        if required not in raw:
            raise CatalogError(f"model {key!r}: missing required field {required!r}")
    if raw["template"] not in TEMPLATES:
        raise CatalogError(f"model {key!r}: template {raw['template']!r} is not one of {TEMPLATES}")
    for profile in raw["profiles"]:
        if profile not in PROFILES:
            raise CatalogError(f"model {key!r}: profile {profile!r} is not one of {PROFILES}")
    missing = [k for k in REQUIRED_QLORA if k not in raw["qlora"]]
    if missing:
        raise CatalogError(f"model {key!r}: qlora is missing fields {missing}")
    known = {
        "hf_id",
        "params_b",
        "model_class",
        "license",
        "template",
        "profiles",
        "seq_len",
        "qlora",
        "tool_weight",
        "gguf_quant",
        "notes",
    }
    return Recipe(
        key=key,
        hf_id=raw["hf_id"],
        params_b=float(raw.get("params_b", 0)),
        model_class=str(raw.get("model_class", "?")),
        license=str(raw.get("license", "?")),
        template=raw["template"],
        profiles=list(raw["profiles"]),
        seq_len=int(raw["seq_len"]),
        qlora=dict(raw["qlora"]),
        tool_weight=int(raw.get("tool_weight", 1)),
        gguf_quant=str(raw.get("gguf_quant", "Q4_K_M")),
        notes=str(raw.get("notes", "")),
        extra={k: v for k, v in raw.items() if k not in known},
    )


def load_catalog(path: Path | None = None) -> dict[str, Recipe]:
    catalog_path = path or DEFAULT_CATALOG
    data = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "models" not in data:
        raise CatalogError(f"{catalog_path}: expected a mapping with a 'models' key")
    return {key: _recipe(key, raw) for key, raw in data["models"].items()}
