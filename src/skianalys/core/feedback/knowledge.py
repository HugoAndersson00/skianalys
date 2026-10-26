"""Packaged research summaries and explicitly labelled coaching interpretations."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=1)
def catalogue() -> dict:
    raw = files("skianalys.core.feedback").joinpath("knowledge.json").read_bytes()
    result = json.loads(raw)
    result["digest"] = hashlib.sha256(raw).hexdigest()
    return result


def entries() -> dict[str, dict]:
    return {entry["id"]: entry for entry in catalogue()["entries"]}


def sources() -> dict[str, dict]:
    return {source["id"]: source for source in catalogue()["sources"]}


def for_discipline(discipline: str) -> list[dict]:
    return [entry for entry in catalogue()["entries"] if discipline in entry["disciplines"]]
