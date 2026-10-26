"""The research dossier: paraphrased summaries of the studies the knowledge base cites."""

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


def sources() -> dict[str, dict]:
    return {source["id"]: source for source in catalogue()["sources"]}
