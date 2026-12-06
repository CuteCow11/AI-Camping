from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def compute_cache_key(model_id: str, image_paths: list[Path], prompt_text: str) -> str:
    """Compute SHA-256 key over model ID, raw image bytes, and prompt string."""
    hasher = hashlib.sha256()
    hasher.update(model_id.encode("utf-8"))
    hasher.update(b"\x00")
    for p in image_paths:
        hasher.update(p.read_bytes())
        hasher.update(b"\x00")
    hasher.update(prompt_text.encode("utf-8"))
    return hasher.hexdigest()


class DiskCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, payload: dict[str, Any]) -> None:
        path = self._entry_path(key)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
