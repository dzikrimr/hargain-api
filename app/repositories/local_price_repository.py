"""Repository penyimpanan cache harga."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.core.config import get_cache_path

logger = logging.getLogger(__name__)


class LocalPriceRepository:
    """Membaca dan menulis snapshot harga secara atomik ke file JSON lokal."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path or get_cache_path()

    def load(self) -> dict[str, Any] | None:
        if not self.cache_path.is_file():
            return None
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("komoditas"), dict):
                return data
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Gagal membaca cache harga lokal %s: %s", self.cache_path, exc)
        return None

    def save(self, payload: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_path.replace(self.cache_path)
