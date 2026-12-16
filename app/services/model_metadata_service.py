"""Layanan pembacaan metadata model aktif (untuk /model/latest, /health, & OTA .tflite)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.core.config import COMMODITY_MAPPINGS, get_model_metadata_path

logger = logging.getLogger(__name__)


class ModelMetadataService:
    def __init__(self, metadata_path: Path | None = None) -> None:
        self.metadata_path = metadata_path or get_model_metadata_path()

    def load_metadata(self) -> dict[str, Any]:
        default_payload: dict[str, Any] = {
            "model_version": "v18",
            "roboflow_version": 0,
            "trained_at": None,
            "architecture": "yolo11n",
            "imgsz": 640,
            "metrics": {},
            "classes": [c.nama_kelas for c in COMMODITY_MAPPINGS],
            "weights_url": None,
            "tflite_url": None,
            "tflite_sha256": None,
        }
        if not self.metadata_path.exists():
            return default_payload
        try:
            raw = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = dict(default_payload)
                merged.update(raw)
                return merged
        except Exception as exc:
            logger.warning("Gagal membaca %s: %s", self.metadata_path, exc)
        return default_payload
