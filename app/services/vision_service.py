"""Layanan inferensi model YOLOv11 untuk identifikasi 10 komoditas bahan pangan."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IMGSZ,
    MAPPING_BY_CLASS,
    MAX_IMAGE_SIZE_BYTES,
    get_model_device,
    get_model_weights_path,
)

logger = logging.getLogger(__name__)


class InvalidImageError(ValueError):
    """Berkas yang diunggah bukan gambar valid atau melebihi batas ukuran."""


class VisionService:
    """Memuat model YOLOv11 sekali saat startup dan menjalankan inferensi secara stateless."""

    def __init__(
        self,
        weights_path: Path | None = None,
        device: str | None = None,
        imgsz: int = DEFAULT_IMGSZ,
    ) -> None:
        self.weights_path = weights_path or get_model_weights_path()
        self.device = device if device is not None else get_model_device()
        self.imgsz = imgsz
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Bobot model YOLOv11 tidak ditemukan: {self.weights_path}")

        from ultralytics import YOLO

        logger.info("Memuat model YOLOv11 dari %s (device=%s)...", self.weights_path, self.device or "auto")
        self._model = YOLO(str(self.weights_path))
        logger.info("Model YOLOv11 berhasil dimuat.")

    @staticmethod
    def decode_and_validate_image(raw_bytes: bytes) -> Image.Image:
        """Validasi berkas gambar sebelum diteruskan ke model."""
        if not raw_bytes:
            raise InvalidImageError("Berkas gambar kosong.")
        if len(raw_bytes) > MAX_IMAGE_SIZE_BYTES:
            limit_mb = MAX_IMAGE_SIZE_BYTES / (1024 * 1024)
            raise InvalidImageError(f"Ukuran berkas gambar melebihi batas {limit_mb:.0f} MB.")

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                oriented = ImageOps.exif_transpose(img)
                return oriented.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError("Berkas tidak valid atau tidak dapat dibaca sebagai gambar.") from exc

    def predict(
        self,
        raw_bytes: bytes,
        conf: float = DEFAULT_CONF_THRESHOLD,
    ) -> dict[str, Any]:
        """Jalankan inferensi pada bytes gambar dan kembalikan struktur sesuai Tabel 4.16."""
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"Confidence threshold harus antara 0 dan 1, diberikan {conf}.")

        image = self.decode_and_validate_image(raw_bytes)
        width, height = image.size

        if self._model is None:
            self.load()

        predict_kwargs: dict[str, Any] = {
            "source": image,
            "conf": conf,
            "imgsz": self.imgsz,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = self._model.predict(**predict_kwargs)
        detections: list[dict[str, Any]] = []
        grouped: dict[str, dict[str, Any]] = {}

        if results:
            result = results[0]
            for box in result.boxes:
                class_id = int(box.cls.item())
                nama_kelas = str(result.names[class_id])
                mapping = MAPPING_BY_CLASS.get(nama_kelas)
                label_tampilan = mapping.label_tampilan if mapping else nama_kelas
                confidence = round(float(box.conf.item()), 4)
                x1, y1, x2, y2 = (round(float(v), 2) for v in box.xyxy[0].tolist())

                detections.append(
                    {
                        "class_id": class_id,
                        "nama_kelas": nama_kelas,
                        "label_tampilan": label_tampilan,
                        "confidence": confidence,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    }
                )

                existing = grouped.get(nama_kelas)
                if existing is None:
                    grouped[nama_kelas] = {
                        "class_id": class_id,
                        "nama_kelas": nama_kelas,
                        "label_tampilan": label_tampilan,
                        "jumlah_deteksi": 1,
                        "confidence_tertinggi": confidence,
                    }
                else:
                    existing["jumlah_deteksi"] += 1
                    existing["confidence_tertinggi"] = max(existing["confidence_tertinggi"], confidence)

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        unique_commodities = sorted(grouped.values(), key=lambda item: item["class_id"])

        return {
            "image_width": width,
            "image_height": height,
            "conf_threshold": conf,
            "jumlah_deteksi": len(detections),
            "detections": detections,
            "komoditas_terdeteksi": unique_commodities,
        }
