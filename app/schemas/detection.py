"""Skema hasil deteksi objek YOLOv11."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from app.schemas.estimation import EstimateResponse
from app.schemas.price import CommodityPriceInfo


class DetectionItem(BaseModel):
    """Struktur data satu bounding box hasil deteksi."""

    class_id: int
    nama_kelas: str
    label_tampilan: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class DetectedCommoditySummary(BaseModel):
    """Ringkasan komoditas unik terdeteksi beserta padanan harga acuan."""

    class_id: int
    nama_kelas: str
    label_tampilan: str
    jumlah_deteksi: int
    confidence_tertinggi: float
    harga: CommodityPriceInfo | None = None


class PredictResponse(BaseModel):
    """Respons endpoint POST /predict."""

    status: str = "success"
    pesan: str
    image_width: int
    image_height: int
    conf_threshold: float
    jumlah_deteksi: int
    detections: list[DetectionItem]
    komoditas_terdeteksi: list[DetectedCommoditySummary]
    metadata_harga: dict[str, Any] | None = None


class PredictAndEstimateResponse(BaseModel):
    """Respons gabungan deteksi vision + estimasi belanja."""

    status: str = "success"
    pesan: str
    prediksi: PredictResponse
    estimasi: EstimateResponse | None = None
