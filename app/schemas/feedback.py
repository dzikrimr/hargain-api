"""Skema Pydantic untuk endpoint feedback aktif ke Roboflow & info versi model."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.core.config import MAPPING_BY_CLASS


class FeedbackBoundingBox(BaseModel):
    nama_kelas: str = Field(..., min_length=1, description="Nama kelas model yang dikonfirmasi pengguna.")
    x1: float = Field(..., ge=0.0)
    y1: float = Field(..., ge=0.0)
    x2: float = Field(..., gt=0.0)
    y2: float = Field(..., gt=0.0)

    @model_validator(mode="after")
    def validate_box(self) -> "FeedbackBoundingBox":
        if self.nama_kelas not in MAPPING_BY_CLASS:
            raise ValueError(f"Kelas '{self.nama_kelas}' tidak termasuk 10 komoditas resmi HargAIn.")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Koordinat bounding box tidak valid (x2 harus > x1 dan y2 harus > y1).")
        return self


class FeedbackResponse(BaseModel):
    status: str
    pesan: str
    roboflow_image_id: str | None = None
    duplicate: bool = False
    annotated: bool = False
    jumlah_box_dikirim: int = 0
    batch: str
    tag: str


class ModelLatestResponse(BaseModel):
    status: str = "ok"
    model_version: str
    roboflow_version: int
    trained_at: str | None = None
    architecture: str = "yolo11n"
    imgsz: int = 640
    metrics: dict[str, Any] = Field(default_factory=dict)
    classes: list[str] = Field(default_factory=list)
    weights_url: str | None = None
    tflite_url: str | None = None
    tflite_sha256: str | None = None
