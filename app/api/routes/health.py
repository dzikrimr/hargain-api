"""Endpoint health check (/health)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.api.dependencies import (
    get_feedback_service,
    get_model_metadata_service,
    get_price_service,
    get_vision_service,
)
from app.core.config import DEFAULT_PASAR_LABEL, DEFAULT_WILAYAH_LABEL
from app.services.feedback_service import FeedbackService
from app.services.model_metadata_service import ModelMetadataService
from app.services.price_service import PriceService
from app.services.vision_service import VisionService

router = APIRouter()


@router.get("/health")
def health_check(
    vision: VisionService = Depends(get_vision_service),
    prices: PriceService = Depends(get_price_service),
    feedback: FeedbackService = Depends(get_feedback_service),
    model_meta: ModelMetadataService = Depends(get_model_metadata_service),
) -> dict[str, Any]:
    cached = prices.load_cache()
    meta = model_meta.load_metadata()
    return {
        "status": "ok",
        "model_loaded": vision.is_loaded,
        "model_version": meta.get("model_version"),
        "roboflow_version": meta.get("roboflow_version"),
        "model_weights": str(vision.weights_path),
        "roboflow_feedback_enabled": feedback.is_configured,
        "price_storage_backend": prices.storage_backend,
        "firestore_enabled": prices.firestore_repo is not None,
        "price_cache_available": cached is not None,
        "price_tanggal_data": cached.get("tanggal_data") if cached else None,
        "price_waktu_pembaruan": cached.get("waktu_pembaruan") if cached else None,
        "wilayah": cached.get("wilayah") if cached else DEFAULT_WILAYAH_LABEL,
        "pasar": cached.get("pasar") if cached else DEFAULT_PASAR_LABEL,
    }
