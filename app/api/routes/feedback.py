"""Endpoint Active Learning Feedback (/feedback) dan info versi model (/model/latest)."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import ValidationError

from app.api.dependencies import get_feedback_service, get_model_metadata_service
from app.schemas.feedback import FeedbackBoundingBox, FeedbackResponse, ModelLatestResponse
from app.services.feedback_service import (
    FeedbackConfigError,
    FeedbackRateLimitError,
    FeedbackService,
    FeedbackUpstreamError,
    FeedbackValidationError,
)
from app.services.model_metadata_service import ModelMetadataService

router = APIRouter()


def _parse_detections_json(raw_json: str | None) -> list[FeedbackBoundingBox]:
    if not raw_json or not raw_json.strip():
        return []
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Format detections_json tidak valid: {exc}") from exc

    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail="detections_json harus berupa array JSON.")

    boxes: list[FeedbackBoundingBox] = []
    for idx, item in enumerate(parsed):
        try:
            boxes.append(FeedbackBoundingBox.model_validate(item))
        except ValidationError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Bounding box ke-{idx + 1} tidak valid: {exc.errors()}",
            ) from exc
    return boxes


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Kirim foto anonim terverifikasi + bounding box ke antrean kurasi Roboflow",
)
async def submit_feedback(
    request: Request,
    file: UploadFile = File(..., description="Foto bahan pangan terverifikasi (JPG/PNG/WEBP, maks 10 MB)."),
    detections_json: str | None = Form(
        default=None,
        description='Array JSON bounding box terverifikasi: [{"nama_kelas":"bawang_merah","x1":10,"y1":20,"x2":200,"y2":250}]',
    ),
    image_width: int | None = Form(default=None, gt=0),
    image_height: int | None = Form(default=None, gt=0),
    tag: str = Form(default="verified_app"),
    feedback: FeedbackService = Depends(get_feedback_service),
) -> FeedbackResponse:
    raw_bytes = await file.read()
    boxes = _parse_detections_json(detections_json)
    client_ip = request.client.host if request.client else "anonymous"
    safe_tag = "".join(ch for ch in tag.strip().lower() if ch.isalnum() or ch in {"_", "-"}) or "verified_app"

    try:
        result = feedback.submit_verified_feedback(
            raw_bytes=raw_bytes,
            boxes=boxes,
            source_width=image_width,
            source_height=image_height,
            client_key=client_ip,
            tag=safe_tag[:40],
        )
    except FeedbackConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FeedbackValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FeedbackRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except FeedbackUpstreamError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return FeedbackResponse(**result)


@router.get(
    "/model/latest",
    response_model=ModelLatestResponse,
    summary="Informasi versi model aktif & URL .tflite OTA untuk Mode LIVE",
)
def get_latest_model(
    metadata_service: ModelMetadataService = Depends(get_model_metadata_service),
) -> ModelLatestResponse:
    meta: dict[str, Any] = metadata_service.load_metadata()
    return ModelLatestResponse(
        status="ok",
        model_version=str(meta.get("model_version", "v18")),
        roboflow_version=int(meta.get("roboflow_version", 0)),
        trained_at=meta.get("trained_at"),
        architecture=str(meta.get("architecture", "yolo11n")),
        imgsz=int(meta.get("imgsz", 640)),
        metrics=dict(meta.get("metrics") or {}),
        classes=list(meta.get("classes") or []),
        weights_url=meta.get("weights_url"),
        tflite_url=meta.get("tflite_url"),
        tflite_sha256=meta.get("tflite_sha256"),
    )
