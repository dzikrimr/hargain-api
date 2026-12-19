"""Endpoint deteksi bahan pangan & kalkulasi estimasi belanja (/predict, /estimate, /predict-and-estimate)."""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile

from app.api.dependencies import get_price_service, get_vision_service
from app.core.config import DEFAULT_CONF_THRESHOLD, MIN_CONF_THRESHOLD
from app.schemas.detection import (
    DetectedCommoditySummary,
    DetectionItem,
    PredictAndEstimateResponse,
    PredictResponse,
)
from app.schemas.estimation import EstimateItemInput, EstimateRequest, EstimateResponse
from app.services.estimation_service import (
    attach_prices_to_detected_commodities,
    build_price_metadata,
    calculate_shopping_estimate,
)
from app.services.price_service import PriceService
from app.services.scraper_service import ScraperError
from app.services.vision_service import InvalidImageError, VisionService

logger = logging.getLogger(__name__)
router = APIRouter()


def _run_predict(
    raw_bytes: bytes,
    conf: float,
    include_prices: bool,
    vision: VisionService,
    prices: PriceService,
) -> PredictResponse:
    effective_conf = max(conf, MIN_CONF_THRESHOLD)
    try:
        raw_result = vision.predict(raw_bytes, conf=effective_conf)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    komoditas_terdeteksi = raw_result["komoditas_terdeteksi"]
    metadata_harga = None

    if include_prices and komoditas_terdeteksi:
        try:
            price_data, dari_cache, peringatan = prices.get_prices(auto_refresh=True)
            komoditas_terdeteksi = attach_prices_to_detected_commodities(
                komoditas_terdeteksi, prices, price_data
            )
            metadata_harga = build_price_metadata(price_data, dari_cache, peringatan)
        except ScraperError as exc:
            logger.warning("Harga tidak tersedia saat /predict: %s", exc)
            metadata_harga = {"peringatan": f"Data harga sementara tidak tersedia: {exc}"}

    pesan = (
        f"Berhasil mendeteksi {raw_result['jumlah_deteksi']} objek "
        f"({len(komoditas_terdeteksi)} jenis komoditas)."
        if raw_result["jumlah_deteksi"] > 0
        else "Objek bahan pangan belum berhasil diidentifikasi. Silakan coba gambar lain."
    )

    return PredictResponse(
        status="success",
        pesan=pesan,
        image_width=raw_result["image_width"],
        image_height=raw_result["image_height"],
        conf_threshold=raw_result["conf_threshold"],
        jumlah_deteksi=raw_result["jumlah_deteksi"],
        detections=[DetectionItem(**det) for det in raw_result["detections"]],
        komoditas_terdeteksi=[DetectedCommoditySummary(**k) for k in komoditas_terdeteksi],
        metadata_harga=metadata_harga,
    )


@router.post("/predict", response_model=PredictResponse)
async def predict_image(
    file: UploadFile = File(..., description="Berkas gambar bahan pangan (JPG/PNG/WEBP)"),
    conf: float = Query(default=DEFAULT_CONF_THRESHOLD, ge=0.0, le=1.0),
    include_prices: bool = Query(
        default=True,
        description="Cocokkan hasil deteksi dengan harga acuan PIHPS Bank Indonesia (Kota Malang).",
    ),
    vision: VisionService = Depends(get_vision_service),
    prices: PriceService = Depends(get_price_service),
) -> PredictResponse:
    raw_bytes = await file.read()
    return _run_predict(raw_bytes, conf, include_prices, vision, prices)


@router.post("/estimate", response_model=EstimateResponse)
def estimate_shopping(
    payload: EstimateRequest,
    prices: PriceService = Depends(get_price_service),
) -> EstimateResponse:
    try:
        price_data, dari_cache, peringatan = prices.get_prices(auto_refresh=True)
    except ScraperError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return calculate_shopping_estimate(
        items=payload.items,
        price_service=prices,
        price_data=price_data,
        dari_cache=dari_cache,
        peringatan=peringatan,
    )


@router.post("/predict-and-estimate", response_model=PredictAndEstimateResponse)
async def predict_and_estimate(
    file: UploadFile = File(..., description="Berkas gambar bahan pangan"),
    conf: float = Query(default=DEFAULT_CONF_THRESHOLD, ge=0.0, le=1.0),
    quantities_json: str | None = Form(
        default=None,
        description='JSON object pemetaan nama_kelas -> kuantitas_kg, mis. {"bawang_merah": 0.5}',
    ),
    default_quantity_kg: float | None = Form(
        default=1.0,
        description="Kuantitas default (kg) untuk komoditas terdeteksi jika tidak disebut di quantities_json.",
    ),
    vision: VisionService = Depends(get_vision_service),
    prices: PriceService = Depends(get_price_service),
) -> PredictAndEstimateResponse:
    quantities_map: dict[str, float] = {}
    if quantities_json:
        try:
            parsed = json.loads(quantities_json)
            if not isinstance(parsed, dict):
                raise ValueError("quantities_json harus berupa JSON object.")
            quantities_map = {str(k): float(v) for k, v in parsed.items()}
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"quantities_json tidak valid: {exc}") from exc

    raw_bytes = await file.read()
    pred_response = _run_predict(raw_bytes, conf, True, vision, prices)

    if pred_response.jumlah_deteksi == 0:
        return PredictAndEstimateResponse(
            status="success",
            pesan=pred_response.pesan,
            prediksi=pred_response,
            estimasi=None,
        )

    estimate_inputs = [
        EstimateItemInput(
            nama_kelas=item.nama_kelas,
            kuantitas_kg=quantities_map.get(item.nama_kelas, default_quantity_kg),
        )
        for item in pred_response.komoditas_terdeteksi
    ]

    try:
        price_data, dari_cache, peringatan = prices.get_prices(auto_refresh=True)
    except ScraperError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    estimasi = calculate_shopping_estimate(
        items=estimate_inputs,
        price_service=prices,
        price_data=price_data,
        dari_cache=dari_cache,
        peringatan=peringatan,
    )

    return PredictAndEstimateResponse(
        status="success",
        pesan="Deteksi dan estimasi belanja berhasil diproses.",
        prediksi=pred_response,
        estimasi=estimasi,
    )
