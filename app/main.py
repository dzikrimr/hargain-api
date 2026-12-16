"""Entrypoint FastAPI aplikasi HargAIn (App Factory + Lifespan)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import api_router
from app.core.logging import configure_logging
from app.services.feedback_service import FeedbackService
from app.services.model_metadata_service import ModelMetadataService
from app.services.price_service import PriceService
from app.services.vision_service import VisionService

configure_logging()
logger = logging.getLogger(__name__)


def create_app(
    vision_service: VisionService | None = None,
    price_service: PriceService | None = None,
    feedback_service: FeedbackService | None = None,
    model_metadata_service: ModelMetadataService | None = None,
    preload_model: bool = True,
) -> FastAPI:
    vision = vision_service or VisionService()
    prices = price_service or PriceService()
    feedback = feedback_service or FeedbackService()
    model_meta = model_metadata_service or ModelMetadataService()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload_model:
            try:
                vision.load()
            except Exception as exc:
                logger.error("Gagal memuat model YOLOv11 saat startup: %s", exc)
        try:
            prices.get_prices(auto_refresh=True)
        except Exception as exc:
            logger.warning("Gagal menghangatkan cache harga saat startup: %s", exc)
        yield

    application = FastAPI(
        title="HargAIn API",
        description=(
            "REST API identifikasi bahan pangan berbasis YOLOv11n, pengambilan harga "
            "PIHPS Bank Indonesia (Kota Malang - Pasar Tradisional), kalkulasi estimasi belanja, "
            "serta active learning feedback ke Roboflow."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    application.state.vision_service = vision
    application.state.price_service = prices
    application.state.feedback_service = feedback
    application.state.model_metadata_service = model_meta

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.include_router(api_router)
    return application


app = create_app()
