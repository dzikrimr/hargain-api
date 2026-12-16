"""Agregasi seluruh router HTTP aplikasi."""

from fastapi import APIRouter

from app.api.routes.detection import router as detection_router
from app.api.routes.feedback import router as feedback_router
from app.api.routes.health import router as health_router
from app.api.routes.prices import router as prices_router

api_router = APIRouter()
api_router.include_router(health_router, tags=["Health"])
api_router.include_router(prices_router, tags=["Prices"])
api_router.include_router(detection_router, tags=["Detection & Estimation"])
api_router.include_router(feedback_router, tags=["Active Learning & Model"])

__all__ = ["api_router"]
