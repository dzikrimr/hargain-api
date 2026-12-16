"""Dependency injection container untuk router FastAPI."""

from __future__ import annotations

from fastapi import Request

from app.services.feedback_service import FeedbackService
from app.services.model_metadata_service import ModelMetadataService
from app.services.price_service import PriceService
from app.services.vision_service import VisionService


def get_vision_service(request: Request) -> VisionService:
    return request.app.state.vision_service


def get_price_service(request: Request) -> PriceService:
    return request.app.state.price_service


def get_feedback_service(request: Request) -> FeedbackService:
    return request.app.state.feedback_service


def get_model_metadata_service(request: Request) -> ModelMetadataService:
    return request.app.state.model_metadata_service
