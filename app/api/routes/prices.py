"""Endpoint manajemen data harga PIHPS Bank Indonesia (/prices & /prices/refresh)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.dependencies import get_price_service
from app.schemas.price import CommodityPriceInfo, PriceListResponse, PriceRefreshRequest
from app.services.price_service import PriceService
from app.services.scraper_service import ScraperError

router = APIRouter()


@router.get("/prices", response_model=PriceListResponse)
def get_prices(
    auto_refresh: bool = Query(default=True, description="Otomatis scrape jika cache kosong/usang."),
    all_commodities: bool = Query(
        default=False,
        description="Sertakan seluruh baris komoditas mentah dari PIHPS Bank Indonesia.",
    ),
    prices: PriceService = Depends(get_price_service),
) -> PriceListResponse:
    try:
        data, dari_cache, peringatan = prices.get_prices(auto_refresh=auto_refresh)
    except ScraperError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    komoditas_list = [CommodityPriceInfo(**item) for item in data["komoditas"].values()]
    return PriceListResponse(
        status="success",
        sumber=data.get("sumber", "PIHPS Bank Indonesia"),
        wilayah=data["wilayah"],
        pasar=data["pasar"],
        daftar_pasar=data.get("daftar_pasar"),
        tanggal_data=data.get("tanggal_data"),
        waktu_pembaruan=data.get("waktu_pembaruan"),
        dari_cache=dari_cache,
        peringatan=peringatan,
        komoditas=komoditas_list,
        semua_komoditas_sumber=data.get("semua_komoditas_sumber") if all_commodities else None,
    )


@router.post("/prices/refresh", response_model=PriceListResponse)
def refresh_prices(
    body: PriceRefreshRequest | None = None,
    prices: PriceService = Depends(get_price_service),
) -> PriceListResponse:
    req = body or PriceRefreshRequest()
    try:
        data = prices.refresh(
            tanggal=req.tanggal,
            province_id=req.province_id,
            regency_id=req.regency_id,
            price_type_id=req.price_type_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ScraperError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    komoditas_list = [CommodityPriceInfo(**item) for item in data["komoditas"].values()]
    return PriceListResponse(
        status="success",
        sumber=data.get("sumber", "PIHPS Bank Indonesia"),
        wilayah=data["wilayah"],
        pasar=data["pasar"],
        daftar_pasar=data.get("daftar_pasar"),
        tanggal_data=data.get("tanggal_data"),
        waktu_pembaruan=data.get("waktu_pembaruan"),
        dari_cache=False,
        peringatan=None,
        komoditas=komoditas_list,
        semua_komoditas_sumber=None,
    )
