"""Layanan pencocokan harga dan kalkulasi estimasi belanja."""

from __future__ import annotations

import math
from typing import Any

from app.core.config import MAPPING_BY_CLASS
from app.schemas.estimation import EstimateItemInput, EstimateItemResult, EstimateResponse
from app.schemas.price import CommodityPriceInfo
from app.services.price_service import PriceService


def build_price_metadata(price_data: dict[str, Any], dari_cache: bool, peringatan: str | None) -> dict[str, Any]:
    return {
        "sumber": price_data.get("sumber", "SISKAPERBAPO Jawa Timur"),
        "wilayah": price_data.get("wilayah"),
        "pasar": price_data.get("pasar"),
        "daftar_pasar": price_data.get("daftar_pasar"),
        "tanggal_data": price_data.get("tanggal_data"),
        "waktu_pembaruan": price_data.get("waktu_pembaruan"),
        "dari_cache": dari_cache,
        "peringatan": peringatan,
    }


def calculate_shopping_estimate(
    items: list[EstimateItemInput],
    price_service: PriceService,
    price_data: dict[str, Any] | None = None,
    dari_cache: bool = True,
    peringatan: str | None = None,
) -> EstimateResponse:
    """Hitung subtotal tiap item dan total estimasi belanja."""
    if price_data is None:
        price_data, dari_cache, peringatan = price_service.get_prices(auto_refresh=True)

    results: list[EstimateItemResult] = []
    total_estimasi = 0.0
    jumlah_dihitung = 0
    jumlah_dilewati = 0
    catatan: list[str] = []

    if peringatan:
        catatan.append(peringatan)

    for item in items:
        nama_kelas = item.nama_kelas.strip()
        price_info = price_service.get_commodity_price(nama_kelas, price_data=price_data)
        mapping = MAPPING_BY_CLASS.get(nama_kelas)
        label_tampilan = mapping.label_tampilan if mapping else price_info.get("label_tampilan", nama_kelas)

        qty = item.kuantitas_kg
        if qty is None or not isinstance(qty, (int, float)) or math.isnan(qty) or math.isinf(qty) or qty <= 0:
            jumlah_dilewati += 1
            results.append(
                EstimateItemResult(
                    nama_kelas=nama_kelas,
                    label_tampilan=label_tampilan,
                    nama_komoditas_sumber=price_info.get("nama_komoditas_sumber"),
                    harga_per_kg=price_info.get("harga_per_kg"),
                    satuan=price_info.get("satuan", "kg"),
                    kuantitas_kg=qty if isinstance(qty, (int, float)) and math.isfinite(qty) else None,
                    subtotal=None,
                    dapat_dihitung=False,
                    keterangan="Kuantitas tidak valid: harus berupa angka lebih besar dari 0 kg.",
                )
            )
            continue

        harga_per_kg = price_info.get("harga_per_kg")
        if not price_info.get("harga_tersedia") or harga_per_kg is None or harga_per_kg <= 0:
            jumlah_dilewati += 1
            results.append(
                EstimateItemResult(
                    nama_kelas=nama_kelas,
                    label_tampilan=label_tampilan,
                    nama_komoditas_sumber=price_info.get("nama_komoditas_sumber"),
                    harga_per_kg=None,
                    satuan=price_info.get("satuan", "kg"),
                    kuantitas_kg=round(float(qty), 4),
                    subtotal=None,
                    dapat_dihitung=False,
                    keterangan=price_info.get("keterangan")
                    or "Harga acuan belum tersedia sehingga item tidak dimasukkan dalam estimasi.",
                )
            )
            continue

        subtotal = round(float(harga_per_kg) * float(qty), 2)
        total_estimasi = round(total_estimasi + subtotal, 2)
        jumlah_dihitung += 1

        results.append(
            EstimateItemResult(
                nama_kelas=nama_kelas,
                label_tampilan=label_tampilan,
                nama_komoditas_sumber=price_info.get("nama_komoditas_sumber"),
                harga_per_kg=int(harga_per_kg),
                satuan=price_info.get("satuan", "kg"),
                kuantitas_kg=round(float(qty), 4),
                subtotal=subtotal,
                dapat_dihitung=True,
                keterangan=None,
            )
        )

    if jumlah_dilewati > 0 and jumlah_dihitung > 0:
        catatan.append(
            f"Estimasi total hanya mencakup {jumlah_dihitung} item yang memiliki harga acuan dan kuantitas valid "
            f"({jumlah_dilewati} item dilewati)."
        )
    elif jumlah_dihitung == 0:
        catatan.append("Tidak ada item yang dapat dihitung karena harga acuan atau kuantitas tidak valid.")

    pesan = (
        "Estimasi belanja berhasil dihitung."
        if jumlah_dihitung > 0
        else "Estimasi belanja tidak dapat dihitung untuk item yang diberikan."
    )

    return EstimateResponse(
        status="success",
        pesan=pesan,
        total_estimasi=total_estimasi,
        jumlah_item_dihitung=jumlah_dihitung,
        jumlah_item_dilewati=jumlah_dilewati,
        items=results,
        catatan=catatan,
        metadata_harga=build_price_metadata(price_data, dari_cache, peringatan),
    )


def attach_prices_to_detected_commodities(
    komoditas_terdeteksi: list[dict[str, Any]],
    price_service: PriceService,
    price_data: dict[str, Any],
) -> list[dict[str, Any]]:
    """Lengkapi daftar komoditas unik hasil deteksi dengan harga acuan SISKAPERBAPO."""
    return [
        {
            **item,
            "harga": CommodityPriceInfo(
                **price_service.get_commodity_price(item["nama_kelas"], price_data=price_data)
            ),
        }
        for item in komoditas_terdeteksi
    ]
