"""Skema data harga pangan."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CommodityPriceInfo(BaseModel):
    """Struktur data harga acuan satu komoditas."""

    id_komoditas: str
    nama_kelas_model: str
    label_tampilan: str
    nama_komoditas_sumber: str | None = None
    harga_per_kg: int | None = None
    harga_kemarin: int | None = None
    perubahan_rp: int | None = None
    perubahan_persen: str | None = None
    satuan: str = "kg"
    wilayah: str
    pasar: str
    tanggal_data: str | None = None
    waktu_pembaruan: str | None = None
    harga_tersedia: bool
    keterangan: str | None = None


class PriceRefreshRequest(BaseModel):
    """Parameter opsional untuk memicu scraping SISKAPERBAPO."""

    tanggal: str | None = Field(
        default=None,
        description="Format YYYY-MM-DD. Kosongkan untuk tanggal hari ini (WIB).",
    )
    kabkota: str = Field(default="malangkab", description="Kode kab/kota SISKAPERBAPO.")
    pasar: str = Field(default="", description="ID pasar. Kosongkan untuk Semua Pasar.")


class PriceListResponse(BaseModel):
    """Respons daftar harga acuan dari penyimpanan/cache."""

    status: str = "success"
    sumber: str = "SISKAPERBAPO Jawa Timur"
    wilayah: str
    pasar: str
    daftar_pasar: str | None = None
    tanggal_data: str | None = None
    waktu_pembaruan: str | None = None
    dari_cache: bool
    peringatan: str | None = None
    komoditas: list[CommodityPriceInfo]
    semua_komoditas_sumber: list[dict[str, Any]] | None = None
