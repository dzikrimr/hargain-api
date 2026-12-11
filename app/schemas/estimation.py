"""Skema perhitungan estimasi belanja."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EstimateItemInput(BaseModel):
    """Masukan satu item untuk perhitungan estimasi belanja."""

    nama_kelas: str = Field(..., min_length=1, description="Nama kelas hasil deteksi YOLO")
    kuantitas_kg: float | None = Field(
        ...,
        description="Kuantitas bahan pangan dalam kilogram (harus > 0)",
    )


class EstimateRequest(BaseModel):
    """Request body untuk POST /estimate."""

    items: list[EstimateItemInput] = Field(..., min_length=1)


class EstimateItemResult(BaseModel):
    """Hasil perhitungan subtotal satu item."""

    nama_kelas: str
    label_tampilan: str
    nama_komoditas_sumber: str | None = None
    harga_per_kg: int | None = None
    satuan: str = "kg"
    kuantitas_kg: float | None = None
    subtotal: float | None = None
    dapat_dihitung: bool
    keterangan: str | None = None


class EstimateResponse(BaseModel):
    """Respons perhitungan estimasi total belanja."""

    status: str = "success"
    pesan: str
    total_estimasi: float
    jumlah_item_dihitung: int
    jumlah_item_dilewati: int
    items: list[EstimateItemResult]
    catatan: list[str] = Field(default_factory=list)
    metadata_harga: dict[str, Any] | None = None
