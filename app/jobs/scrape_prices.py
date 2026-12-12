"""Scheduled job pembaruan harga pangan harian dari PIHPS Bank Indonesia (Kota Malang).

Contoh eksekusi lokal / GitHub Actions / Azure Container Apps Jobs:
    python -m app.jobs.scrape_prices
    python -m app.jobs.scrape_prices --tanggal 2026-12-12
"""

from __future__ import annotations

import argparse
import logging
import sys

from app.core.config import (
    DEFAULT_PRICE_TYPE_ID,
    DEFAULT_PROVINCE_ID,
    DEFAULT_REGENCY_ID,
)
from app.core.logging import configure_logging
from app.services.price_service import PriceService

logger = logging.getLogger(__name__)


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Job harian scraping harga PIHPS Bank Indonesia (Kota Malang - Pasar Tradisional)."
    )
    parser.add_argument("--tanggal", default=None, help="Tanggal YYYY-MM-DD (default: hari ini WIB)")
    parser.add_argument("--province-id", type=int, default=DEFAULT_PROVINCE_ID, help="ID Provinsi (default: 16 Jawa Timur)")
    parser.add_argument("--regency-id", type=int, default=DEFAULT_REGENCY_ID, help="ID Kab/Kota (default: 43 Kota Malang)")
    parser.add_argument("--price-type-id", type=int, default=DEFAULT_PRICE_TYPE_ID, help="Tipe pasar (default: 1 Tradisional)")
    args = parser.parse_args()

    service = PriceService()
    try:
        data = service.refresh(
            tanggal=args.tanggal,
            province_id=args.province_id,
            regency_id=args.regency_id,
            price_type_id=args.price_type_id,
        )
    except Exception as exc:
        logger.error("Job scraping PIHPS gagal: %s", exc)
        return 1

    print(
        f"Sukses scrape {data['sumber']} - {data['wilayah']} ({data['pasar']}) tanggal data {data['tanggal_data']} "
        f"-> {data['jumlah_komoditas_valid']}/10 komoditas tersedia. "
        f"Storage: {service.storage_backend} | Cache lokal: {service.cache_path}"
    )
    for kelas, info in data["komoditas"].items():
        harga_str = f"Rp {info['harga_per_kg']:,}/kg" if info["harga_tersedia"] else "Tidak tersedia"
        print(f"  - {kelas:<22} -> {str(info['nama_komoditas_sumber'] or '-'):<28} : {harga_str}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
