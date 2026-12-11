"""Scheduled job pembaruan harga SISKAPERBAPO.

Contoh eksekusi lokal / Cloud Run Jobs:
    python -m app.jobs.scrape_prices
    python -m app.jobs.scrape_prices --tanggal 2026-12-06
"""

from __future__ import annotations

import argparse
import logging
import sys

from app.core.config import DEFAULT_KABKOTA_CODE, DEFAULT_PASAR_CODE
from app.core.logging import configure_logging
from app.services.price_service import PriceService

logger = logging.getLogger(__name__)


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Job harian scraping harga SISKAPERBAPO (Kabupaten Malang - Semua Pasar)."
    )
    parser.add_argument("--tanggal", default=None, help="Tanggal YYYY-MM-DD (default: hari ini WIB)")
    parser.add_argument("--kabkota", default=DEFAULT_KABKOTA_CODE, help="Kode kabkota (default: malangkab)")
    parser.add_argument("--pasar", default=DEFAULT_PASAR_CODE, help="Kode pasar (default: kosong = Semua Pasar)")
    args = parser.parse_args()

    service = PriceService()
    try:
        data = service.refresh(tanggal=args.tanggal, kabkota=args.kabkota, pasar=args.pasar)
    except Exception as exc:
        logger.error("Job scraping gagal: %s", exc)
        return 1

    print(
        f"Sukses scrape {data['wilayah']} ({data['pasar']}) tanggal {data['tanggal_data']} "
        f"-> {data['jumlah_komoditas_valid']}/10 komoditas tersedia. "
        f"Storage: {service.storage_backend} | Cache lokal: {service.cache_path}"
    )
    for kelas, info in data["komoditas"].items():
        harga_str = f"Rp {info['harga_per_kg']:,}/kg" if info["harga_tersedia"] else "Tidak tersedia"
        print(f"  - {kelas:<22} -> {str(info['nama_komoditas_sumber'] or '-'):<28} : {harga_str}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
