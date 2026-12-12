"""Layanan orkestrasi harga pangan (cache TTL, Firestore, fallback lokal, & proteksi kegagalan)."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import (
    CACHE_TTL_HOURS,
    DEFAULT_PASAR_LABEL,
    DEFAULT_PRICE_TYPE_ID,
    DEFAULT_PROVINCE_ID,
    DEFAULT_REGENCY_ID,
    DEFAULT_WILAYAH_LABEL,
    MAPPING_BY_CLASS,
    WIB_TZ,
    is_firestore_enabled,
)
from app.repositories.firestore_price_repository import (
    FirestorePriceRepository,
    FirestoreRepositoryError,
)
from app.repositories.local_price_repository import LocalPriceRepository
from app.services.scraper_service import (
    PihpsScraperService,
    ScraperError,
    now_wib,
)

logger = logging.getLogger(__name__)


class PriceService:
    """Mengelola siklus hidup data harga PIHPS: baca cache, refresh otomatis, & fallback aman."""

    def __init__(
        self,
        scraper_service: PihpsScraperService | None = None,
        local_repository: LocalPriceRepository | None = None,
        firestore_repository: FirestorePriceRepository | None = None,
        cache_path: Path | None = None,
        ttl_hours: float = CACHE_TTL_HOURS,
        use_firestore: bool | None = None,
    ) -> None:
        self.scraper = scraper_service or PihpsScraperService()
        self.local_repo = local_repository or LocalPriceRepository(cache_path=cache_path)
        self.ttl_hours = ttl_hours
        self._memory_cache: dict[str, Any] | None = None

        if firestore_repository is not None:
            self.firestore_repo: FirestorePriceRepository | None = firestore_repository
        else:
            enabled = is_firestore_enabled() if use_firestore is None else use_firestore
            self.firestore_repo = FirestorePriceRepository() if enabled else None

    @property
    def storage_backend(self) -> str:
        return "firestore" if self.firestore_repo is not None else "local"

    @property
    def cache_path(self) -> Path:
        return self.local_repo.cache_path

    def load_cache(self) -> dict[str, Any] | None:
        if self._memory_cache is not None:
            return self._memory_cache

        if self.firestore_repo is not None:
            try:
                remote = self.firestore_repo.load()
                if remote is not None:
                    self._memory_cache = remote
                    return remote
            except FirestoreRepositoryError as exc:
                logger.warning("Gagal membaca harga dari Firestore, fallback ke cache lokal: %s", exc)

        local = self.local_repo.load()
        if local is not None:
            self._memory_cache = local
            return local
        return None

    def is_cache_stale(self, cached: dict[str, Any]) -> bool:
        """Cache dianggap usang jika waktu_pembaruan melebihi TTL (default 24 jam)."""
        updated_str = cached.get("waktu_pembaruan")
        if not updated_str:
            return True
        try:
            updated_dt = datetime.fromisoformat(updated_str)
            if updated_dt.tzinfo is None:
                updated_dt = updated_dt.replace(tzinfo=WIB_TZ)
            age_hours = (now_wib() - updated_dt).total_seconds() / 3600.0
            return age_hours >= self.ttl_hours
        except ValueError:
            return True

    def refresh(
        self,
        tanggal: str | None = None,
        province_id: int = DEFAULT_PROVINCE_ID,
        regency_id: int = DEFAULT_REGENCY_ID,
        price_type_id: int = DEFAULT_PRICE_TYPE_ID,
    ) -> dict[str, Any]:
        """Ambil data terbaru dari PIHPS, validasi, lalu simpan ke Firestore & cache lokal."""
        try:
            parsed = self.scraper.scrape(
                tanggal=tanggal,
                province_id=province_id,
                regency_id=regency_id,
                price_type_id=price_type_id,
            )
        except Exception as exc:
            if self.firestore_repo is not None:
                self.firestore_repo.record_scrape_failure(
                    str(exc), now_wib().isoformat(timespec="seconds")
                )
            raise

        if self.firestore_repo is not None:
            try:
                self.firestore_repo.save(parsed)
                logger.info("Data harga PIHPS berhasil disinkronkan ke Firebase Firestore.")
            except FirestoreRepositoryError as exc:
                logger.error("Gagal menyimpan harga ke Firestore (tetap menyimpan cache lokal): %s", exc)

        self.local_repo.save(parsed)
        self._memory_cache = parsed
        logger.info(
            "Berhasil memperbarui cache harga PIHPS (%s, tanggal data %s): %d/10 komoditas valid.",
            parsed["wilayah"],
            parsed["tanggal_data"],
            parsed["jumlah_komoditas_valid"],
        )
        return parsed

    def get_prices(self, auto_refresh: bool = True) -> tuple[dict[str, Any], bool, str | None]:
        """Kembalikan (data_harga, dari_cache, peringatan) dengan fallback aman jika scrape gagal."""
        cached = self.load_cache()
        if cached is not None and (not auto_refresh or not self.is_cache_stale(cached)):
            return cached, True, None

        if auto_refresh:
            try:
                fresh = self.refresh()
                return fresh, False, None
            except ScraperError as exc:
                logger.error("Pembaruan harga gagal: %s", exc)
                if cached is not None:
                    warning = (
                        f"Pembaruan harga hari ini gagal ({exc}). "
                        f"Menampilkan data cache terakhir dari {cached.get('waktu_pembaruan')}."
                    )
                    return cached, True, warning
                raise

        if cached is not None:
            return cached, True, None
        raise ScraperError("Data harga belum tersedia di cache dan auto_refresh dinonaktifkan.")

    def get_commodity_price(self, nama_kelas: str, price_data: dict[str, Any] | None = None) -> dict[str, Any]:
        """Ambil informasi harga untuk satu kelas model secara aman."""
        if price_data is None:
            price_data, _, _ = self.get_prices(auto_refresh=True)

        komoditas_map = price_data.get("komoditas", {})
        if nama_kelas in komoditas_map:
            return komoditas_map[nama_kelas]

        mapping = MAPPING_BY_CLASS.get(nama_kelas)
        label = mapping.label_tampilan if mapping else nama_kelas
        return {
            "id_komoditas": f"unknown:{nama_kelas}",
            "nama_kelas_model": nama_kelas,
            "label_tampilan": label,
            "nama_komoditas_sumber": None,
            "harga_per_kg": None,
            "harga_kemarin": None,
            "perubahan_rp": None,
            "perubahan_persen": None,
            "satuan": "kg",
            "wilayah": price_data.get("wilayah", DEFAULT_WILAYAH_LABEL),
            "pasar": price_data.get("pasar", DEFAULT_PASAR_LABEL),
            "tanggal_data": price_data.get("tanggal_data"),
            "waktu_pembaruan": price_data.get("waktu_pembaruan"),
            "harga_tersedia": False,
            "keterangan": "Kelas tidak memiliki padanan komoditas pada data harga.",
        }
