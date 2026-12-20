"""Konfigurasi aplikasi dan pemetaan eksplisit 10 kelas YOLOv11 ke komoditas PIHPS Bank Indonesia."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CACHE_PATH = PROJECT_ROOT / "runtime" / "price_cache.json"
CANONICAL_MODEL_WEIGHTS = PROJECT_ROOT / "models" / "best.pt"
LEGACY_MODEL_WEIGHTS = (
    PROJECT_ROOT / "runs" / "train" / "yolo11n_v18_20261210" / "weights" / "best.pt"
)
DEFAULT_MODEL_WEIGHTS = (
    CANONICAL_MODEL_WEIGHTS if CANONICAL_MODEL_WEIGHTS.exists() else LEGACY_MODEL_WEIGHTS
)
DEFAULT_MODEL_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

try:
    WIB_TZ = ZoneInfo("Asia/Jakarta")
except Exception:  # pragma: no cover - fallback bila tzdata Windows belum terpasang
    from datetime import timedelta, timezone

    WIB_TZ = timezone(timedelta(hours=7))  # type: ignore[assignment]

# Sumber data harga utama: SISKAPERBAPO Jawa Timur (Kabupaten Malang)
# Sumber data harga cadangan (backup): PIHPS Bank Indonesia
SISKAPERBAPO_SOURCE_NAME = "SISKAPERBAPO Jawa Timur"
SISKAPERBAPO_PAGE_URL = "https://siskaperbapo.jatimprov.go.id/harga/tabel"
SISKAPERBAPO_TABLE_URL = "https://siskaperbapo.jatimprov.go.id/harga/tabel.nodesign"
DEFAULT_SISKAPERBAPO_KABKOTA = os.getenv("SISKAPERBAPO_KABKOTA", "malangkab")

PIHPS_SOURCE_NAME = "PIHPS Bank Indonesia"
PIHPS_PAGE_URL = "https://www.bi.go.id/hargapangan/TabelHarga/PasarTradisionalDaerah"
PIHPS_GRID_URL = "https://www.bi.go.id/hargapangan/WebSite/TabelHarga/GetGridDataDaerah"
DEFAULT_PROVINCE_ID = 16       # Jawa Timur
DEFAULT_REGENCY_ID = 43        # Malang (fallback PIHPS)
DEFAULT_PRICE_TYPE_ID = 1      # Pasar Tradisional
DEFAULT_WILAYAH_LABEL = "Kabupaten Malang"
DEFAULT_PASAR_LABEL = "Pasar Tradisional"
DEFAULT_LOOKBACK_DAYS = 7      # Rentang hari untuk menangani akhir pekan / hari libur

REQUEST_TIMEOUT_SECONDS = float(os.getenv("SCRAPER_TIMEOUT_SECONDS", "20"))
CACHE_TTL_HOURS = float(os.getenv("PRICE_CACHE_TTL_HOURS", "24"))
DEFAULT_CONF_THRESHOLD = float(os.getenv("DEFAULT_CONF", "0.45"))
MIN_CONF_THRESHOLD = float(os.getenv("MIN_CONF", "0.0"))
DEFAULT_IMGSZ = int(os.getenv("DEFAULT_IMGSZ", "640"))
MAX_IMAGE_SIZE_BYTES = int(os.getenv("MAX_IMAGE_SIZE_BYTES", str(10 * 1024 * 1024)))

# Konfigurasi Firebase Firestore (Subbab 4.4.5, 4.5.2, 4.5.3)
FIRESTORE_PRICES_COLLECTION = os.getenv("FIRESTORE_PRICES_COLLECTION", "harga_komoditas")
FIRESTORE_META_COLLECTION = os.getenv("FIRESTORE_META_COLLECTION", "metadata_sistem")
FIRESTORE_META_DOC_ID = os.getenv("FIRESTORE_META_DOC_ID", "harga_terbaru")

# Konfigurasi Active Learning Feedback -> Roboflow Unassigned
ROBOFLOW_API_BASE_URL = os.getenv("ROBOFLOW_API_BASE_URL", "https://api.roboflow.com").rstrip("/")
FEEDBACK_RATE_LIMIT_PER_MIN = int(os.getenv("FEEDBACK_RATE_LIMIT_PER_MIN", "10"))
FEEDBACK_MAX_EDGE_PX = int(os.getenv("FEEDBACK_MAX_EDGE_PX", "1280"))
FEEDBACK_TIMEOUT_SECONDS = float(os.getenv("FEEDBACK_TIMEOUT_SECONDS", "25"))


@dataclass(frozen=True)
class CommodityMapping:
    class_id: int
    nama_kelas: str
    label_tampilan: str
    nama_pihps: str
    pihps_aliases: tuple[str, ...] = ()
    siskaperbapo_aliases: tuple[str, ...] = ()


# Urutan ID kelas mengikuti scripts/common.py (tidak boleh digeser).
# Pemetaan eksplisit 10/10 komoditas (utama: SISKAPERBAPO Kabupaten Malang, cadangan: PIHPS Bank Indonesia).
COMMODITY_MAPPINGS: tuple[CommodityMapping, ...] = (
    CommodityMapping(
        class_id=0,
        nama_kelas="cabai_merah_besar",
        label_tampilan="Cabai Merah Besar",
        nama_pihps="Cabai Merah Besar",
        siskaperbapo_aliases=("cabe merah besar", "cabai merah besar"),
    ),
    CommodityMapping(
        class_id=1,
        nama_kelas="cabai_merah_keriting",
        label_tampilan="Cabai Merah Keriting",
        nama_pihps="Cabai Merah Keriting",
        siskaperbapo_aliases=("cabe merah keriting", "cabai merah keriting"),
    ),
    CommodityMapping(
        class_id=2,
        nama_kelas="cabai_rawit_hijau",
        label_tampilan="Cabai Rawit Hijau",
        nama_pihps="Cabai Rawit Hijau",
        siskaperbapo_aliases=("cabe rawit hijau", "cabai rawit hijau"),
    ),
    CommodityMapping(
        class_id=3,
        nama_kelas="cabai_rawit_merah",
        label_tampilan="Cabai Rawit Merah",
        nama_pihps="Cabai Rawit Merah",
        siskaperbapo_aliases=("cabe rawit merah", "cabai rawit merah"),
    ),
    CommodityMapping(
        class_id=4,
        nama_kelas="bawang_merah",
        label_tampilan="Bawang Merah",
        nama_pihps="Bawang Merah",
        pihps_aliases=("bawang merah ukuran sedang",),
        siskaperbapo_aliases=("bawang merah",),
    ),
    CommodityMapping(
        class_id=5,
        nama_kelas="bawang_putih",
        label_tampilan="Bawang Putih",
        nama_pihps="Bawang Putih",
        pihps_aliases=("bawang putih ukuran sedang",),
        siskaperbapo_aliases=("bawang putih sinco/honan", "bawang putih"),
    ),
    CommodityMapping(
        class_id=6,
        nama_kelas="daging_sapi",
        label_tampilan="Daging Sapi",
        nama_pihps="Daging Sapi",
        pihps_aliases=("daging sapi kualitas 1",),
        siskaperbapo_aliases=("daging sapi paha belakang", "daging sapi"),
    ),
    CommodityMapping(
        class_id=7,
        nama_kelas="daging_ayam_ras",
        label_tampilan="Daging Ayam Ras",
        nama_pihps="Daging Ayam Ras Segar",
        pihps_aliases=("daging ayam",),
        siskaperbapo_aliases=("daging ayam ras",),
    ),
    CommodityMapping(
        class_id=8,
        nama_kelas="telur_ayam_ras",
        label_tampilan="Telur Ayam Ras",
        nama_pihps="Telur Ayam Ras Segar",
        pihps_aliases=("telur ayam",),
        siskaperbapo_aliases=("telur ayam ras",),
    ),
    CommodityMapping(
        class_id=9,
        nama_kelas="gula_pasir",
        label_tampilan="Gula Pasir",
        nama_pihps="Gula Pasir Lokal",
        pihps_aliases=("gula pasir",),
        siskaperbapo_aliases=("gula kristal putih", "gula pasir"),
    ),
)

MAPPING_BY_CLASS: dict[str, CommodityMapping] = {
    item.nama_kelas: item for item in COMMODITY_MAPPINGS
}


def get_model_weights_path() -> Path:
    env_path = os.getenv("MODEL_WEIGHTS")
    if env_path:
        return Path(env_path)
    return CANONICAL_MODEL_WEIGHTS if CANONICAL_MODEL_WEIGHTS.exists() else LEGACY_MODEL_WEIGHTS


def get_model_metadata_path() -> Path:
    env_path = os.getenv("MODEL_METADATA_PATH")
    return Path(env_path) if env_path else DEFAULT_MODEL_METADATA_PATH


def get_roboflow_api_key() -> str | None:
    value = os.getenv("ROBOFLOW_API_KEY", "").strip()
    return value or None


def get_roboflow_project_id() -> str | None:
    value = os.getenv("ROBOFLOW_PROJECT_ID", "").strip()
    return value or None


def get_roboflow_workspace() -> str | None:
    value = os.getenv("ROBOFLOW_WORKSPACE", "").strip()
    return value or None


def get_cache_path() -> Path:
    env_path = os.getenv("PRICE_CACHE_PATH")
    return Path(env_path) if env_path else DEFAULT_CACHE_PATH


def get_model_device() -> str | None:
    value = os.getenv("MODEL_DEVICE", "").strip()
    return value or None


def get_firebase_credentials_path() -> str | None:
    value = (
        os.getenv("FIREBASE_CREDENTIALS_PATH")
        or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        or ""
    ).strip()
    return value or None


def get_firebase_credentials_json() -> str | None:
    """Service account JSON mentah atau base64 (untuk Secrets CI/CD & Container Apps)."""
    value = os.getenv("FIREBASE_CREDENTIALS_JSON", "").strip()
    return value or None


def get_firestore_project_id() -> str | None:
    value = (
        os.getenv("FIRESTORE_PROJECT_ID")
        or os.getenv("GOOGLE_CLOUD_PROJECT")
        or ""
    ).strip()
    return value or None


def is_firestore_enabled() -> bool:
    """Aktifkan Firestore bila diminta eksplisit atau kredensial/project GCP tersedia."""
    mode = os.getenv("PRICE_STORAGE_BACKEND", "auto").strip().lower()
    if mode == "local":
        return False
    if mode == "firestore":
        return True
    explicit = os.getenv("FIREBASE_ENABLED", "").strip().lower()
    if explicit in {"1", "true", "yes"}:
        return True
    if explicit in {"0", "false", "no"}:
        return False
    return bool(
        get_firebase_credentials_json()
        or get_firebase_credentials_path()
        or get_firestore_project_id()
    )
