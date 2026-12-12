"""Repository penyimpanan & cache harga pangan pada Firestore.

Struktur koleksi Firestore:
- `harga_komoditas/<nama_kelas>` -> dokumen harga acuan per komoditas
- `metadata_sistem/harga_terbaru` -> metadata wilayah, tanggal data, waktu pembaruan, & status terakhir
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any

from app.core.config import (
    DEFAULT_PASAR_LABEL,
    DEFAULT_PRICE_TYPE_ID,
    DEFAULT_PROVINCE_ID,
    DEFAULT_REGENCY_ID,
    DEFAULT_WILAYAH_LABEL,
    FIRESTORE_META_COLLECTION,
    FIRESTORE_META_DOC_ID,
    FIRESTORE_PRICES_COLLECTION,
    PIHPS_PAGE_URL,
    PIHPS_SOURCE_NAME,
    get_firebase_credentials_json,
    get_firebase_credentials_path,
    get_firestore_project_id,
)

logger = logging.getLogger(__name__)


def parse_service_account_json(raw_secret: str) -> dict[str, Any]:
    """Parse kredensial service account dari JSON string mentah atau base64."""
    text = raw_secret.strip()
    if not text.startswith("{"):
        try:
            text = base64.b64decode(text).decode("utf-8")
        except Exception as exc:
            raise FirestoreRepositoryError("FIREBASE_CREDENTIALS_JSON bukan JSON atau base64 valid.") from exc
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FirestoreRepositoryError(f"FIREBASE_CREDENTIALS_JSON tidak valid: {exc}") from exc
    if not isinstance(parsed, dict) or "client_email" not in parsed or "private_key" not in parsed:
        raise FirestoreRepositoryError("FIREBASE_CREDENTIALS_JSON tidak memuat field service account yang valid.")
    return parsed


class FirestoreRepositoryError(RuntimeError):
    """Kesalahan saat membaca atau menulis data harga ke Firebase Firestore."""


class FirestorePriceRepository:
    """Adapter Firebase Firestore untuk snapshot harga harian PIHPS Bank Indonesia."""

    def __init__(
        self,
        client: Any | None = None,
        prices_collection: str = FIRESTORE_PRICES_COLLECTION,
        meta_collection: str = FIRESTORE_META_COLLECTION,
        meta_doc_id: str = FIRESTORE_META_DOC_ID,
    ) -> None:
        self._client = client
        self.prices_collection = prices_collection
        self.meta_collection = meta_collection
        self.meta_doc_id = meta_doc_id

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            import firebase_admin
            from firebase_admin import credentials, firestore
        except ImportError as exc:
            raise FirestoreRepositoryError(
                "Paket 'firebase-admin' belum terpasang. Jalankan: pip install -r requirements-app.txt"
            ) from exc

        try:
            if not firebase_admin._apps:
                cred_json = get_firebase_credentials_json()
                cred_path = get_firebase_credentials_path()
                project_id = get_firestore_project_id()
                options = {"projectId": project_id} if project_id else None

                if cred_json:
                    cred = credentials.Certificate(parse_service_account_json(cred_json))
                    firebase_admin.initialize_app(cred, options=options)
                elif cred_path:
                    cred = credentials.Certificate(cred_path)
                    firebase_admin.initialize_app(cred, options=options)
                else:
                    cred = credentials.ApplicationDefault()
                    firebase_admin.initialize_app(cred, options=options)

            self._client = firestore.client()
            return self._client
        except Exception as exc:
            raise FirestoreRepositoryError(f"Gagal menginisialisasi Firebase Firestore: {exc}") from exc

    def load(self) -> dict[str, Any] | None:
        """Baca snapshot harga terakhir dari Firestore."""
        try:
            db = self._get_client()
            meta_snap = db.collection(self.meta_collection).document(self.meta_doc_id).get()
            if not meta_snap.exists:
                return None

            meta = meta_snap.to_dict() or {}
            komoditas: dict[str, dict[str, Any]] = {}
            for doc in db.collection(self.prices_collection).stream():
                data = doc.to_dict() or {}
                key = str(data.get("nama_kelas_model") or doc.id)
                komoditas[key] = data

            if not komoditas:
                return None

            return {
                "sumber": meta.get("sumber", PIHPS_SOURCE_NAME),
                "url_sumber": meta.get("url_sumber", PIHPS_PAGE_URL),
                "province_id": meta.get("province_id", DEFAULT_PROVINCE_ID),
                "regency_id": meta.get("regency_id", DEFAULT_REGENCY_ID),
                "price_type_id": meta.get("price_type_id", DEFAULT_PRICE_TYPE_ID),
                "wilayah": meta.get("wilayah", DEFAULT_WILAYAH_LABEL),
                "pasar": meta.get("pasar", DEFAULT_PASAR_LABEL),
                "daftar_pasar": meta.get("daftar_pasar"),
                "tanggal_data": meta.get("tanggal_data"),
                "waktu_pembaruan": meta.get("waktu_pembaruan"),
                "jumlah_komoditas_valid": meta.get(
                    "jumlah_komoditas_valid",
                    sum(1 for item in komoditas.values() if item.get("harga_tersedia")),
                ),
                "komoditas": komoditas,
                "semua_komoditas_sumber": meta.get("semua_komoditas_sumber", []),
            }
        except FirestoreRepositoryError:
            raise
        except Exception as exc:
            raise FirestoreRepositoryError(f"Gagal membaca data harga dari Firestore: {exc}") from exc

    def save(self, payload: dict[str, Any]) -> None:
        """Simpan seluruh komoditas tervalidasi dan metadata secara atomik via batch write."""
        komoditas_map = payload.get("komoditas")
        if not isinstance(komoditas_map, dict) or not komoditas_map:
            raise FirestoreRepositoryError("Data komoditas kosong; penyimpanan ke Firestore dibatalkan.")

        try:
            db = self._get_client()
            batch = db.batch()

            for nama_kelas, item in komoditas_map.items():
                doc_ref = db.collection(self.prices_collection).document(nama_kelas)
                batch.set(doc_ref, item)

            meta_doc = {
                "sumber": payload.get("sumber", PIHPS_SOURCE_NAME),
                "url_sumber": payload.get("url_sumber", PIHPS_PAGE_URL),
                "province_id": payload.get("province_id", DEFAULT_PROVINCE_ID),
                "regency_id": payload.get("regency_id", DEFAULT_REGENCY_ID),
                "price_type_id": payload.get("price_type_id", DEFAULT_PRICE_TYPE_ID),
                "wilayah": payload.get("wilayah", DEFAULT_WILAYAH_LABEL),
                "pasar": payload.get("pasar", DEFAULT_PASAR_LABEL),
                "daftar_pasar": payload.get("daftar_pasar"),
                "tanggal_data": payload.get("tanggal_data"),
                "waktu_pembaruan": payload.get("waktu_pembaruan"),
                "jumlah_komoditas_valid": payload.get("jumlah_komoditas_valid", 0),
                "status_terakhir": "success",
                "error_terakhir": None,
            }
            meta_ref = db.collection(self.meta_collection).document(self.meta_doc_id)
            batch.set(meta_ref, meta_doc, merge=True)
            batch.commit()
        except FirestoreRepositoryError:
            raise
        except Exception as exc:
            raise FirestoreRepositoryError(f"Gagal menyimpan data harga ke Firestore: {exc}") from exc

    def record_scrape_failure(self, error_message: str, failed_at: str) -> None:
        """Catat kegagalan scraping di dokumen metadata tanpa menimpa data harga valid."""
        try:
            db = self._get_client()
            meta_ref = db.collection(self.meta_collection).document(self.meta_doc_id)
            meta_ref.set(
                {
                    "status_terakhir": "failed",
                    "error_terakhir": error_message,
                    "waktu_gagal_terakhir": failed_at,
                },
                merge=True,
            )
        except Exception as exc:
            logger.warning("Gagal mencatat status error scraping ke Firestore: %s", exc)
