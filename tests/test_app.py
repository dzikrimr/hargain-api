"""Pengujian unit & integrasi layanan HargAIn (PIHPS Kota Malang + YOLOv11 + Firestore)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from app.repositories.firestore_price_repository import (
    FirestorePriceRepository,
    FirestoreRepositoryError,
    parse_service_account_json,
)
from app.services.price_service import PriceService
from app.services.scraper_service import (
    PihpsScraperService,
    ScraperError,
    parse_pihps_grid_payload,
    parse_rupiah_int,
)
from app.services.vision_service import VisionService

SAMPLE_PIHPS_PAYLOAD: dict[str, Any] = {
    "data": [
        {"no": "1", "name": "Cabai Merah Besar", "10/12/2026": "45,000", "11/12/2026": "45,000"},
        {"no": "2", "name": "Cabai Merah Keriting", "10/12/2026": "62,500", "11/12/2026": "62,500"},
        {"no": "1", "name": "Cabai Rawit Hijau", "10/12/2026": "46,000", "11/12/2026": "46,000"},
        {"no": "2", "name": "Cabai Rawit Merah", "10/12/2026": "73,500", "11/12/2026": "73,000"},
        {"no": "V", "name": "Bawang Merah", "10/12/2026": "37,250", "11/12/2026": "37,250"},
        {"no": "VI", "name": "Bawang Putih", "10/12/2026": "31,500", "11/12/2026": "31,000"},
        {"no": "III", "name": "Daging Sapi", "10/12/2026": "138,750", "11/12/2026": "138,750"},
        {"no": "1", "name": "Daging Ayam Ras Segar", "10/12/2026": "37,500", "11/12/2026": "37,500"},
        {"no": "1", "name": "Telur Ayam Ras Segar", "10/12/2026": "26,500", "11/12/2026": "27,000"},
        {"no": "2", "name": "Gula Pasir Lokal", "10/12/2026": "18,900", "11/12/2026": "18,900"},
    ]
}


class FakePihpsScraperService(PihpsScraperService):
    def __init__(self, payload: dict[str, Any] | None = None, fail_with: Exception | None = None) -> None:
        super().__init__()
        self.payload = payload or SAMPLE_PIHPS_PAYLOAD
        self.fail_with = fail_with

    def fetch_siskaperbapo(
        self,
        tanggal: str | None = None,
        lookback_days: int = 7,
    ) -> tuple[str, str]:
        if self.fail_with is not None:
            raise self.fail_with
        html = getattr(self, "siskaperbapo_html", None)
        if html is None:
            raise ScraperError("Mock SISKAPERBAPO nonaktif, uji fallback PIHPS")
        return html, tanggal or "2026-12-12"

    def fetch_grid(
        self,
        tanggal: str | None = None,
        province_id: int = 16,
        regency_id: int = 43,
        price_type_id: int = 1,
        lookback_days: int = 7,
    ) -> tuple[dict[str, Any], str]:
        if self.fail_with is not None:
            raise self.fail_with
        return self.payload, tanggal or "2026-12-12"


class FakeVisionService(VisionService):
    def __init__(self, fake_detections: list[dict[str, Any]] | None = None) -> None:
        super().__init__(weights_path=Path("fake.pt"))
        self._fake_detections = fake_detections or []
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True

    def predict(self, raw_bytes: bytes, conf: float = 0.25) -> dict[str, Any]:
        image = self.decode_and_validate_image(raw_bytes)
        width, height = image.size
        grouped: dict[str, dict[str, Any]] = {}
        kept = [d for d in self._fake_detections if d["confidence"] >= conf]
        for det in kept:
            cls = det["nama_kelas"]
            if cls not in grouped:
                grouped[cls] = {
                    "class_id": det["class_id"],
                    "nama_kelas": cls,
                    "label_tampilan": det["label_tampilan"],
                    "jumlah_deteksi": 1,
                    "confidence_tertinggi": det["confidence"],
                }
            else:
                grouped[cls]["jumlah_deteksi"] += 1
                grouped[cls]["confidence_tertinggi"] = max(
                    grouped[cls]["confidence_tertinggi"], det["confidence"]
                )
        return {
            "image_width": width,
            "image_height": height,
            "conf_threshold": conf,
            "jumlah_deteksi": len(kept),
            "detections": kept,
            "komoditas_terdeteksi": sorted(grouped.values(), key=lambda x: x["class_id"]),
        }


class _FakeDocSnapshot:
    def __init__(self, doc_id: str, data: dict[str, Any] | None) -> None:
        self.id = doc_id
        self._data = data

    @property
    def exists(self) -> bool:
        return self._data is not None

    def to_dict(self) -> dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None


class _FakeDocRef:
    def __init__(self, store: dict[str, dict[str, Any]], doc_id: str) -> None:
        self._store = store
        self.id = doc_id

    def get(self) -> _FakeDocSnapshot:
        return _FakeDocSnapshot(self.id, self._store.get(self.id))

    def set(self, data: dict[str, Any], merge: bool = False) -> None:
        if merge and self.id in self._store:
            self._store[self.id].update(data)
        else:
            self._store[self.id] = dict(data)


class _FakeCollection:
    def __init__(self, store: dict[str, dict[str, Any]]) -> None:
        self._store = store

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self._store, doc_id)

    def stream(self) -> list[_FakeDocSnapshot]:
        return [_FakeDocSnapshot(doc_id, data) for doc_id, data in self._store.items()]


class _FakeBatch:
    def __init__(self) -> None:
        self._ops: list[tuple[_FakeDocRef, dict[str, Any], bool]] = []

    def set(self, doc_ref: _FakeDocRef, data: dict[str, Any], merge: bool = False) -> None:
        self._ops.append((doc_ref, dict(data), merge))

    def commit(self) -> None:
        for doc_ref, data, merge in self._ops:
            doc_ref.set(data, merge=merge)


class _FakeFirestoreClient:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}

    def collection(self, name: str) -> _FakeCollection:
        return _FakeCollection(self.collections.setdefault(name, {}))

    def batch(self) -> _FakeBatch:
        return _FakeBatch()


def make_test_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=(200, 100, 50)).save(buf, format="PNG")
    return buf.getvalue()


def test_parse_rupiah_int() -> None:
    assert parse_rupiah_int("138,750") == 138750
    assert parse_rupiah_int("137.600") == 137600
    assert parse_rupiah_int("-1,200") == -1200
    assert parse_rupiah_int("-") is None
    assert parse_rupiah_int(None) is None


def test_parse_pihps_maps_all_10_commodities_including_cabai_rawit_hijau() -> None:
    parsed = parse_pihps_grid_payload(SAMPLE_PIHPS_PAYLOAD, requested_date="2026-12-12")
    assert parsed["sumber"] == "PIHPS Bank Indonesia"
    assert parsed["wilayah"] == "Kabupaten Malang"
    assert parsed["pasar"] == "Pasar Tradisional"
    assert parsed["tanggal_data"] == "2026-12-11"
    assert parsed["jumlah_komoditas_valid"] == 10
    assert parsed["komoditas"]["cabai_rawit_hijau"]["harga_tersedia"] is True
    assert parsed["komoditas"]["cabai_rawit_hijau"]["harga_per_kg"] == 46000
    assert parsed["komoditas"]["bawang_merah"]["harga_per_kg"] == 37250
    assert parsed["komoditas"]["gula_pasir"]["harga_per_kg"] == 18900
    assert parsed["komoditas"]["telur_ayam_ras"]["perubahan_rp"] == 500


def test_siskaperbapo_primary_with_pihps_backup() -> None:
    scraper = FakePihpsScraperService()
    scraper.siskaperbapo_html = """
    <table>
      <tr><td></td><td>- Gula Kristal Putih</td><td>kg</td><td>17.500</td><td>17.500</td><td>0</td><td>0,00%</td></tr>
      <tr><td></td><td>- Daging Sapi Paha Belakang</td><td>kg</td><td>137.000</td><td>137.000</td><td>0</td><td>0,00%</td></tr>
      <tr><td></td><td>- Daging Ayam Ras</td><td>kg</td><td>36.400</td><td>36.400</td><td>0</td><td>0,00%</td></tr>
      <tr><td></td><td>- Telur Ayam Ras</td><td>kg</td><td>27.100</td><td>27.100</td><td>0</td><td>0,00%</td></tr>
      <tr><td></td><td>- Cabe Merah Keriting</td><td>kg</td><td>61.400</td><td>61.400</td><td>0</td><td>0,00%</td></tr>
      <tr><td></td><td>- Cabe Merah Besar</td><td>kg</td><td>53.000</td><td>53.000</td><td>0</td><td>0,00%</td></tr>
      <tr><td></td><td>- Cabe Rawit Merah</td><td>kg</td><td>64.000</td><td>64.000</td><td>0</td><td>0,00%</td></tr>
      <tr><td></td><td>- Bawang Merah</td><td>kg</td><td>29.600</td><td>29.600</td><td>0</td><td>0,00%</td></tr>
      <tr><td></td><td>- Bawang Putih Sinco/Honan</td><td>kg</td><td>26.800</td><td>26.800</td><td>0</td><td>0,00%</td></tr>
    </table>
    """
    result = scraper.scrape(tanggal="2026-12-20")
    assert result["wilayah"] == "Kabupaten Malang"
    assert "SISKAPERBAPO Jawa Timur" in result["sumber"]
    assert "PIHPS Bank Indonesia" in result["sumber"]
    assert result["jumlah_komoditas_valid"] == 10
    assert result["komoditas"]["bawang_merah"]["harga_per_kg"] == 29600
    assert result["komoditas"]["gula_pasir"]["harga_per_kg"] == 17500
    assert result["komoditas"]["cabai_rawit_hijau"]["harga_per_kg"] == 46000


def test_parse_pihps_raises_when_structure_broken() -> None:
    with pytest.raises(ScraperError):
        parse_pihps_grid_payload({"unexpected": []}, requested_date="2026-12-12")


def test_price_service_preserves_cache_when_refresh_fails(tmp_path: Path) -> None:
    scraper = FakePihpsScraperService()
    service = PriceService(scraper_service=scraper, cache_path=tmp_path / "price_cache.json", use_firestore=False)
    first = service.refresh(tanggal="2026-12-12")
    assert first["jumlah_komoditas_valid"] == 10

    service._memory_cache["waktu_pembaruan"] = "2026-12-01T08:00:00+07:00"  # type: ignore[index]
    scraper.fail_with = ScraperError("Timeout koneksi PIHPS")

    data, dari_cache, peringatan = service.get_prices(auto_refresh=True)
    assert dari_cache is True
    assert peringatan is not None
    assert data["komoditas"]["cabai_rawit_hijau"]["harga_per_kg"] == 46000


def test_api_estimate_and_validation_rules(tmp_path: Path) -> None:
    price_service = PriceService(
        scraper_service=FakePihpsScraperService(),
        cache_path=tmp_path / "price_cache.json",
        use_firestore=False,
    )
    price_service.refresh(tanggal="2026-12-12")

    app = create_app(vision_service=FakeVisionService(), price_service=price_service, preload_model=False)
    client = TestClient(app)

    resp = client.post(
        "/estimate",
        json={
            "items": [
                {"nama_kelas": "cabai_rawit_hijau", "kuantitas_kg": 0.5},  # 46000 * 0.5 = 23000
                {"nama_kelas": "telur_ayam_ras", "kuantitas_kg": 2},       # 27000 * 2 = 54000
                {"nama_kelas": "kelas_tidak_dikenal", "kuantitas_kg": 1},  # tidak ada padanan
                {"nama_kelas": "gula_pasir", "kuantitas_kg": -1},          # kuantitas invalid
            ]
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_estimasi"] == 77000.0
    assert body["jumlah_item_dihitung"] == 2
    assert body["jumlah_item_dilewati"] == 2
    assert any("dilewati" in note for note in body["catatan"])


def test_api_predict_invalid_image_and_predict_and_estimate(tmp_path: Path) -> None:
    price_service = PriceService(
        scraper_service=FakePihpsScraperService(),
        cache_path=tmp_path / "price_cache.json",
        use_firestore=False,
    )
    price_service.refresh(tanggal="2026-12-12")

    fake_vision = FakeVisionService(
        fake_detections=[
            {
                "class_id": 4,
                "nama_kelas": "bawang_merah",
                "label_tampilan": "Bawang Merah",
                "confidence": 0.91,
                "x1": 10.0,
                "y1": 20.0,
                "x2": 100.0,
                "y2": 120.0,
            },
            {
                "class_id": 4,
                "nama_kelas": "bawang_merah",
                "label_tampilan": "Bawang Merah",
                "confidence": 0.85,
                "x1": 110.0,
                "y1": 20.0,
                "x2": 200.0,
                "y2": 120.0,
            },
            {
                "class_id": 2,
                "nama_kelas": "cabai_rawit_hijau",
                "label_tampilan": "Cabai Rawit Hijau",
                "confidence": 0.88,
                "x1": 210.0,
                "y1": 30.0,
                "x2": 300.0,
                "y2": 150.0,
            },
        ]
    )

    app = create_app(vision_service=fake_vision, price_service=price_service, preload_model=False)
    client = TestClient(app)

    bad = client.post("/predict", files={"file": ("broken.jpg", b"not-an-image", "image/jpeg")})
    assert bad.status_code == 400

    res = client.post(
        "/predict-and-estimate",
        files={"file": ("sample.png", make_test_png_bytes(), "image/png")},
        data={
            "quantities_json": '{"bawang_merah": 0.5, "cabai_rawit_hijau": 0.25}',
            "default_quantity_kg": "1.0",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["prediksi"]["jumlah_deteksi"] == 3
    assert len(body["prediksi"]["komoditas_terdeteksi"]) == 2
    # 37250 * 0.5 + 46000 * 0.25 = 18625 + 11500 = 30125
    assert body["estimasi"]["total_estimasi"] == 30125.0
    assert body["estimasi"]["jumlah_item_dihitung"] == 2


def test_firestore_repository_roundtrip_and_failure_audit(tmp_path: Path) -> None:
    fake_db = _FakeFirestoreClient()
    fs_repo = FirestorePriceRepository(client=fake_db)
    scraper = FakePihpsScraperService()
    service = PriceService(
        scraper_service=scraper,
        cache_path=tmp_path / "price_cache.json",
        firestore_repository=fs_repo,
    )

    assert service.storage_backend == "firestore"
    service.refresh(tanggal="2026-12-12")

    assert len(fake_db.collections["harga_komoditas"]) == 10
    assert fake_db.collections["harga_komoditas"]["cabai_rawit_hijau"]["harga_per_kg"] == 46000
    assert fake_db.collections["metadata_sistem"]["harga_terbaru"]["status_terakhir"] == "success"

    reader = PriceService(
        scraper_service=scraper,
        cache_path=tmp_path / "nonexistent.json",
        firestore_repository=fs_repo,
    )
    loaded = reader.load_cache()
    assert loaded is not None
    assert loaded["komoditas"]["daging_sapi"]["harga_per_kg"] == 138750

    scraper.fail_with = ScraperError("PIHPS 503")
    with pytest.raises(ScraperError):
        service.refresh(tanggal="2026-12-13")

    assert fake_db.collections["harga_komoditas"]["cabai_rawit_hijau"]["harga_per_kg"] == 46000
    assert fake_db.collections["metadata_sistem"]["harga_terbaru"]["status_terakhir"] == "failed"

    app = create_app(vision_service=FakeVisionService(), price_service=service, preload_model=False)
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["price_storage_backend"] == "firestore"
    assert health["firestore_enabled"] is True


def test_parse_service_account_json_raw_and_base64() -> None:
    sample = {"client_email": "bot@test.iam.gserviceaccount.com", "private_key": "-----BEGIN PRIVATE KEY-----\nabc\n"}
    raw = json.dumps(sample)
    assert parse_service_account_json(raw)["client_email"] == sample["client_email"]

    encoded = base64.b64encode(raw.encode("utf-8")).decode("ascii")
    assert parse_service_account_json(encoded)["client_email"] == sample["client_email"]

    with pytest.raises(FirestoreRepositoryError):
        parse_service_account_json('{"missing": "fields"}')
