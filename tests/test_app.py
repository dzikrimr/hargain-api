"""Pengujian unit & integrasi layanan HargAIn."""

from __future__ import annotations

import io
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
    ScraperError,
    SiskaperbapoScraperService,
    parse_rupiah_int,
    parse_siskaperbapo_html,
)
from app.services.vision_service import VisionService

SAMPLE_HTML = """
<h3 class="page-header">Harga Rata-Rata Kabupaten Malang di Tingkat Konsumen Tanggal 2026-12-06 08:00:00</h3>
<div class="pasar"> Pasar : Pasar Lawang, Pasar Singosari, Pasar Kepanjen</div>
<table class="table">
  <tr><th>NO</th><th>NAMA BAHAN POKOK</th><th>SATUAN</th><th>HARGA KEMARIN</th><th>HARGA SEKARANG</th><th>PERUBAHAN (Rp)</th><th>PERUBAHAN (%)</th></tr>
  <tr><td>02</td><td>GULA</td><td></td><td>0</td><td>0</td><td></td><td></td></tr>
  <tr><td></td><td>- <span data-commodity-id="5">Gula Kristal Putih</span></td><td>kg</td><td>17.500</td><td>17.500</td><td>0</td><td>0,00%</td></tr>
  <tr><td>04</td><td>DAGING</td><td></td><td>0</td><td>0</td><td></td><td></td></tr>
  <tr><td></td><td>- <span data-commodity-id="10">Daging Sapi Paha Belakang</span></td><td>kg</td><td>137.000</td><td>137.600</td><td>600</td><td>0,44%</td></tr>
  <tr><td></td><td>- <span data-commodity-id="11">Daging Ayam Ras</span></td><td>kg</td><td>32.000</td><td>32.000</td><td>0</td><td>0,00%</td></tr>
  <tr><td>05</td><td>TELUR AYAM</td><td></td><td>0</td><td>0</td><td></td><td></td></tr>
  <tr><td></td><td>- <span data-commodity-id="13">Telur Ayam Ras</span></td><td>kg</td><td>24.900</td><td>24.900</td><td>0</td><td>0,00%</td></tr>
  <tr><td>12</td><td>CABE</td><td></td><td>0</td><td>0</td><td></td><td></td></tr>
  <tr><td></td><td>- <span data-commodity-id="21">Cabe Merah Keriting</span></td><td>kg</td><td>51.200</td><td>51.200</td><td>0</td><td>0,00%</td></tr>
  <tr><td></td><td>- <span data-commodity-id="22">Cabe Merah Besar</span></td><td>kg</td><td>34.600</td><td>34.600</td><td>0</td><td>0,00%</td></tr>
  <tr><td></td><td>- <span data-commodity-id="23">Cabe Rawit Merah</span></td><td>kg</td><td>59.600</td><td>59.600</td><td>0</td><td>0,00%</td></tr>
  <tr><td>13</td><td>BAWANG</td><td></td><td>0</td><td>0</td><td></td><td></td></tr>
  <tr><td></td><td>- <span data-commodity-id="24">Bawang Merah</span></td><td>kg</td><td>28.400</td><td>28.400</td><td>0</td><td>0,00%</td></tr>
  <tr><td></td><td>- <span data-commodity-id="25">Bawang Putih Sinco/Honan</span></td><td>kg</td><td>27.000</td><td>27.000</td><td>0</td><td>0,00%</td></tr>
</table>
"""


class FakeScraperService(SiskaperbapoScraperService):
    def __init__(self, html: str = SAMPLE_HTML, fail_with: Exception | None = None) -> None:
        super().__init__()
        self.html = html
        self.fail_with = fail_with

    def fetch_html(
        self,
        tanggal: str | None = None,
        kabkota: str = "malangkab",
        pasar: str = "",
    ) -> tuple[str, str]:
        if self.fail_with is not None:
            raise self.fail_with
        return self.html, tanggal or "2026-12-06"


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
    assert parse_rupiah_int("137.600") == 137600
    assert parse_rupiah_int("-1.200") == -1200
    assert parse_rupiah_int("0") == 0
    assert parse_rupiah_int("-") is None
    assert parse_rupiah_int("") is None


def test_parse_siskaperbapo_html_maps_9_available_and_marks_cabai_rawit_hijau_unavailable() -> None:
    parsed = parse_siskaperbapo_html(SAMPLE_HTML, requested_date="2026-12-06")
    assert parsed["wilayah"] == "Kabupaten Malang"
    assert parsed["pasar"] == "Semua Pasar"
    assert parsed["tanggal_data"] == "2026-12-06"
    assert parsed["jumlah_komoditas_valid"] == 9
    assert parsed["komoditas"]["bawang_merah"]["harga_per_kg"] == 28400
    assert parsed["komoditas"]["gula_pasir"]["harga_per_kg"] == 17500
    assert parsed["komoditas"]["daging_sapi"]["harga_per_kg"] == 137600
    assert parsed["komoditas"]["cabai_rawit_hijau"]["harga_tersedia"] is False
    assert parsed["komoditas"]["cabai_rawit_hijau"]["harga_per_kg"] is None


def test_parse_siskaperbapo_html_raises_when_structure_broken() -> None:
    with pytest.raises(ScraperError):
        parse_siskaperbapo_html("<html><body><p>Maintenance</p></body></html>", requested_date="2026-12-06")


def test_price_service_preserves_cache_when_refresh_fails(tmp_path: Path) -> None:
    scraper = FakeScraperService()
    service = PriceService(scraper_service=scraper, cache_path=tmp_path / "price_cache.json", use_firestore=False)
    first = service.refresh(tanggal="2026-12-06")
    assert first["jumlah_komoditas_valid"] == 9

    service._memory_cache["tanggal_data"] = "2026-12-01"  # type: ignore[index]
    scraper.fail_with = ScraperError("Timeout koneksi SISKAPERBAPO")

    data, dari_cache, peringatan = service.get_prices(auto_refresh=True)
    assert dari_cache is True
    assert peringatan is not None
    assert data["komoditas"]["bawang_merah"]["harga_per_kg"] == 28400


def test_api_estimate_and_validation_rules(tmp_path: Path) -> None:
    price_service = PriceService(
        scraper_service=FakeScraperService(),
        cache_path=tmp_path / "price_cache.json",
        use_firestore=False,
    )
    price_service.refresh(tanggal="2026-12-06")

    app = create_app(vision_service=FakeVisionService(), price_service=price_service, preload_model=False)
    client = TestClient(app)

    resp = client.post(
        "/estimate",
        json={
            "items": [
                {"nama_kelas": "bawang_merah", "kuantitas_kg": 0.5},
                {"nama_kelas": "telur_ayam_ras", "kuantitas_kg": 2},
                {"nama_kelas": "cabai_rawit_hijau", "kuantitas_kg": 1},
                {"nama_kelas": "gula_pasir", "kuantitas_kg": -1},
            ]
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_estimasi"] == 64000.0
    assert body["jumlah_item_dihitung"] == 2
    assert body["jumlah_item_dilewati"] == 2
    assert any("dilewati" in note for note in body["catatan"])


def test_api_predict_invalid_image_and_predict_and_estimate(tmp_path: Path) -> None:
    price_service = PriceService(
        scraper_service=FakeScraperService(),
        cache_path=tmp_path / "price_cache.json",
        use_firestore=False,
    )
    price_service.refresh(tanggal="2026-12-06")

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
                "class_id": 5,
                "nama_kelas": "bawang_putih",
                "label_tampilan": "Bawang Putih",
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
            "quantities_json": '{"bawang_merah": 0.5, "bawang_putih": 0.25}',
            "default_quantity_kg": "1.0",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["prediksi"]["jumlah_deteksi"] == 3
    assert len(body["prediksi"]["komoditas_terdeteksi"]) == 2
    assert body["estimasi"]["total_estimasi"] == 20950.0
    assert body["estimasi"]["jumlah_item_dihitung"] == 2


def test_firestore_repository_roundtrip_and_failure_audit(tmp_path: Path) -> None:
    fake_db = _FakeFirestoreClient()
    fs_repo = FirestorePriceRepository(client=fake_db)
    scraper = FakeScraperService()
    service = PriceService(
        scraper_service=scraper,
        cache_path=tmp_path / "price_cache.json",
        firestore_repository=fs_repo,
    )

    assert service.storage_backend == "firestore"
    service.refresh(tanggal="2026-12-06")

    assert len(fake_db.collections["harga_komoditas"]) == 10
    assert fake_db.collections["harga_komoditas"]["bawang_merah"]["harga_per_kg"] == 28400
    assert fake_db.collections["metadata_sistem"]["harga_terbaru"]["status_terakhir"] == "success"

    reader = PriceService(
        scraper_service=scraper,
        cache_path=tmp_path / "nonexistent.json",
        firestore_repository=fs_repo,
    )
    loaded = reader.load_cache()
    assert loaded is not None
    assert loaded["komoditas"]["daging_sapi"]["harga_per_kg"] == 137600
    assert loaded["komoditas"]["cabai_rawit_hijau"]["harga_tersedia"] is False

    scraper.fail_with = ScraperError("SISKAPERBAPO 503")
    with pytest.raises(ScraperError):
        service.refresh(tanggal="2026-12-07")

    assert fake_db.collections["harga_komoditas"]["bawang_merah"]["harga_per_kg"] == 28400
    assert fake_db.collections["metadata_sistem"]["harga_terbaru"]["status_terakhir"] == "failed"
    assert "503" in fake_db.collections["metadata_sistem"]["harga_terbaru"]["error_terakhir"]

    app = create_app(vision_service=FakeVisionService(), price_service=service, preload_model=False)
    client = TestClient(app)
    health = client.get("/health").json()
    assert health["price_storage_backend"] == "firestore"
    assert health["firestore_enabled"] is True


def test_parse_service_account_json_raw_and_base64() -> None:
    import base64
    import json

    sample = {"client_email": "bot@test.iam.gserviceaccount.com", "private_key": "-----BEGIN PRIVATE KEY-----\nabc\n"}
    raw = json.dumps(sample)
    assert parse_service_account_json(raw)["client_email"] == sample["client_email"]

    encoded = base64.b64encode(raw.encode("utf-8")).decode("ascii")
    assert parse_service_account_json(encoded)["client_email"] == sample["client_email"]

    with pytest.raises(FirestoreRepositoryError):
        parse_service_account_json('{"missing": "fields"}')
