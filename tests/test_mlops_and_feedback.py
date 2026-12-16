"""Pengujian unit & integrasi Active Learning Feedback (/feedback), /model/latest, & MLOps pipeline."""

from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import COMMODITY_MAPPINGS
from app.main import create_app
from app.schemas.feedback import FeedbackBoundingBox
from app.services.feedback_service import (
    FeedbackService,
    build_pascal_voc_xml,
    sanitize_image_and_scale_boxes,
)
from app.services.model_metadata_service import ModelMetadataService
from app.services.price_service import PriceService
from mlops.check_roboflow_version import evaluate_retrain_trigger, fetch_latest_roboflow_version
from mlops.quality_gate import EXPECTED_CLASSES, evaluate_quality_gate, promote_model_artifacts
from mlops.run_kaggle_retrain import parse_kaggle_status
from app.services.scraper_service import PihpsScraperService
from app.services.vision_service import VisionService


class FakePihpsScraperService(PihpsScraperService):
    def fetch_grid(self, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], str]:
        return (
            {
                "data": [
                    {"no": "V", "name": "Bawang Merah", "11/12/2026": "37,250"},
                    {"no": "1", "name": "Cabai Rawit Hijau", "11/12/2026": "46,000"},
                ]
            },
            "2026-12-12",
        )


class FakeVisionService(VisionService):
    def __init__(self) -> None:
        super().__init__(weights_path=Path("fake.pt"))
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        self._loaded = True


def _make_jpeg_with_exif(width: int = 1600, height: int = 1200) -> bytes:
    img = Image.new("RGB", (width, height), color=(180, 40, 40))
    exif = img.getexif()
    exif[271] = "SecretPhoneBrand"   # Make
    exif[272] = "SecretPhoneModel"   # Model
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


class _FakeHttpResponse:
    def __init__(self, status_code: int = 200, payload: dict[str, Any] | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeRoboflowSession:
    def __init__(self, duplicate: bool = False, annotate_status: int = 200) -> None:
        self.calls: list[dict[str, Any]] = []
        self.duplicate = duplicate
        self.annotate_status = annotate_status

    def post(self, url: str, **kwargs: Any) -> _FakeHttpResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        if "/upload" in url:
            return _FakeHttpResponse(
                200,
                {"id": "rf_img_123", "success": True, "duplicate": self.duplicate},
            )
        if "/annotate/" in url:
            return _FakeHttpResponse(self.annotate_status, {"success": self.annotate_status < 400})
        return _FakeHttpResponse(404, {"error": "not found"})

    def get(self, url: str, **kwargs: Any) -> _FakeHttpResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return _FakeHttpResponse(
            200,
            {
                "versions": [
                    {"id": "ws/hargain/1"},
                    {"id": "ws/hargain/3"},
                    {"id": "ws/hargain/2"},
                ]
            },
        )


def test_sanitize_strips_exif_and_scales_boxes() -> None:
    raw = _make_jpeg_with_exif(2000, 1000)
    # Pastikan EXIF memang ada sebelum disanitasi
    with Image.open(io.BytesIO(raw)) as before:
        assert len(before.getexif()) >= 2

    boxes = [
        FeedbackBoundingBox(nama_kelas="bawang_merah", x1=200, y1=100, x2=600, y2=500),
    ]
    clean_bytes, w, h, scaled = sanitize_image_and_scale_boxes(
        raw_bytes=raw,
        boxes=boxes,
        source_width=2000,
        source_height=1000,
        max_edge_px=1000,
    )
    assert (w, h) == (1000, 500)
    assert len(scaled) == 1
    assert scaled[0].x1 == pytest.approx(100.0)
    assert scaled[0].y1 == pytest.approx(50.0)
    assert scaled[0].x2 == pytest.approx(300.0)
    assert scaled[0].y2 == pytest.approx(250.0)

    # Pastikan seluruh EXIF hilang total setelah sanitasi
    with Image.open(io.BytesIO(clean_bytes)) as after:
        assert len(after.getexif()) == 0
        assert after.size == (1000, 500)


def test_build_pascal_voc_xml_contains_exact_class_names() -> None:
    xml_str = build_pascal_voc_xml(
        filename="sample.jpg",
        width=640,
        height=480,
        boxes=[
            FeedbackBoundingBox(nama_kelas="cabai_rawit_hijau", x1=10, y1=20, x2=100, y2=200),
            FeedbackBoundingBox(nama_kelas="bawang_merah", x1=150, y1=80, x2=300, y2=280),
        ],
    )
    root = ET.fromstring(xml_str)
    names = [el.text for el in root.findall("./object/name")]
    assert names == ["cabai_rawit_hijau", "bawang_merah"]
    assert root.findtext("./size/width") == "640"
    assert root.findtext("./size/height") == "480"


def test_post_feedback_uploads_and_prelabels_to_roboflow(tmp_path: Path) -> None:
    fake_rf = _FakeRoboflowSession(duplicate=False)
    fb_service = FeedbackService(
        api_key="rf_test_key",
        project_id="hargain-proj",
        rate_limit_per_min=5,
        session=fake_rf,  # type: ignore[arg-type]
    )
    app = create_app(
        vision_service=FakeVisionService(),
        price_service=PriceService(
            scraper_service=FakePihpsScraperService(),
            cache_path=tmp_path / "cache.json",
            use_firestore=False,
        ),
        feedback_service=fb_service,
        model_metadata_service=ModelMetadataService(metadata_path=tmp_path / "missing.json"),
        preload_model=False,
    )
    client = TestClient(app)

    img_bytes = _make_jpeg_with_exif(800, 600)
    boxes_json = json.dumps(
        [{"nama_kelas": "bawang_merah", "x1": 50, "y1": 60, "x2": 300, "y2": 350}]
    )
    resp = client.post(
        "/feedback",
        files={"file": ("market.jpg", img_bytes, "image/jpeg")},
        data={"detections_json": boxes_json, "image_width": "800", "image_height": "600"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["roboflow_image_id"] == "rf_img_123"
    assert body["annotated"] is True
    assert body["jumlah_box_dikirim"] == 1
    assert body["duplicate"] is False
    assert len(fake_rf.calls) == 2
    assert "/upload" in fake_rf.calls[0]["url"]
    assert "/annotate/rf_img_123" in fake_rf.calls[1]["url"]
    assert fake_rf.calls[1]["params"]["isPrediction"] == "true"
    assert fake_rf.calls[1]["params"]["addToDataset"] == "false"


def test_post_feedback_unconfigured_returns_503_and_rate_limit_429(tmp_path: Path) -> None:
    app_unconf = create_app(
        vision_service=FakeVisionService(),
        price_service=PriceService(
            scraper_service=FakePihpsScraperService(),
            cache_path=tmp_path / "cache.json",
            use_firestore=False,
        ),
        feedback_service=FeedbackService(api_key="", project_id=""),
        preload_model=False,
    )
    client_unconf = TestClient(app_unconf)
    img_bytes = _make_jpeg_with_exif(400, 300)
    r503 = client_unconf.post("/feedback", files={"file": ("a.jpg", img_bytes, "image/jpeg")})
    assert r503.status_code == 503

    # Rate limit test (limit = 1/min)
    fake_rf = _FakeRoboflowSession(duplicate=True)
    app_rl = create_app(
        vision_service=FakeVisionService(),
        price_service=PriceService(
            scraper_service=FakePihpsScraperService(),
            cache_path=tmp_path / "cache2.json",
            use_firestore=False,
        ),
        feedback_service=FeedbackService(
            api_key="k",
            project_id="p",
            rate_limit_per_min=1,
            session=fake_rf,  # type: ignore[arg-type]
        ),
        preload_model=False,
    )
    client_rl = TestClient(app_rl)
    r1 = client_rl.post("/feedback", files={"file": ("a.jpg", img_bytes, "image/jpeg")})
    assert r1.status_code == 200
    assert r1.json()["duplicate"] is True
    r2 = client_rl.post("/feedback", files={"file": ("a.jpg", img_bytes, "image/jpeg")})
    assert r2.status_code == 429


def test_get_model_latest_and_health_expose_model_info(tmp_path: Path) -> None:
    meta_path = tmp_path / "model_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_version": "rf-v3",
                "roboflow_version": 3,
                "metrics": {"map50": 0.8512, "f1": 0.82},
                "classes": [c.nama_kelas for c in COMMODITY_MAPPINGS],
                "tflite_url": "https://example.com/best_float32.tflite",
            }
        ),
        encoding="utf-8",
    )
    app = create_app(
        vision_service=FakeVisionService(),
        price_service=PriceService(
            scraper_service=FakePihpsScraperService(),
            cache_path=tmp_path / "cache.json",
            use_firestore=False,
        ),
        feedback_service=FeedbackService(api_key="k", project_id="p"),
        model_metadata_service=ModelMetadataService(metadata_path=meta_path),
        preload_model=False,
    )
    client = TestClient(app)

    r_model = client.get("/model/latest")
    assert r_model.status_code == 200
    assert r_model.json()["model_version"] == "rf-v3"
    assert r_model.json()["roboflow_version"] == 3
    assert r_model.json()["tflite_url"] == "https://example.com/best_float32.tflite"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["roboflow_feedback_enabled"] is True
    assert r_health.json()["model_version"] == "rf-v3"


def test_mlops_check_version_and_quality_gate_and_status(tmp_path: Path) -> None:
    fake_rf = _FakeRoboflowSession()
    latest = fetch_latest_roboflow_version("k", "ws", "hargain", session=fake_rf)  # type: ignore[arg-type]
    assert latest == 3

    should, target, _ = evaluate_retrain_trigger(current_version=2, latest_version=3)
    assert should is True and target == 3

    should_no, _, _ = evaluate_retrain_trigger(current_version=3, latest_version=3)
    assert should_no is False

    should_force, target_f, _ = evaluate_retrain_trigger(current_version=3, latest_version=3, force=True)
    assert should_force is True and target_f == 3

    # Quality Gate: pass, fail min mAP, fail regression, fail wrong class order
    current_meta = {"metrics": {"map50": 0.8304}}
    ok, reasons = evaluate_quality_gate(
        {"map50": 0.845, "classes": EXPECTED_CLASSES}, current_meta
    )
    assert ok is True and reasons == []

    ok_low, _ = evaluate_quality_gate(
        {"map50": 0.78, "classes": EXPECTED_CLASSES}, current_meta
    )
    assert ok_low is False

    ok_reg, _ = evaluate_quality_gate(
        {"map50": 0.81, "classes": EXPECTED_CLASSES}, current_meta
    )
    assert ok_reg is False

    ok_order, _ = evaluate_quality_gate(
        {"map50": 0.90, "classes": sorted(EXPECTED_CLASSES)}, current_meta
    )
    assert ok_order is False

    # Promote artifacts test
    out_dir = tmp_path / "kaggle_out"
    out_dir.mkdir()
    (out_dir / "best.pt").write_bytes(b"0" * 1_200_000)
    (out_dir / "best_float32.tflite").write_bytes(b"1" * 1024)
    models_dir = tmp_path / "models"
    promoted = promote_model_artifacts(
        output_dir=out_dir,
        models_dir=models_dir,
        roboflow_version=4,
        new_metrics={"map50": 0.855, "f1": 0.83, "precision": 0.84, "recall": 0.82},
        weights_url="https://example.com/best.pt",
        tflite_url="https://example.com/best_float32.tflite",
    )
    assert promoted["model_version"] == "rf-v4"
    assert (models_dir / "best.pt").exists()
    assert (models_dir / "model_metadata.json").exists()
    assert promoted["tflite_sha256"] is not None

    assert parse_kaggle_status('user/slug has status "complete"') == "complete"
    assert parse_kaggle_status('user/slug has status "running"') == "running"
    assert parse_kaggle_status('user/slug has status "error"') == "error"


def test_train_kernel_canonical_class_remap(tmp_path: Path) -> None:
    # Import fungsi remap dari template dengan placeholder aman
    src = Path("mlops/train_kernel_template.py").read_text(encoding="utf-8")
    ns: dict[str, Any] = {}
    exec(src.replace("__HARGAIN_CONFIG_JSON__", "{}"), ns)
    remap_fn = ns["remap_dataset_to_canonical_order"]

    ds = tmp_path / "rf_ds"
    (ds / "train" / "labels").mkdir(parents=True)
    (ds / "train" / "images").mkdir(parents=True)
    # Roboflow default alphabetical order (bawang_merah=0, cabai_merah_besar=2)
    alpha_names = sorted(EXPECTED_CLASSES)
    (ds / "data.yaml").write_text(
        yaml.safe_dump({"train": "train/images", "val": "train/images", "nc": 10, "names": alpha_names}),
        encoding="utf-8",
    )
    # Index 0 in alphabetical is bawang_merah -> canonical index 4!
    lbl = ds / "train" / "labels" / "img1.txt"
    lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    out_yaml = remap_fn(ds)
    new_cfg = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert [new_cfg["names"][i] for i in range(10)] == EXPECTED_CLASSES
    assert lbl.read_text(encoding="utf-8").strip().startswith("4 ")
