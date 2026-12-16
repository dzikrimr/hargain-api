"""Layanan Active Learning Feedback: bersihkan EXIF & kirim foto terverifikasi + pre-label ke Roboflow."""

from __future__ import annotations

import io
import logging
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from datetime import datetime
from typing import Any

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import (
    FEEDBACK_MAX_EDGE_PX,
    FEEDBACK_RATE_LIMIT_PER_MIN,
    FEEDBACK_TIMEOUT_SECONDS,
    MAX_IMAGE_SIZE_BYTES,
    ROBOFLOW_API_BASE_URL,
    WIB_TZ,
    get_roboflow_api_key,
    get_roboflow_project_id,
)
from app.schemas.feedback import FeedbackBoundingBox

logger = logging.getLogger(__name__)


class FeedbackError(RuntimeError):
    """Base error untuk layanan feedback Roboflow."""


class FeedbackConfigError(FeedbackError):
    """Konfigurasi ROBOFLOW_API_KEY atau ROBOFLOW_PROJECT_ID belum disetel."""


class FeedbackValidationError(FeedbackError):
    """Input gambar atau bounding box tidak valid."""


class FeedbackRateLimitError(FeedbackError):
    """Klien melebihi batas pengiriman feedback per menit."""


class FeedbackUpstreamError(FeedbackError):
    """Gagal berkomunikasi dengan Roboflow Upload API."""


def sanitize_image_and_scale_boxes(
    raw_bytes: bytes,
    boxes: list[FeedbackBoundingBox],
    source_width: int | None = None,
    source_height: int | None = None,
    max_edge_px: int = FEEDBACK_MAX_EDGE_PX,
) -> tuple[bytes, int, int, list[FeedbackBoundingBox]]:
    """Validasi gambar, buang seluruh metadata EXIF/GPS, resize aman, dan skalakan bounding box."""
    if not raw_bytes:
        raise FeedbackValidationError("File gambar kosong.")
    if len(raw_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise FeedbackValidationError(
            f"Ukuran gambar melebihi batas {MAX_IMAGE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb = transposed.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise FeedbackValidationError(f"Berkas gambar tidak valid atau rusak: {exc}") from exc

    orig_w, orig_h = rgb.size
    if orig_w <= 0 or orig_h <= 0:
        raise FeedbackValidationError("Dimensi gambar tidak valid.")

    ref_w = float(source_width) if source_width and source_width > 0 else float(orig_w)
    ref_h = float(source_height) if source_height and source_height > 0 else float(orig_h)

    target_w, target_h = orig_w, orig_h
    longest = max(orig_w, orig_h)
    if max_edge_px > 0 and longest > max_edge_px:
        ratio = max_edge_px / float(longest)
        target_w = max(1, int(round(orig_w * ratio)))
        target_h = max(1, int(round(orig_h * ratio)))
        rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

    # Encode ulang menjadi JPEG murni TANPA menyertakan blok EXIF/ICC/GPS
    out_buf = io.BytesIO()
    rgb.save(out_buf, format="JPEG", quality=88, optimize=True)
    clean_bytes = out_buf.getvalue()

    scale_x = target_w / ref_w
    scale_y = target_h / ref_h
    scaled_boxes: list[FeedbackBoundingBox] = []
    for box in boxes:
        x1 = max(0.0, min(float(target_w - 1), box.x1 * scale_x))
        y1 = max(0.0, min(float(target_h - 1), box.y1 * scale_y))
        x2 = max(x1 + 1.0, min(float(target_w), box.x2 * scale_x))
        y2 = max(y1 + 1.0, min(float(target_h), box.y2 * scale_y))
        if x2 > x1 and y2 > y1:
            scaled_boxes.append(
                FeedbackBoundingBox(
                    nama_kelas=box.nama_kelas,
                    x1=round(x1, 2),
                    y1=round(y1, 2),
                    x2=round(x2, 2),
                    y2=round(y2, 2),
                )
            )

    return clean_bytes, target_w, target_h, scaled_boxes


def build_pascal_voc_xml(
    filename: str,
    width: int,
    height: int,
    boxes: list[FeedbackBoundingBox],
) -> str:
    """Bangun anotasi Pascal VOC XML dengan nama kelas eksplisit (anti-mismatch indeks)."""
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename

    size_el = ET.SubElement(root, "size")
    ET.SubElement(size_el, "width").text = str(width)
    ET.SubElement(size_el, "height").text = str(height)
    ET.SubElement(size_el, "depth").text = "3"

    for box in boxes:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = box.nama_kelas
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bndbox = ET.SubElement(obj, "bndbox")
        ET.SubElement(bndbox, "xmin").text = str(int(round(box.x1)))
        ET.SubElement(bndbox, "ymin").text = str(int(round(box.y1)))
        ET.SubElement(bndbox, "xmax").text = str(int(round(box.x2)))
        ET.SubElement(bndbox, "ymax").text = str(int(round(box.y2)))

    return ET.tostring(root, encoding="unicode")


class FeedbackService:
    """Mengelola rate-limit, sanitasi EXIF, dan pengiriman gambar + pre-label ke Roboflow."""

    def __init__(
        self,
        api_key: str | None = None,
        project_id: str | None = None,
        api_base_url: str = ROBOFLOW_API_BASE_URL,
        rate_limit_per_min: int = FEEDBACK_RATE_LIMIT_PER_MIN,
        timeout_seconds: float = FEEDBACK_TIMEOUT_SECONDS,
        session: requests.Session | None = None,
    ) -> None:
        self._api_key = api_key
        self._project_id = project_id
        self.api_base_url = api_base_url.rstrip("/")
        self.rate_limit_per_min = rate_limit_per_min
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    @property
    def api_key(self) -> str | None:
        return self._api_key if self._api_key is not None else get_roboflow_api_key()

    @property
    def project_id(self) -> str | None:
        return self._project_id if self._project_id is not None else get_roboflow_project_id()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.project_id)

    def _check_rate_limit(self, client_key: str) -> None:
        if self.rate_limit_per_min <= 0:
            return
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.rate_limit_per_min:
                raise FeedbackRateLimitError(
                    "Terlalu banyak pengiriman foto dalam 1 menit. Silakan coba lagi sebentar lagi."
                )
            bucket.append(now)

    def submit_verified_feedback(
        self,
        raw_bytes: bytes,
        boxes: list[FeedbackBoundingBox],
        source_width: int | None = None,
        source_height: int | None = None,
        client_key: str = "anonymous",
        tag: str = "verified_app",
    ) -> dict[str, Any]:
        api_key = self.api_key
        project_id = self.project_id
        if not api_key or not project_id:
            raise FeedbackConfigError(
                "Integrasi Roboflow belum aktif (ROBOFLOW_API_KEY / ROBOFLOW_PROJECT_ID belum dikonfigurasi)."
            )

        self._check_rate_limit(client_key)

        clean_bytes, width, height, scaled_boxes = sanitize_image_and_scale_boxes(
            raw_bytes=raw_bytes,
            boxes=boxes,
            source_width=source_width,
            source_height=source_height,
        )

        now_wib = datetime.now(WIB_TZ)
        batch_name = f"user-feedback-{now_wib.strftime('%Y-%m')}"
        stem = f"hargain_{now_wib.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        filename = f"{stem}.jpg"

        upload_url = f"{self.api_base_url}/dataset/{project_id}/upload"
        upload_params = {
            "api_key": api_key,
            "name": filename,
            "batch": batch_name,
            "tag": tag,
            "split": "train",
        }

        try:
            upload_resp = self._session.post(
                upload_url,
                params=upload_params,
                files={"file": (filename, clean_bytes, "image/jpeg")},
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise FeedbackUpstreamError(f"Gagal mengunggah foto ke Roboflow: {exc}") from exc

        if upload_resp.status_code >= 400:
            raise FeedbackUpstreamError(
                f"Roboflow menolak unggahan foto (HTTP {upload_resp.status_code}): {upload_resp.text[:300]}"
            )

        try:
            upload_data = upload_resp.json()
        except ValueError as exc:
            raise FeedbackUpstreamError("Respons upload Roboflow bukan JSON yang valid.") from exc

        image_id = upload_data.get("id")
        is_duplicate = bool(upload_data.get("duplicate", False))

        annotated = False
        if image_id and scaled_boxes and not is_duplicate:
            xml_payload = build_pascal_voc_xml(
                filename=filename,
                width=width,
                height=height,
                boxes=scaled_boxes,
            )
            annotate_url = f"{self.api_base_url}/dataset/{project_id}/annotate/{image_id}"
            annotate_params = {
                "api_key": api_key,
                "name": f"{stem}.xml",
                "isPrediction": "true",
                "addToDataset": "false",
            }
            try:
                ann_resp = self._session.post(
                    annotate_url,
                    params=annotate_params,
                    data=xml_payload.encode("utf-8"),
                    headers={"Content-Type": "text/plain"},
                    timeout=self.timeout_seconds,
                )
                if ann_resp.status_code < 400:
                    annotated = True
                else:
                    logger.warning(
                        "Upload foto sukses (id=%s) namun gagal menempelkan pre-label XML (HTTP %s): %s",
                        image_id,
                        ann_resp.status_code,
                        ann_resp.text[:250],
                    )
            except requests.RequestException as exc:
                logger.warning(
                    "Upload foto sukses (id=%s) namun gagal mengirim pre-label XML: %s",
                    image_id,
                    exc,
                )

        if is_duplicate:
            pesan = "Foto serupa sudah pernah dikirim sebelumnya. Terima kasih atas kontribusinya."
        elif annotated:
            pesan = (
                f"Terima kasih! Foto anonim beserta {len(scaled_boxes)} bounding box terverifikasi "
                "berhasil masuk antrean kurasi Roboflow."
            )
        else:
            pesan = "Terima kasih! Foto anonim berhasil masuk antrean kurasi Roboflow."

        return {
            "status": "ok",
            "pesan": pesan,
            "roboflow_image_id": image_id,
            "duplicate": is_duplicate,
            "annotated": annotated,
            "jumlah_box_dikirim": len(scaled_boxes) if annotated else 0,
            "batch": batch_name,
            "tag": tag,
        }
