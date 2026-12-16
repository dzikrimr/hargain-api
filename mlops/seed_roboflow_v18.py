"""Unggah paralel dataset_v18 (train/val/test + anotasi 10 kelas) ke Roboflow project HargAIn."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "dataset_v18"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "runtime" / "seed_v18_done.txt"
API_BASE = "https://api.roboflow.com"

_thread_local = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        _thread_local.session = requests.Session()
    return _thread_local.session


def _load_env() -> dict[str, str]:
    env_path = PROJECT_ROOT / ".env"
    data: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                data[k.strip()] = v.strip()
    return data


def _yolo_to_voc_xml(
    filename: str,
    width: int,
    height: int,
    label_path: Path,
    names: dict[int, str],
) -> tuple[str, int]:
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = filename
    sz = ET.SubElement(root, "size")
    ET.SubElement(sz, "width").text = str(width)
    ET.SubElement(sz, "height").text = str(height)
    ET.SubElement(sz, "depth").text = "3"

    box_count = 0
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            xmin = max(0, min(width - 1, int(round((cx - bw / 2.0) * width))))
            ymin = max(0, min(height - 1, int(round((cy - bh / 2.0) * height))))
            xmax = max(xmin + 1, min(width, int(round((cx + bw / 2.0) * width))))
            ymax = max(ymin + 1, min(height, int(round((cy + bh / 2.0) * height))))
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = names[cls_id]
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"
            bb = ET.SubElement(obj, "bndbox")
            ET.SubElement(bb, "xmin").text = str(xmin)
            ET.SubElement(bb, "ymin").text = str(ymin)
            ET.SubElement(bb, "xmax").text = str(xmax)
            ET.SubElement(bb, "ymax").text = str(ymax)
            box_count += 1

    return ET.tostring(root, encoding="unicode"), box_count


def _upload_one(
    task: tuple[str, Path, Path],
    api_key: str,
    project_id: str,
    names: dict[int, str],
) -> tuple[str, str, str]:
    rf_split, img_path, lbl_path = task
    rel_key = f"{rf_split}/{img_path.name}"
    session = _get_session()

    raw_bytes = img_path.read_bytes()
    with Image.open(img_path) as im:
        width, height = im.size

    xml_str, box_count = _yolo_to_voc_xml(img_path.name, width, height, lbl_path, names)

    for attempt in range(4):
        try:
            r1 = session.post(
                f"{API_BASE}/dataset/{project_id}/upload",
                params={
                    "api_key": api_key,
                    "name": img_path.name,
                    "split": rf_split,
                    "batch": f"baseline-v18-{rf_split}",
                    "tag": "baseline_v18",
                },
                files={"file": (img_path.name, raw_bytes, "image/jpeg")},
                timeout=30,
            )
            if r1.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            if r1.status_code >= 400:
                return rel_key, "err", f"upload HTTP {r1.status_code}: {r1.text[:120]}"

            d1: dict[str, Any] = r1.json()
            if d1.get("duplicate"):
                return rel_key, "dup", ""
            image_id = d1.get("id")
            if not image_id:
                return rel_key, "err", f"no image id: {d1}"

            if box_count > 0:
                r2 = session.post(
                    f"{API_BASE}/dataset/{project_id}/annotate/{image_id}",
                    params={
                        "api_key": api_key,
                        "name": f"{img_path.stem}.xml",
                    },
                    data=xml_str.encode("utf-8"),
                    headers={"Content-Type": "text/plain"},
                    timeout=30,
                )
                if r2.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r2.status_code >= 400:
                    return rel_key, "err", f"annotate HTTP {r2.status_code}: {r2.text[:120]}"

            return rel_key, "ok", ""
        except requests.RequestException as exc:
            if attempt == 3:
                return rel_key, "err", str(exc)[:120]
            time.sleep(1.5 * (attempt + 1))

    return rel_key, "err", "exhausted retries"


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed dataset_v18 ke Roboflow project.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    env = _load_env()
    api_key = os.getenv("ROBOFLOW_API_KEY") or env.get("ROBOFLOW_API_KEY", "")
    project_id = os.getenv("ROBOFLOW_PROJECT_ID") or env.get("ROBOFLOW_PROJECT_ID", "hargain-bahan-pangan")
    if not api_key:
        print("ERROR: ROBOFLOW_API_KEY tidak ditemukan.", file=sys.stderr)
        return 1

    cfg = yaml.safe_load((args.dataset / "data.yaml").read_text(encoding="utf-8"))
    names = {int(k): str(v) for k, v in cfg["names"].items()}

    done_set: set[str] = set()
    if args.checkpoint.exists():
        done_set = set(args.checkpoint.read_text(encoding="utf-8").splitlines())

    split_map = [("train", "train"), ("val", "valid"), ("test", "test")]
    tasks: list[tuple[str, Path, Path]] = []
    for local_sp, rf_sp in split_map:
        img_dir = args.dataset / "images" / local_sp
        lbl_dir = args.dataset / "labels" / local_sp
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            key = f"{rf_sp}/{img_path.name}"
            if key in done_set:
                continue
            tasks.append((rf_sp, img_path, lbl_dir / f"{img_path.stem}.txt"))

    total = len(tasks)
    print(f"Siap upload {total} gambar (sudah selesai sebelumnya: {len(done_set)}) ke '{project_id}' dengan {args.workers} workers...", flush=True)
    if total == 0:
        print("Semua gambar sudah terunggah!")
        return 0

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    counts = {"ok": 0, "dup": 0, "err": 0}
    errors_sample: list[str] = []

    with open(args.checkpoint, "a", encoding="utf-8") as ckpt_fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_upload_one, t, api_key, project_id, names) for t in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                key, status, msg = fut.result()
                counts[status] += 1
                if status in ("ok", "dup"):
                    ckpt_fh.write(key + "\n")
                elif len(errors_sample) < 10:
                    errors_sample.append(f"{key}: {msg}")

                if idx % 150 == 0 or idx == total:
                    ckpt_fh.flush()
                    elapsed = time.monotonic() - t0
                    rate = idx / elapsed if elapsed > 0 else 0
                    print(
                        f"[{idx}/{total}] ok={counts['ok']} dup={counts['dup']} err={counts['err']} "
                        f"({rate:.1f} img/s, {elapsed:.0f}s)",
                        flush=True,
                    )

    if errors_sample:
        print("Sample errors:", *errors_sample, sep="\n  ", flush=True)
    return 0 if counts["err"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
