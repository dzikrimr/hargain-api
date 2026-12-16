"""Quality Gate otomatis sebelum model hasil retraining Kaggle di-deploy ke Azure."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import COMMODITY_MAPPINGS, WIB_TZ  # noqa: E402

EXPECTED_CLASSES: list[str] = [item.nama_kelas for item in COMMODITY_MAPPINGS]
DEFAULT_MIN_MAP50 = 0.80
DEFAULT_MAX_REGRESSION = 0.005


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_quality_gate(
    new_metrics: dict[str, Any],
    current_metadata: dict[str, Any],
    min_map50: float = DEFAULT_MIN_MAP50,
    max_regression: float = DEFAULT_MAX_REGRESSION,
    allow_regression: bool = False,
) -> tuple[bool, list[str]]:
    """Validasi metrik & kelas model baru terhadap syarat skripsi (mAP@50 >= 80%) & anti-regresi."""
    reasons: list[str] = []

    classes = list(new_metrics.get("classes") or [])
    if classes != EXPECTED_CLASSES:
        reasons.append(
            f"Urutan 10 kelas tidak cocok. Diharapkan {EXPECTED_CLASSES}, diterima {classes}."
        )

    new_map50 = float(new_metrics.get("map50", 0.0))
    if new_map50 < min_map50:
        reasons.append(
            f"mAP@50 model baru ({new_map50:.4f}) di bawah batas minimum kelayakan ({min_map50:.4f})."
        )

    current_map50 = float((current_metadata.get("metrics") or {}).get("map50", 0.0))
    min_allowed = current_map50 - max_regression
    if not allow_regression and current_map50 > 0 and new_map50 < min_allowed:
        reasons.append(
            f"Terjadi regresi mAP@50: model baru {new_map50:.4f} < batas toleransi {min_allowed:.4f} "
            f"(model aktif: {current_map50:.4f})."
        )

    return len(reasons) == 0, reasons


def promote_model_artifacts(
    output_dir: Path,
    models_dir: Path,
    roboflow_version: int,
    new_metrics: dict[str, Any],
    weights_url: str | None = None,
    tflite_url: str | None = None,
) -> dict[str, Any]:
    """Salin best.pt ke models/best.pt & perbarui models/model_metadata.json."""
    src_pt = output_dir / "best.pt"
    if not src_pt.exists() or src_pt.stat().st_size < 1_000_000:
        raise FileNotFoundError(f"Bobot model {src_pt} tidak ditemukan atau ukurannya tidak valid.")

    models_dir.mkdir(parents=True, exist_ok=True)
    dst_pt = models_dir / "best.pt"
    shutil.copy2(src_pt, dst_pt)

    src_tflite = output_dir / "best_float32.tflite"
    tflite_sha256 = compute_sha256(src_tflite) if src_tflite.exists() else None

    model_version = f"rf-v{roboflow_version}"
    metadata: dict[str, Any] = {
        "model_version": model_version,
        "roboflow_version": int(roboflow_version),
        "trained_at": datetime.now(WIB_TZ).isoformat(timespec="seconds"),
        "architecture": "yolo11n",
        "imgsz": int(new_metrics.get("imgsz", 640)),
        "metrics": {
            "map50": round(float(new_metrics.get("map50", 0.0)), 4),
            "map50_95": round(float(new_metrics.get("map50_95", 0.0)), 4),
            "precision": round(float(new_metrics.get("precision", 0.0)), 4),
            "recall": round(float(new_metrics.get("recall", 0.0)), 4),
            "f1": round(float(new_metrics.get("f1", 0.0)), 4),
        },
        "classes": EXPECTED_CLASSES,
        "weights_url": weights_url,
        "tflite_url": tflite_url if src_tflite.exists() else None,
        "tflite_sha256": tflite_sha256,
        "notes": f"Auto-retrained via Kaggle GPU T4x2 from Roboflow dataset v{roboflow_version}.",
    }

    meta_path = models_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def _write_github_output(outputs: dict[str, Any]) -> None:
    gh_out = os.getenv("GITHUB_OUTPUT")
    if not gh_out:
        return
    with open(gh_out, "a", encoding="utf-8") as fh:
        for key, val in outputs.items():
            fh.write(f"{key}={val}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluasi Quality Gate & promosi model YOLOv11n.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder artefak hasil Kaggle.")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--roboflow-version", type=int, required=True)
    parser.add_argument("--min-map50", type=float, default=DEFAULT_MIN_MAP50)
    parser.add_argument("--max-regression", type=float, default=DEFAULT_MAX_REGRESSION)
    parser.add_argument("--allow-regression", action="store_true")
    parser.add_argument("--weights-url", type=str, default=None)
    parser.add_argument("--tflite-url", type=str, default=None)
    args = parser.parse_args()

    metrics_path = args.output_dir / "metrics.json"
    if not metrics_path.exists():
        print(f"ERROR: {metrics_path} tidak ditemukan.", file=sys.stderr)
        _write_github_output({"passed": "false"})
        return 1

    new_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    meta_path = args.models_dir / "model_metadata.json"
    current_meta = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    passed, reasons = evaluate_quality_gate(
        new_metrics=new_metrics,
        current_metadata=current_meta,
        min_map50=args.min_map50,
        max_regression=args.max_regression,
        allow_regression=args.allow_regression,
    )

    if not passed:
        print("QUALITY GATE GAGAL — model lama dipertahankan:")
        for r in reasons:
            print(f"  - {r}")
        _write_github_output({"passed": "false", "map50": new_metrics.get("map50", 0.0)})
        return 0

    promoted = promote_model_artifacts(
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        roboflow_version=args.roboflow_version,
        new_metrics=new_metrics,
        weights_url=args.weights_url,
        tflite_url=args.tflite_url,
    )
    print("QUALITY GATE LULUS — model baru dipromosikan:")
    print(json.dumps(promoted, indent=2, ensure_ascii=False))
    _write_github_output(
        {
            "passed": "true",
            "model_version": promoted["model_version"],
            "map50": promoted["metrics"]["map50"],
            "f1": promoted["metrics"]["f1"],
            "has_tflite": "true" if (args.output_dir / "best_float32.tflite").exists() else "false",
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
