"""Orkestrator GitHub Actions -> Kaggle GPU T4x2 (push private kernel, poll status, unduh artefak)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = PROJECT_ROOT / "mlops" / "train_kernel_template.py"


def _run_kaggle(args: list[str]) -> str:
    cmd = ["kaggle", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        raise RuntimeError(f"Perintah `{' '.join(cmd)}` gagal (exit {proc.returncode}):\n{output.strip()}")
    return output.strip()


def parse_kaggle_status(status_output: str) -> str:
    """Ekstrak status kernel Kaggle dari output CLI (`complete`, `running`, `queued`, `error`)."""
    lower = status_output.lower()
    if "has status \"complete\"" in lower or "kernelworkerstatus.complete" in lower or '"complete"' in lower:
        return "complete"
    if "has status \"error\"" in lower or "kernelworkerstatus.error" in lower or '"error"' in lower:
        return "error"
    if "has status \"cancel" in lower or "kernelworkerstatus.cancel" in lower:
        return "cancelled"
    if "has status \"running\"" in lower or "kernelworkerstatus.running" in lower:
        return "running"
    if "has status \"queued\"" in lower or "kernelworkerstatus.queued" in lower:
        return "queued"
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Jalankan retraining YOLOv11n di Kaggle GPU T4x2.")
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--base-weights-url", default="")
    parser.add_argument("--kernel-slug", default="hargain-yolov11-auto-retrain")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--timeout-minutes", type=int, default=120)
    args = parser.parse_args()

    kaggle_user = os.getenv("KAGGLE_USERNAME", "").strip()
    kaggle_key = os.getenv("KAGGLE_KEY", "").strip()
    rf_api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()

    if not kaggle_user or not kaggle_key:
        print("ERROR: KAGGLE_USERNAME dan KAGGLE_KEY wajib disetel.", file=sys.stderr)
        return 1
    if not rf_api_key:
        print("ERROR: ROBOFLOW_API_KEY wajib disetel.", file=sys.stderr)
        return 1

    kernel_ref = f"{kaggle_user}/{args.kernel_slug}"
    template_src = TEMPLATE_PATH.read_text(encoding="utf-8")

    runtime_config = {
        "roboflow_api_key": rf_api_key,
        "roboflow_workspace": args.workspace,
        "roboflow_project_id": args.project,
        "roboflow_version": args.version,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "base_weights_url": args.base_weights_url,
    }
    rendered_script = template_src.replace(
        "__HARGAIN_CONFIG_JSON__",
        json.dumps(runtime_config),
    )

    kernel_metadata = {
        "id": kernel_ref,
        "title": "HargAIn YOLOv11 Auto Retrain",
        "code_file": "train_hargain_yolo11.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }

    with tempfile.TemporaryDirectory(prefix="hargain_kaggle_") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "train_hargain_yolo11.py").write_text(rendered_script, encoding="utf-8")
        (tmp_dir / "kernel-metadata.json").write_text(
            json.dumps(kernel_metadata, indent=2), encoding="utf-8"
        )

        print(f"Mengirim private GPU kernel ke Kaggle: {kernel_ref} ...", flush=True)
        push_out = _run_kaggle(["kernels", "push", "-p", str(tmp_dir)])
        print(push_out, flush=True)
        # Jika Kaggle mengembalikan URL slug kanonis, gunakan slug aktual tersebut
        for token in push_out.split():
            if "kaggle.com/code/" in token:
                resolved = token.split("kaggle.com/code/", 1)[1].strip().strip("/")
                if "/" in resolved:
                    kernel_ref = resolved
                    break

    # Tunggu sebentar agar Kaggle mulai antrean versi kernel terbaru
    time.sleep(15)
    deadline = time.monotonic() + (args.timeout_minutes * 60)
    final_status = "unknown"

    while time.monotonic() < deadline:
        status_out = _run_kaggle(["kernels", "status", kernel_ref])
        state = parse_kaggle_status(status_out)
        print(f"[Kaggle Status] {status_out}", flush=True)
        if state == "complete":
            final_status = "complete"
            break
        if state in {"error", "cancelled"}:
            final_status = state
            break
        time.sleep(args.poll_seconds)

    if final_status != "complete":
        print(f"ERROR: Training Kaggle berakhir dengan status '{final_status}'.", file=sys.stderr)
        return 1

    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Mengunduh artefak training dari Kaggle ke {args.output_dir} ...", flush=True)
    dl_out = _run_kaggle(["kernels", "output", kernel_ref, "-p", str(args.output_dir)])
    print(dl_out, flush=True)

    for expected in ("best.pt", "metrics.json"):
        if not (args.output_dir / expected).exists():
            print(f"ERROR: Artefak wajib '{expected}' tidak ditemukan di output Kaggle.", file=sys.stderr)
            return 1

    print("Artefak Kaggle siap untuk Quality Gate!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
