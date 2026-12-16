"""Template script Kaggle GPU T4x2 untuk auto-retrain YOLOv11n HargAIn.

Script ini dijalankan secara PRIVATE di Kaggle GPU melalui `mlops/run_kaggle_retrain.py`.
Konfigurasi runtime diinjeksikan via placeholder __HARGAIN_CONFIG_JSON__ saat eksekusi CI.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

CONFIG = __HARGAIN_CONFIG_JSON__

EXPECTED_CLASSES = [
    "cabai_merah_besar",
    "cabai_merah_keriting",
    "cabai_rawit_hijau",
    "cabai_rawit_merah",
    "bawang_merah",
    "bawang_putih",
    "daging_sapi",
    "daging_ayam_ras",
    "telur_ayam_ras",
    "gula_pasir",
]


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def normalize_name(name: str) -> str:
    return (
        name.strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )


def remap_dataset_to_canonical_order(dataset_dir: Path) -> Path:
    """Pastikan urutan kelas & label TXT selalu tepat 0..9 (Roboflow defaultnya alfabetis)."""
    import yaml

    data_yaml = dataset_dir / "data.yaml"
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw_names = cfg.get("names")
    if isinstance(raw_names, dict):
        src_names = [raw_names[k] for k in sorted(raw_names.keys(), key=int)]
    else:
        src_names = list(raw_names or [])

    canonical_index = {cls: idx for idx, cls in enumerate(EXPECTED_CLASSES)}
    id_remap: dict[int, int] = {}
    for src_idx, src_name in enumerate(src_names):
        norm = normalize_name(str(src_name))
        if norm not in canonical_index:
            raise ValueError(
                f"Kelas tak dikenal di dataset Roboflow: '{src_name}' (normalisasi='{norm}'). "
                f"Kelas resmi: {EXPECTED_CLASSES}"
            )
        id_remap[src_idx] = canonical_index[norm]

    print(f"Dataset source classes ({len(src_names)}): {src_names}", flush=True)
    print(f"Canonical ID remap: {id_remap}", flush=True)

    # Remap seluruh file label .txt agar class_id cocok 100% dengan urutan 0..9
    if any(src != dst for src, dst in id_remap.items()):
        remapped_files = 0
        for txt_path in dataset_dir.rglob("*.txt"):
            if txt_path.name.lower().startswith("readme"):
                continue
            lines = txt_path.read_text(encoding="utf-8").splitlines()
            new_lines = []
            changed = False
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0].isdigit():
                    old_id = int(parts[0])
                    if old_id in id_remap:
                        new_id = id_remap[old_id]
                        if new_id != old_id:
                            changed = True
                        parts[0] = str(new_id)
                new_lines.append(" ".join(parts))
            if changed:
                txt_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                remapped_files += 1
        print(f"Berhasil meremap {remapped_files} file label ke urutan kanonis 0..9.", flush=True)

    # Tulis ulang data.yaml dengan path absolut & urutan names kanonis
    cfg["path"] = str(dataset_dir.resolve())
    for split_key in ("train", "val", "test"):
        split_val = cfg.get(split_key)
        if split_val:
            cand = (dataset_dir / str(split_val).lstrip("./")).resolve()
            if not cand.exists():
                # Roboflow kadang menulis '../train/images'
                alt = (dataset_dir / split_key / "images").resolve()
                if alt.exists():
                    cfg[split_key] = str(alt)
            else:
                cfg[split_key] = str(cand)

    # Fallback: jika folder 'valid/images' ada tapi key 'val' menunjuk tempat lain
    valid_imgs = dataset_dir / "valid" / "images"
    if valid_imgs.exists():
        cfg["val"] = str(valid_imgs.resolve())
    train_imgs = dataset_dir / "train" / "images"
    if train_imgs.exists():
        cfg["train"] = str(train_imgs.resolve())
    test_imgs = dataset_dir / "test" / "images"
    if test_imgs.exists():
        cfg["test"] = str(test_imgs.resolve())

    cfg["nc"] = len(EXPECTED_CLASSES)
    cfg["names"] = {idx: name for idx, name in enumerate(EXPECTED_CLASSES)}
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return data_yaml


def main() -> None:
    work_dir = Path("/kaggle/working")
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Install dependensi minimal (termasuk onnxscript & onnx2tf agar export .tflite lancar)
    run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "ultralytics==8.3.205",
            "roboflow",
            "pyyaml",
            "onnx",
            "onnxscript",
            "onnxslim",
            "onnx2tf",
            "sng4onnx",
            "onnx_graphsurgeon",
        ]
    )

    # Ambil API key: prioritas Kaggle User Secrets, fallback config private kernel
    api_key = ""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        api_key = UserSecretsClient().get_secret("ROBOFLOW_API_KEY")
    except Exception:
        api_key = str(CONFIG.get("roboflow_api_key") or "")

    if not api_key:
        raise RuntimeError("ROBOFLOW_API_KEY tidak tersedia di Kaggle Secrets maupun runtime config.")

    workspace = str(CONFIG["roboflow_workspace"])
    project_id = str(CONFIG["roboflow_project_id"])
    rf_version = int(CONFIG["roboflow_version"])
    epochs = int(CONFIG.get("epochs", 40))
    imgsz = int(CONFIG.get("imgsz", 640))
    base_weights_url = str(CONFIG.get("base_weights_url") or "")

    # 2. Download dataset Roboflow (format yolov11)
    from roboflow import Roboflow
    from ultralytics import YOLO

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_id)
    dataset = project.version(rf_version).download("yolov11", location="/kaggle/temp/dataset")
    dataset_dir = Path(dataset.location)
    data_yaml = remap_dataset_to_canonical_order(dataset_dir)

    # 3. Siapkan bobot warm-start (ambil models/best.pt aktif dari GitHub bila tersedia)
    init_weights = "yolo11n.pt"
    if base_weights_url:
        try:
            local_base = Path("/kaggle/temp/base_best.pt")
            local_base.parent.mkdir(parents=True, exist_ok=True)
            print(f"Mengunduh bobot warm-start: {base_weights_url}", flush=True)
            urllib.request.urlretrieve(base_weights_url, local_base)
            if local_base.exists() and local_base.stat().st_size > 1_000_000:
                init_weights = str(local_base)
        except Exception as exc:
            print(f"Peringatan: gagal unduh bobot warm-start ({exc}), pakai yolo11n.pt.", flush=True)

    # 4. Training YOLOv11n di GPU Kaggle
    model = YOLO(init_weights)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        patience=15,
        project="/kaggle/temp/runs",
        name="hargain_retrain",
        exist_ok=True,
        verbose=True,
    )

    best_pt = Path("/kaggle/temp/runs/hargain_retrain/weights/best.pt")
    if not best_pt.exists():
        raise FileNotFoundError(f"Training selesai tapi {best_pt} tidak ditemukan.")

    shutil.copy2(best_pt, work_dir / "best.pt")

    # 5. Evaluasi resmi pada split test (fallback val bila split test kosong)
    best_model = YOLO(str(work_dir / "best.pt"))
    eval_split = "test" if (dataset_dir / "test" / "images").exists() else "val"
    val_res = best_model.val(data=str(data_yaml), split=eval_split, imgsz=imgsz)

    precision = float(val_res.box.mp)
    recall = float(val_res.box.mr)
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # 6. Export .tflite (FP32) best-effort untuk Mode LIVE OTA Flutter
    tflite_exported = False
    try:
        exported_raw = best_model.export(format="tflite", imgsz=imgsz, half=False)
        exported_path = Path(str(exported_raw))
        tflite_candidate: Path | None = None
        if exported_path.is_file() and exported_path.suffix == ".tflite":
            tflite_candidate = exported_path
        elif exported_path.is_dir():
            matches = sorted(exported_path.glob("*float32*.tflite")) or sorted(exported_path.glob("*.tflite"))
            if matches:
                tflite_candidate = matches[0]
        if tflite_candidate is None:
            fallback_matches = sorted(work_dir.rglob("*float32*.tflite")) or sorted(
                Path("/kaggle/temp/runs").rglob("*float32*.tflite")
            )
            if fallback_matches:
                tflite_candidate = fallback_matches[0]
        if tflite_candidate and tflite_candidate.exists():
            shutil.copy2(tflite_candidate, work_dir / "best_float32.tflite")
            tflite_exported = True
    except Exception as exc:
        print(f"Peringatan: export .tflite gagal ({exc}), best.pt tetap tersimpan.", flush=True)

    names_map = best_model.names
    classes_out = (
        [names_map[k] for k in sorted(names_map.keys(), key=int)]
        if isinstance(names_map, dict)
        else list(names_map)
    )

    metrics = {
        "roboflow_version": rf_version,
        "eval_split": eval_split,
        "epochs": epochs,
        "imgsz": imgsz,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "classes": classes_out,
        "tflite_exported": tflite_exported,
    }
    (work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("SELESAI! Ringkasan metrik:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
