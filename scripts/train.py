"""Training YOLOv11 untuk 10 kelas bahan pangan.

Contoh:
    python scripts\\train.py --smoke                      # uji pipeline 3 epoch
    python scripts\\train.py                              # training penuh (100 epoch, patience 20)
    python scripts\\train.py --batch 2                    # jika CUDA out of memory
    python scripts\\train.py --resume runs\\train\\<run>\\weights\\last.pt

Bobot tersimpan di runs\\train\\<nama_run>\\weights\\{best.pt,last.pt}.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DEFAULT_DATA_YAML, RUNS_DIR, SPLIT_NAMES, SPLIT_REPORT_FILENAME, class_names_from_config, compare_class_names,
    find_label_for_image, list_images, load_data_yaml, resolve_split_dirs, timestamp, write_json,
)

DEFAULTS = {"model": "yolo11n.pt", "epochs": 100, "imgsz": 640, "batch": 4, "patience": 20, "seed": 42, "workers": 2}
SMOKE_EPOCHS = 3
OOM_FALLBACK_BATCH = 2
EXIT_PRECHECK_FAILED = 2
EXIT_OUT_OF_MEMORY = 3
TRAIN_PROJECT_DIR = RUNS_DIR / "train"


class PrecheckError(RuntimeError):
    pass


def check_dataset(data_yaml: Path, allow_unverified: bool) -> dict:
    config = load_data_yaml(data_yaml)
    differences = compare_class_names(class_names_from_config(config))
    if differences:
        raise PrecheckError("Kelas di data.yaml tidak sesuai tabel penelitian:\n  " + "\n  ".join(differences))
    split_dirs = resolve_split_dirs(config, data_yaml)
    counts = {}
    for split in SPLIT_NAMES:
        image_dir = split_dirs.get(split)
        if image_dir is None or not image_dir.is_dir():
            raise PrecheckError(f"Folder split '{split}' tidak ditemukan: {image_dir}")
        images = list_images(image_dir)
        unlabeled = [image for image in images if find_label_for_image(image) is None]
        if not images:
            raise PrecheckError(f"Split '{split}' kosong ({image_dir}). Jalankan audit + split_dataset.py terlebih dahulu.")
        if unlabeled:
            raise PrecheckError(f"{len(unlabeled)} gambar di split '{split}' tanpa label, contoh: {unlabeled[0]}")
        counts[split] = len(images)
    report_path = data_yaml.parent / SPLIT_REPORT_FILENAME
    if not report_path.is_file():
        if not allow_unverified:
            raise PrecheckError(f"{report_path} tidak ada: dataset belum melewati split_dataset.py. "
                                "Gunakan --allow-unverified-dataset hanya jika dataset sudah diaudit dengan cara lain.")
        return counts
    empty_classes = json.loads(report_path.read_text(encoding="utf-8")).get("empty_classes", [])
    if empty_classes:
        print(f"PERINGATAN: dataset INTERIM, kelas tanpa data: {', '.join(empty_classes)}. "
              "Model ini tidak dapat mendeteksi kelas tersebut; latih ulang setelah datanya lengkap.")
    return counts


def check_device(device: str) -> dict:
    import torch

    info = {"torch": torch.__version__, "torch_cuda_build": torch.version.cuda, "device": device}
    if device == "cpu":
        print("PERINGATAN: training di CPU akan sangat lambat.")
        return info
    if not torch.cuda.is_available():
        raise PrecheckError("CUDA tidak tersedia di PyTorch ini. Jalankan scripts\\check_environment.py untuk diagnosis.")
    properties = torch.cuda.get_device_properties(int(device.split(",")[0]))
    info.update(gpu=properties.name, vram_gib=round(properties.total_memory / 1024 ** 3, 2))
    return info


def check_resume_checkpoint(checkpoint: Path, data_yaml: Path) -> None:
    from ultralytics.nn.tasks import torch_safe_load

    if not checkpoint.is_file():
        raise PrecheckError(f"Checkpoint tidak ditemukan: {checkpoint}")
    ckpt, _ = torch_safe_load(str(checkpoint))
    train_args = ckpt.get("train_args") or {}
    if ckpt.get("epoch", -1) == -1 or ckpt.get("optimizer") is None:
        raise PrecheckError(f"{checkpoint.name} adalah bobot final (training sudah selesai), tidak bisa di-resume. "
                            "Mulai run baru jika ingin melatih lagi.")
    model = ckpt.get("ema") or ckpt.get("model")
    names = list(getattr(model, "names", {}).values()) if isinstance(getattr(model, "names", None), dict) else []
    differences = compare_class_names(names)
    if differences:
        raise PrecheckError("Kelas di checkpoint tidak cocok dengan tabel penelitian:\n  " + "\n  ".join(differences))
    recorded_data = Path(str(train_args.get("data", "")))
    if recorded_data.resolve() != data_yaml.resolve():
        print(f"PERINGATAN: checkpoint dilatih dengan data '{recorded_data}', bukan '{data_yaml}'. "
              "Resume akan memakai data dari checkpoint.")
    completed_epochs = ckpt["epoch"] + 1  # epoch di checkpoint berbasis 0
    print(f"Checkpoint valid: {completed_epochs}/{train_args.get('epochs', '?')} epoch selesai, "
          f"lanjut dari epoch {completed_epochs + 1}")


def experiment_callback(experiment: dict):
    def on_pretrain_routine_start(trainer) -> None:
        save_dir = Path(trainer.save_dir)
        filename = f"experiment_config_resume_{timestamp()}.json" if experiment["mode"] == "resume" else "experiment_config.json"
        write_json(save_dir / filename, {**experiment, "save_dir": str(save_dir), "resolved_args": vars(trainer.args)})
        print(f"Konfigurasi eksperimen disimpan: {save_dir / filename}")
    return on_pretrain_routine_start


def is_out_of_memory(error: BaseException) -> bool:
    import torch

    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def print_oom_advice(batch: int) -> None:
    print("\n=== CUDA OUT OF MEMORY ===")
    print(f"VRAM 4 GB tidak cukup untuk batch={batch} pada konfigurasi ini. Training TIDAK diulang otomatis.")
    print(f"Saran (coba berurutan): --batch {OOM_FALLBACK_BATCH}  |  --workers 0  |  tutup aplikasi lain yang memakai GPU")
    print("Jika tetap gagal: --imgsz 512 (catat sebagai perubahan eksperimen di skripsi).")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training YOLOv11 bahan pangan.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--model", default=DEFAULTS["model"], help="Bobot pretrained awal")
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    parser.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    parser.add_argument("--patience", type=int, default=DEFAULTS["patience"], help="Early stopping (epoch tanpa perbaikan)")
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--workers", type=int, default=DEFAULTS["workers"], help="Worker dataloader")
    parser.add_argument("--device", default="0", help="'0' untuk GPU pertama, 'cpu' untuk CPU")
    parser.add_argument("--name", help="Nama run (default: otomatis + timestamp)")
    parser.add_argument("--smoke", action="store_true", help=f"Uji pipeline {SMOKE_EPOCHS} epoch")
    parser.add_argument("--resume", type=Path, help="Path last.pt dari run yang terhenti")
    parser.add_argument("--allow-unverified-dataset", action="store_true", help="Lewati syarat split_report.json")
    return parser.parse_args()


def build_train_kwargs(args: argparse.Namespace) -> dict:
    epochs = SMOKE_EPOCHS if args.smoke else args.epochs
    prefix = "smoke" if args.smoke else f"{Path(args.model).stem}_full"
    return {
        "data": str(args.data), "epochs": epochs, "imgsz": args.imgsz, "batch": args.batch,
        "device": args.device, "patience": args.patience, "seed": args.seed, "deterministic": True,
        "workers": args.workers, "project": str(TRAIN_PROJECT_DIR), "name": args.name or f"{prefix}_{timestamp()}",
        "exist_ok": False, "plots": True, "save": True, "val": True,
    }


def run_training(args: argparse.Namespace, experiment: dict) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(args.resume) if args.resume else args.model)
    model.add_callback("on_pretrain_routine_start", experiment_callback(experiment))
    if args.resume:
        # Ultralytics 8.3 hanya mengizinkan override imgsz/batch/device/close_mosaic saat resume.
        model.train(resume=True, batch=args.batch, device=args.device)
    else:
        model.train(**experiment["train_kwargs"])
    return Path(model.trainer.save_dir)


def main() -> int:
    args = parse_args()
    args.data = args.data.resolve()
    try:
        import ultralytics

        split_counts = check_dataset(args.data, args.allow_unverified_dataset)
        device_info = check_device(args.device)
        if args.resume:
            check_resume_checkpoint(args.resume.resolve(), args.data)
    except (PrecheckError, FileNotFoundError, ValueError, ImportError) as error:
        print(f"PEMERIKSAAN AWAL GAGAL, training tidak dimulai:\n{error}")
        return EXIT_PRECHECK_FAILED

    experiment = {
        "mode": "resume" if args.resume else ("smoke" if args.smoke else "full"),
        "train_kwargs": build_train_kwargs(args), "resume_from": str(args.resume) if args.resume else None,
        "split_image_counts": split_counts, "environment": {**device_info, "python": platform.python_version(),
                                                            "ultralytics": ultralytics.__version__},
    }
    print("Konfigurasi:", experiment["train_kwargs"] if not args.resume else f"resume dari {args.resume}")
    try:
        save_dir = run_training(args, experiment)
    except Exception as error:
        if is_out_of_memory(error):
            print_oom_advice(args.batch)
            return EXIT_OUT_OF_MEMORY
        raise
    return report_outputs(save_dir)


def report_outputs(save_dir: Path) -> int:
    weights_dir = save_dir / "weights"
    if not (weights_dir / "last.pt").is_file():
        print(f"Training berakhir tetapi {weights_dir / 'last.pt'} tidak ditemukan; periksa log di atas.")
        return 1
    print("\n=== Training selesai ===")
    print(f"best.pt (mAP50-95 val terbaik, dipakai evaluasi/prediksi): {weights_dir / 'best.pt'}")
    print(f"last.pt (epoch terakhir, dipakai untuk resume)           : {weights_dir / 'last.pt'}")
    print(f"Grafik, results.csv, args.yaml, experiment_config.json  : {weights_dir.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
