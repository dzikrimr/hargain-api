"""Periksa kesiapan Python, PyTorch, CUDA, Ultralytics, dan data.yaml.

Contoh:
    python scripts\\check_environment.py
    python scripts\\check_environment.py --data data\\dataset_v2\\data.yaml
"""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DEFAULT_DATA_YAML, class_names_from_config, compare_class_names, load_data_yaml, resolve_split_dirs  # noqa: E402

BYTES_PER_GIB = 1024 ** 3
MINIMUM_PYTHON = (3, 8)
NVIDIA_SMI_TIMEOUT_SECONDS = 15


def report(status: str, message: str) -> None:
    print(f"[{status:<5}] {message}")


def check_python() -> bool:
    version = sys.version_info
    report("INFO", f"Python {platform.python_version()} ({sys.executable})")
    if (version.major, version.minor) < MINIMUM_PYTHON:
        report("FAIL", "Ultralytics membutuhkan Python >= 3.8.")
        return False
    if sys.prefix == sys.base_prefix:
        report("WARN", "Tidak berjalan di virtual environment. Aktifkan .venv proyek terlebih dahulu.")
    return True


def check_nvidia_smi() -> None:
    if shutil.which("nvidia-smi") is None:
        report("WARN", "nvidia-smi tidak ditemukan di PATH (driver NVIDIA mungkin belum terpasang).")
        return
    query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"]
    try:
        output = subprocess.run(query, capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_SECONDS, check=True)
        report("INFO", f"nvidia-smi: {output.stdout.strip()}")
    except (subprocess.SubprocessError, OSError) as error:
        report("WARN", f"nvidia-smi gagal dijalankan: {error}")


def diagnose_missing_cuda(torch_module) -> None:
    build_cuda = torch_module.version.cuda
    if build_cuda is None:
        report("FAIL", f"PyTorch {torch_module.__version__} adalah build CPU-only (tanpa CUDA runtime).")
        print("        Perbaikan: pasang ulang torch build CUDA DI DALAM .venv proyek (bukan Python global):")
        print("        .venv\\Scripts\\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126")
        return
    report("FAIL", f"PyTorch dibangun dengan CUDA {build_cuda}, tetapi GPU tidak dapat diakses.")
    print("        Kemungkinan: driver terlalu lama untuk CUDA runtime ini, GPU sedang dipakai mode hemat daya,")
    print("        atau variabel CUDA_VISIBLE_DEVICES menyembunyikan GPU. Periksa output nvidia-smi di atas.")


def check_torch() -> bool:
    try:
        import torch
    except ImportError as error:
        report("FAIL", f"PyTorch tidak dapat di-import: {error}")
        print("        Perbaikan: .venv\\Scripts\\python -m pip install -r requirements.txt (lihat README).")
        return False
    report("INFO", f"PyTorch {torch.__version__} | CUDA runtime build: {torch.version.cuda}")
    if not torch.cuda.is_available():
        diagnose_missing_cuda(torch)
        return False
    return check_cuda_device(torch)


def check_cuda_device(torch_module) -> bool:
    device_index = 0
    properties = torch_module.cuda.get_device_properties(device_index)
    free_bytes, total_bytes = torch_module.cuda.mem_get_info(device_index)
    report("OK", f"torch.cuda.is_available() = True | GPU: {properties.name}")
    report("INFO", f"VRAM total (PyTorch): {properties.total_memory / BYTES_PER_GIB:.2f} GiB | "
                   f"bebas saat ini: {free_bytes / BYTES_PER_GIB:.2f} GiB dari {total_bytes / BYTES_PER_GIB:.2f} GiB")
    report("INFO", f"cuDNN: {torch_module.backends.cudnn.version()} | compute capability: {properties.major}.{properties.minor}")
    try:
        tensor = torch_module.ones((256, 256), device="cuda")
        _ = (tensor @ tensor).sum().item()
        report("OK", "Operasi tensor uji di GPU berhasil.")
    except RuntimeError as error:
        report("FAIL", f"GPU terdeteksi tetapi operasi tensor gagal: {error}")
        return False
    return True


def check_ultralytics() -> bool:
    try:
        import ultralytics
    except ImportError as error:
        report("FAIL", f"Ultralytics tidak dapat di-import: {error}")
        return False
    report("OK", f"Ultralytics {ultralytics.__version__}")
    return True


def check_data_yaml(data_yaml: Path) -> bool:
    try:
        config = load_data_yaml(data_yaml)
        names = class_names_from_config(config)
    except (FileNotFoundError, ValueError) as error:
        report("FAIL", str(error))
        return False
    report("OK", f"data.yaml ditemukan: {data_yaml}")
    differences = compare_class_names(names)
    for difference in differences:
        report("FAIL", f"Kelas tidak sesuai tabel penelitian: {difference}")
    for split, image_dir in resolve_split_dirs(config, data_yaml).items():
        count = sum(1 for _ in image_dir.iterdir()) if image_dir.is_dir() else 0
        status = "FAIL" if not image_dir.is_dir() else ("OK" if count else "WARN")
        suffix = "" if count else " -> belum ada data; jalankan split_dataset.py"
        report(status, f"Split '{split}': {image_dir} ({count} file){suffix}")
    return not differences


def main() -> int:
    parser = argparse.ArgumentParser(description="Periksa environment training YOLOv11.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML, help="Path data.yaml")
    args = parser.parse_args()

    print("=== Pemeriksaan environment ===")
    check_nvidia_smi()
    results = {
        "python": check_python(),
        "torch_cuda": check_torch(),
        "ultralytics": check_ultralytics(),
        "data_yaml": check_data_yaml(args.data.resolve()),
    }
    print("\n=== Ringkasan ===")
    for name, passed in results.items():
        report("OK" if passed else "FAIL", name)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
