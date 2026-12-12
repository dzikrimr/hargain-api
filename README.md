# HargAIn API — Deteksi Bahan Pangan YOLOv11n & Estimasi Harga

Layanan object detection, pengambilan harga harian **PIHPS Bank Indonesia (Kota Malang - Pasar Tradisional)**, dan estimasi belanja untuk **10 komoditas bahan pangan** menggunakan **YOLOv11 Nano (`yolo11n`)**, di-deploy ke **Microsoft Azure Container Apps** (via **GitHub Container Registry**) dengan penyimpanan cache harga di **Firebase Firestore** dan penjadwalan harian melalui **GitHub Actions**, untuk diintegrasikan dengan aplikasi mobile **Flutter**.

Training dijalankan lokal di Windows dengan GPU NVIDIA GeForce RTX 2050 (VRAM 4 GB).

## 10 Kelas & Hasil Evaluasi Terakhir (`v18`)

Model aktif: `runs/train/yolo11n_v18_20261210/weights/best.pt`  
Dataset aktif: `data/dataset_v18/data.yaml` (rasio split `70/10/20`: `1.596` train / `228` val / `457` test)  
Evaluasi split **test** (`runs/evaluate/test_v18/metrics.json`):
- **Precision**: `0.8159` | **Recall**: `0.7889` | **F1-Score**: `0.8022` | **mAP50**: `0.8304` | **mAP50-95**: `0.5873`

| ID | Nama Kelas | Precision | Recall | mAP50 | mAP50-95 |
|---:|---|---:|---:|---:|---:|
| 0 | `cabai_merah_besar` | 0.8659 | 0.5781 | 0.7157 | 0.5180 |
| 1 | `cabai_merah_keriting` | 0.8095 | 0.7082 | 0.7191 | 0.5396 |
| 2 | `cabai_rawit_hijau` | 0.7137 | 0.7442 | 0.7993 | 0.6134 |
| 3 | `cabai_rawit_merah` | 0.7459 | 0.7188 | 0.7316 | 0.3866 |
| 4 | `bawang_merah` | 0.7700 | 0.8374 | 0.8209 | 0.3724 |
| 5 | `bawang_putih` | 0.8220 | 0.7713 | 0.8587 | 0.5911 |
| 6 | `daging_sapi` | 0.7828 | 0.8471 | 0.8456 | 0.6306 |
| 7 | `daging_ayam_ras` | 0.8727 | 0.8837 | 0.9489 | 0.8041 |
| 8 | `telur_ayam_ras` | 0.9237 | 0.9722 | 0.9871 | 0.8369 |
| 9 | `gula_pasir` | 0.8531 | 0.8284 | 0.8769 | 0.5806 |

> ID kelas tidak boleh digeser agar label yang sudah ada tetap valid.

## Struktur Folder

```text
hargain-api/
├── .github/workflows/               # CI/CD: build image ke GHCR & cron scraper harian (08:00 WIB)
├── .venv/                           # virtual environment (torch cu126 + ultralytics + fastapi)
├── app/                             # aplikasi layanan produksi (Layered Architecture)
│   ├── main.py                      # entrypoint FastAPI (app factory, lifespan, CORS)
│   ├── core/                        # konfigurasi, logging, & pemetaan 10 kelas -> PIHPS Bank Indonesia
│   ├── api/                         # HTTP layer (dependencies & routes: health, prices, detection)
│   ├── schemas/                     # kontrak Pydantic request/response
│   ├── services/                    # business logic (vision, scraper, price, estimation)
│   ├── repositories/                # persistence adapters (Firebase Firestore & JSON lokal)
│   └── jobs/                        # scheduled job harian (scrape_prices.py untuk GitHub Actions / cron)
├── configs/
│   └── roboflow_import.yaml         # pemetaan kelas ekspor Roboflow -> 10 kelas
├── data/
│   ├── annotated/<nama_kelas>/      # dataset master 10 kelas siap split
│   └── dataset_v18/                 # dataset split aktif (train/val/test + data.yaml)
├── reports/                         # laporan audit & dry-run split terakhir
├── runs/
│   ├── train/yolo11n_v18_20261210/  # bobot & metrik training v18 aktif
│   └── evaluate/test_v18/           # hasil evaluasi split test v18
├── scripts/                         # pipeline ML (import, audit, split, train, evaluate, predict)
├── tests/                           # pengujian otomatis API, scraper, estimasi, & Firestore
├── Dockerfile                       # image produksi CPU-only (Azure Container Apps / Docker)
├── .dockerignore
├── .env.example
├── requirements.txt                 # dependensi training YOLOv11 (CUDA)
├── requirements-app.txt             # dependensi runtime API, scraper, & Firebase
└── README.md
```

## Menjalankan Layanan API & Scraper

```powershell
# Pasang dependensi layanan (sekali saja)
.venv\Scripts\python -m pip install -r requirements-app.txt

# Jalankan REST API (Swagger UI di http://localhost:8000/docs)
.venv\Scripts\python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Jalankan job pengambilan harga harian PIHPS Bank Indonesia (Kota Malang - Pasar Tradisional)
.venv\Scripts\python -m app.jobs.scrape_prices

# Jalankan pengujian otomatis
.venv\Scripts\python -m pytest tests\test_app.py -v
```

## Persiapan Environment

```powershell
.venv\Scripts\Activate.ps1
# atau jika perlu install ulang:
.venv\Scripts\python -m pip install -r requirements.txt
```

Periksa kesiapan GPU & dataset aktif:

```powershell
.venv\Scripts\python scripts\check_environment.py
```

## Alur Pipeline

### 1. Impor & Audit Dataset

```powershell
.venv\Scripts\python scripts\import_roboflow.py --dry-run
.venv\Scripts\python scripts\import_roboflow.py
.venv\Scripts\python scripts\audit_dataset.py --source data\annotated
```

### 2. Split Dataset (70/10/20)

```powershell
.venv\Scripts\python scripts\split_dataset.py --source data\annotated --output data\dataset_v19 --train 0.7 --val 0.1 --test 0.2 --max-images-per-class 400 --dry-run --group-regex roboflow
```

Hapus `--dry-run` untuk mengeksekusi penyalinan.

### 3. Training

```powershell
# Uji cepat (smoke test)
.venv\Scripts\python scripts\train.py --smoke

# Training penuh (default: yolo11n.pt, epochs=100, imgsz=640, batch=4, patience=20)
.venv\Scripts\python scripts\train.py

# Melanjutkan training terhenti
.venv\Scripts\python scripts\train.py --resume runs\train\<nama_run>\weights\last.pt
```

### 4. Evaluasi & Prediksi

```powershell
.venv\Scripts\python scripts\evaluate.py --weights runs\train\yolo11n_v18_20261210\weights\best.pt --data data\dataset_v18\data.yaml
.venv\Scripts\python scripts\predict.py --weights runs\train\yolo11n_v18_20261210\weights\best.pt --source foto.jpg --conf 0.4
```
