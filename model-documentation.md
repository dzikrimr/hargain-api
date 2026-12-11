# Dokumentasi Teknis Model Deteksi Bahan Pangan (YOLOv11n `v18`)

Dokumen ini disusun berdasarkan audit langsung terhadap source code, konfigurasi, dataset, log pelatihan, checkpoint, hasil evaluasi, dan implementasi API aktual pada repositori `yolo-bahan-pangan` untuk mendukung penyusunan **Subbab 5.6.1 – 5.6.4** skripsi **HargAIn**.

> **Catatan Audit:** Seluruh angka, jalur berkas, dan respons API pada dokumen ini bersumber dari artefak eksperimen final **`v18`** (`dataset_v18` + `yolo11n_v18_20261210` + `test_v18`). Metrik turunan (F1-Score) disertai rumus dan sumber datanya, sedangkan informasi yang tidak terekam langsung di repositori ditandai secara eksplisit.

---

## 1. Persiapan Dataset (Subbab 5.6.1)

### 1.1 Sumber dan Jumlah Dataset
Berdasarkan konfigurasi impor [configs/roboflow_import.yaml](configs/roboflow_import.yaml) dan laporan pembagian [data/dataset_v18/split_report.json](data/dataset_v18/split_report.json):
- **Sumber dataset**: 10 dataset ekspor format YOLOv11 dari **Roboflow** (1 kelas per dataset sumber), termasuk pembaruan dataset `cabai_rawit_hijau` (`v7`, `159` gambar valid / `381` objek; `1` label kosong dikeluarkan) dan `cabai_rawit_merah` (`v8`, `160` gambar / `319` objek), yang digabung ke `data/annotated/` melalui `scripts/import_roboflow.py`.
- **Jumlah kandidat awal**: `5.731` gambar (`2.586` grup foto unik setelah pengelompokan anti-leakage; `1.299` grup memiliki lebih dari satu gambar).
- **Penyeimbangan kelas (*class balancing*)**: diterapkan batas maksimum `max_images_per_class = 400` pada level gambar/grup. Hanya kelas `telur_ayam_ras` yang melebihi batas (`3.850` gambar tersedia -> dipangkas menjadi `400` gambar terpilih); 9 kelas lainnya berada di bawah target `400` sehingga seluruh gambar validnya dipertahankan.
- **Total dataset aktif (`dataset_v18`)**: **`2.281` gambar** dan **`19.083` objek (bounding box)**, tanpa gambar negatif (`negative_images = 0`, `include_empty_labels = false`).

### 1.2 Distribusi Jumlah Gambar dan Objek per Kelas
Sumber data: [data/dataset_v18/split_report.json](data/dataset_v18/split_report.json) (dibuat `20261210_142024`).

| ID | Nama Kelas | Tersedia (`annotated`) | Terpilih (`v18` aktual) | Train (Img / Obj) | Val (Img / Obj) | Test (Img / Obj) | Total Objek |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `cabai_merah_besar` | 189 (+1\*) | 190 | 133 / 270 | 19 / 51 | 38 / 67 | 388 |
| 1 | `cabai_merah_keriting` | 176 | 176 | 123 / 174 | 18 / 51 | 35 / 48 | 273 |
| 2 | `cabai_rawit_hijau` | 158 (+1\*) | 159 | 111 / 320 | 16 / 18 | 32 / 43 | 381 |
| 3 | `cabai_rawit_merah` | 160 | 160 | 112 / 221 | 16 / 34 | 32 / 64 | 319 |
| 4 | `bawang_merah` | 312 | 312 | 218 / 2.287 | 31 / 217 | 63 / 449 | 2.953 |
| 5 | `bawang_putih` | 240 | 240 | 168 / 5.295 | 24 / 658 | 48 / 1.257 | 7.210 |
| 6 | `daging_sapi` | 201 | 201 | 141 / 328 | 20 / 65 | 40 / 85 | 478 |
| 7 | `daging_ayam_ras` | 203 | 203 | 142 / 317 | 20 / 45 | 41 / 86 | 448 |
| 8 | `telur_ayam_ras` | 3.850 | 400 | 280 / 3.323 | 40 / 470 | 80 / 862 | 4.655 |
| 9 | `gula_pasir` | 240 | 240 | 168 / 1.378 | 24 / 163 | 48 / 437 | 1.978 |
| **Total** | **10 Kelas** | **5.731** | **2.281** | **1.596 / 13.913** | **228 / 1.772** | **457 / 3.398** | **19.083** |

*\*Catatan teknis balancing (`scripts/split_dataset.py` baris 102–131): pada `split_report.json`, field `balancing.per_class` hanya mencatat grup single-class (total `2.279`), sedangkan `1` grup multi-kelas (`multi_class_groups_kept: 1`) yang berisi 2 gambar single-class (1 `cabai_merah_besar` + 1 `cabai_rawit_hijau`) dipertahankan terpisah dan terhitung penuh pada `distribution` serta file aktual di disk. Angka yang tepat untuk dilaporkan adalah total aktual **`2.281` gambar**.*

### 1.3 Pembagian Train, Validation, dan Test
Sumber data: [data/dataset_v18/split_report.json](data/dataset_v18/split_report.json) & [runs/train/yolo11n_v18_20261210/experiment_config.json](runs/train/yolo11n_v18_20261210/experiment_config.json).

| Split | Rasio Target | Jumlah Gambar | Persentase Aktual | Jumlah Objek |
|---|---:|---:|---:|---:|
| **Train** | 70% (`0.7`) | 1.596 | 69,97% | 13.913 |
| **Validation** | 10% (`0.1`) | 228 | 10,00% | 1.772 |
| **Test** | 20% (`0.2`) | 457 | 20,04% | 3.398 |
| **Total** | **100%** | **2.281** | **100,00%** | **19.083** |

- **Metode split**: *Iterative greedy stratification* pada level grup (`seed = 42`).
- **Pencegahan data leakage**: pengelompokan varian augmentasi Roboflow menggunakan `group_regex = "roboflow"` dan deteksi *near-duplicate* menggunakan `dHash 16x16` (`near_dup_distance = 3`), sehingga varian dari foto asli yang sama tidak tersebar ke split berbeda.

### 1.4 Preprocessing dan Augmentasi
1. **Saat impor dataset (`scripts/import_roboflow.py` & `configs/roboflow_import.yaml`)**:
   - Label polygon (jika ada) dikonversi otomatis menjadi format bounding box YOLO (`class_id x_center y_center width height`, ternormalisasi `0–1`).
   - Gambar tanpa anotasi (`label_kosong`) otomatis dikeluarkan saat impor.
2. **Saat pelatihan online (Ultralytics `args.yaml`)**:
   - **Preprocessing**: letterbox resize ke `imgsz = 640 × 640`, normalisasi piksel otomatis, `rect = false`, `multi_scale = false`.
   - **Augmentasi aktif**:
     - Mosaic: `mosaic = 1.0` (dinonaktifkan 10 epoch terakhir via `close_mosaic = 10`)
     - Horizontal flip: `fliplr = 0.5` (`flipud = 0.0`)
     - Color jitter HSV: `hsv_h = 0.015`, `hsv_s = 0.7`, `hsv_v = 0.4`
     - Geometris: `translate = 0.1`, `scale = 0.5` (`degrees = 0.0`, `shear = 0.0`, `perspective = 0.0`)
     - Random erasing: `erasing = 0.4`, auto-augment: `randaugment`
     - Nonaktif: `mixup = 0.0`, `cutmix = 0.0`, `copy_paste = 0.0`, `bgr = 0.0`.
3. **[Belum Tersedia / Perlu Verifikasi]**: Rincian preprocessing/augmentasi offline di platform Roboflow sebelum ekspor tidak tersimpan di repositori; cek riwayat versi di Roboflow apabila ingin dicantumkan.

### 1.5 Konfigurasi Dataset (`data.yaml`)
Lokasi: [data/dataset_v18/data.yaml](data/dataset_v18/data.yaml)

```yaml
path: C:\Users\ADMIN\Documents\WEBSITE\scripshi\yolo-bahan-pangan\data\dataset_v18

train: images/train
val: images/val
test: images/test

names:
  0: cabai_merah_besar
  1: cabai_merah_keriting
  2: cabai_rawit_hijau
  3: cabai_rawit_merah
  4: bawang_merah
  5: bawang_putih
  6: daging_sapi
  7: daging_ayam_ras
  8: telur_ayam_ras
  9: gula_pasir
```

### 1.6 Contoh Gambar dan Anotasi Bounding Box
- **Visualisasi batch gambar + bounding box ground truth yang tersedia**:
  - Batch training (dengan augmentasi mosaic): [runs/train/yolo11n_v18_20261210/train_batch0.jpg](runs/train/yolo11n_v18_20261210/train_batch0.jpg), [train_batch1.jpg](runs/train/yolo11n_v18_20261210/train_batch1.jpg), [train_batch2.jpg](runs/train/yolo11n_v18_20261210/train_batch2.jpg)
  - Batch ground truth test set: [runs/evaluate/test_v18/val_batch0_labels.jpg](runs/evaluate/test_v18/val_batch0_labels.jpg), [val_batch1_labels.jpg](runs/evaluate/test_v18/val_batch1_labels.jpg), [val_batch2_labels.jpg](runs/evaluate/test_v18/val_batch2_labels.jpg)
  - Distribusi ukuran & posisi bounding box: [runs/train/yolo11n_v18_20261210/labels.jpg](runs/train/yolo11n_v18_20261210/labels.jpg)

---

## 2. Pelatihan Model (Subbab 5.6.2)

Seluruh data di bawah merujuk pada eksperimen produksi aktif: **`runs/train/yolo11n_v18_20261210`**.

### 2.1 Varian Model, Pretrained Weights, dan Konfigurasi Aktual
Sumber: [runs/train/yolo11n_v18_20261210/args.yaml](runs/train/yolo11n_v18_20261210/args.yaml), [experiment_config.json](runs/train/yolo11n_v18_20261210/experiment_config.json), dan [results.csv](runs/train/yolo11n_v18_20261210/results.csv).

| Parameter | Nilai Aktual | Keterangan |
|---|---|---|
| Varian arsitektur | **YOLOv11 Nano (`yolo11n`)** | Task: `detect` (10 kelas) |
| Pretrained weights | `yolo11n.pt` (`5.613.764` bytes / `5,35 MiB`) | `pretrained: true` (transfer learning COCO) |
| Jumlah Epoch | `100` (selesai penuh 100/100) | `patience: 20` (tidak terpicu early stopping) |
| Epoch Terbaik (`best.pt`) | **Epoch 85** | Fitness terbaik (`0.57101`) pada split `val` |
| Batch Size | `4` | Disesuaikan dengan VRAM 4 GB (`nbs: 64`) |
| Image Size (`imgsz`) | `640 × 640` | Resolusi input standar YOLO11 |
| Optimizer | `optimizer: auto` -> **`AdamW`** | Lihat pembuktian deterministik Ultralytics di bawah |
| Learning Rate (`args.yaml`) | `lr0: 0.01`, `lrf: 0.01`, `warmup_epochs: 3.0` | `cos_lr: false` (linear decay), `weight_decay: 0.0005` |
| Learning Rate Aktual (`results.csv`) | Warmup ep.1 `0.000237` -> ep.4 `0.000692794` -> ep.100 `0.0000142` | Sesuai `AdamW` auto-fit `lr0 = 0.000714`, `momentum/beta1 = 0.9` |
| Loss Weights | `box: 7.5`, `cls: 0.5`, `dfl: 1.5` | Default Ultralytics |
| Mixed Precision (`amp`) | `true` | Otomatis di GPU CUDA |
| Seed & Reproducibility | `seed: 42`, `deterministic: true` | `workers: 2`, `val: true`, `split: val` |

> **Verifikasi Optimizer (`AdamW`)**: Checkpoint final `best.pt` dan `last.pt` di-strip oleh Ultralytics di akhir training (`ckpt["optimizer"] = None`). Namun berdasarkan kode sumber deterministik `ultralytics.engine.trainer.BaseTrainer._setup_train` & `build_optimizer` pada Ultralytics `8.3.205`, jumlah iterasi dihitung sebagai $\lceil 1596 / \max(4, 64) \rceil \times 100 = 25 \times 100 = 2.500 \le 10.000$, sehingga `optimizer="auto"` secara deterministik memilih **`AdamW`** dengan $lr_0 = \text{round}(0.002 \times 5 / (4 + 10), 6) = 0.000714$ dan `momentum = 0.9` — terkonfirmasi eksak hingga 6 angka desimal pada `results.csv` (`lr/pg0` epoch 4 = `0.000692794`).

### 2.2 Framework dan Hardware
Sumber: [runs/train/yolo11n_v18_20261210/experiment_config.json](runs/train/yolo11n_v18_20261210/experiment_config.json) & [requirements.txt](requirements.txt).

| Komponen | Spesifikasi Aktual |
|---|---|
| Bahasa Pemrograman | Python `3.11.9` |
| Deep Learning Framework | PyTorch `2.8.0+cu126` (CUDA `12.6`), TorchVision `0.23.0+cu126` |
| Library Object Detection | Ultralytics `8.3.205` |
| GPU | `NVIDIA GeForce RTX 2050` (VRAM `4.0 GiB`, `device: "0"`) |
| Sistem Operasi | Windows (pelatihan lokal) |
| CPU & RAM Host | **[Belum Tersedia]** — tidak tercatat di `experiment_config.json`; lengkapi manual dari spesifikasi laptop bila perlu |

### 2.3 Durasi Pelatihan Aktual
Sumber: kolom `time` pada [runs/train/yolo11n_v18_20261210/results.csv](runs/train/yolo11n_v18_20261210/results.csv).
- **Total durasi (100 epoch)**: **`7.593,27 detik`** (`126,55 menit` atau `2,11 jam`).
- **Waktu mencapai checkpoint terbaik (epoch 85)**: `6.481,85 detik` (`108,03 menit`).
- **Timestamp penyimpanan `best.pt`**: `2026-12-10T16:09:07` (tercatat pada metadata checkpoint).

---

## 3. Hasil Evaluasi Model (Subbab 5.6.3)

### 3.1 Perbandingan Metrik: Validation vs Test
Evaluasi training dan pemilihan `best.pt` dilakukan murni pada **`split: val`** (`228` gambar). Split **`test`** (`457` gambar, `3.398` objek) hanya digunakan satu kali setelah training selesai melalui `scripts/evaluate.py --weights runs/train/yolo11n_v18_20261210/weights/best.pt --data data/dataset_v18/data.yaml --name test_v18`.

Pada Ultralytics `8.3.205` (`ap_per_class`), nilai `Precision` dan `Recall` seluruh kelas diekstrak pada **satu confidence threshold global yang sama** (titik maksimum rata-rata kurva F1). Nilai **F1-Score** dihitung dengan rumus $F_1 = \frac{2 \times P \times R}{P + R}$.

| Split & Sumber Data | Epoch / Kondisi | Precision | Recall | F1-Score *(harmonic P,R)* | mAP@50 | mAP@50-95 |
|---|---|---:|---:|---:|---:|---:|
| **Validation (Terbaik)** — `results.csv` & `best.pt` | Epoch 85 (228 gambar) | `0.8485` | `0.6905` | `0.7614` | `0.7839` | `0.5710` |
| **Validation (Akhir)** — `results.csv` | Epoch 100 (228 gambar) | `0.8296` | `0.7104` | `0.7654` | `0.7794` | `0.5650` |
| **Test (Final Holdout)** — `runs/evaluate/test_v18/metrics.json` | `best.pt` (epoch 85), 457 gambar, default `evaluate.py`\* | **`0.8159`** | **`0.7889`** | **`0.8022`** *(mean per-class: `0.7987`)* | **`0.8304`** | **`0.5873`** |

*\*Catatan: `metrics.json` tidak menyimpan field parameter CLI evaluasi secara terpisah; nilai `conf = 0.001`, `iou = 0.7`, `imgsz = 640`, `batch = 4` adalah parameter default `scripts/evaluate.py` yang digunakan saat eksekusi `test_v18`.*

**Ringkasan Perkembangan Loss (Training vs Validation)** dari [runs/train/yolo11n_v18_20261210/results.csv](runs/train/yolo11n_v18_20261210/results.csv):

| Epoch | `train/box_loss` | `train/cls_loss` | `train/dfl_loss` | `val/box_loss` | `val/cls_loss` | `val/dfl_loss` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.3506 | 3.3282 | 1.4487 | 1.3364 | 2.1815 | 1.5738 |
| 85 *(best)* | 0.9321 | 0.6562 | 1.1633 | 1.0760 | 0.8382 | 1.3658 |
| 100 *(last)* | 0.8116 | 0.5247 | 1.1064 | 1.0816 | 0.8638 | 1.3699 |

**Kecepatan Inferensi pada Split Test** (`runs/evaluate/test_v18/metrics.json`, **GPU RTX 2050 lokal**, `batch=4`, `imgsz=640`):
- Preprocess: `0,60 ms/gambar` (`0.5953 ms`)
- Inference: `9,68 ms/gambar` (`9.6836 ms`)
- Postprocess: `2,36 ms/gambar` (`2.3620 ms`)
- Total waktu per gambar: ~**`12,64 ms`** (~`79 FPS` di GPU lokal). *(Catatan: ini adalah benchmark GPU lokal, bukan latency inferensi CPU di Cloud Run yang belum diukur).*

### 3.2 Metrik Evaluasi per Kelas (Split Test — 457 Gambar, 3.398 Objek)
Sumber: [runs/evaluate/test_v18/per_class_metrics.csv](runs/evaluate/test_v18/per_class_metrics.csv) dan [data/dataset_v18/split_report.json](data/dataset_v18/split_report.json). Seluruh pasangan $(P_c, R_c)$ berada pada satu confidence threshold global yang sama.

| ID | Nama Kelas | Img Test | Obj Test | Precision | Recall | F1-Score *(terhitung)* | mAP@50 | mAP@50-95 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `cabai_merah_besar` | 38 | 67 | 0.8659 | 0.5781 | 0.6933 | 0.7157 | 0.5180 |
| 1 | `cabai_merah_keriting` | 35 | 48 | 0.8095 | 0.7082 | 0.7555 | 0.7191 | 0.5396 |
| 2 | `cabai_rawit_hijau` | 32 | 43 | 0.7137 | 0.7442 | 0.7286 | 0.7993 | 0.6134 |
| 3 | `cabai_rawit_merah` | 32 | 64 | 0.7459 | 0.7188 | 0.7321 | 0.7316 | 0.3866 |
| 4 | `bawang_merah` | 63 | 449 | 0.7700 | 0.8374 | 0.8023 | 0.8209 | 0.3724 |
| 5 | `bawang_putih` | 48 | 1.257 | 0.8220 | 0.7713 | 0.7958 | 0.8587 | 0.5911 |
| 6 | `daging_sapi` | 40 | 85 | 0.7828 | 0.8471 | 0.8137 | 0.8456 | 0.6306 |
| 7 | `daging_ayam_ras` | 41 | 86 | 0.8727 | 0.8837 | 0.8782 | 0.9489 | 0.8041 |
| 8 | `telur_ayam_ras` | 80 | 862 | 0.9237 | 0.9722 | 0.9473 | 0.9871 | 0.8369 |
| 9 | `gula_pasir` | 48 | 437 | 0.8531 | 0.8284 | 0.8406 | 0.8769 | 0.5806 |
| **Overall** | **All Classes (Test)** | **457** | **3.398** | **0.8159** | **0.7889** | **0.8022** *(mean: `0.7987`)* | **0.8304** | **0.5873** |

### 3.3 Kompleksitas, Parameter, dan Ukuran File Model
- **Jumlah layer**: `181 layers` (unfused) / `100 layers` (fused saat inferensi)
- **Jumlah parameter**: **`2.591.790` parameter** (unfused) / `2.584.102` parameter (fused)
- **Komputasi**: `6,4 GFLOPs` (unfused) / `6,3 GFLOPs` (fused pada input `640 × 640`)
- **Ukuran file checkpoint `best.pt`**: **`5.457.882 bytes`** (`5,21 MiB` / `5,46 MB`)

### 3.4 Visualisasi Evaluasi & Contoh Hasil Prediksi yang Tersedia
- **Grafik Training & Validation Loss + Metrik per Epoch**: [runs/train/yolo11n_v18_20261210/results.png](runs/train/yolo11n_v18_20261210/results.png)
- **Confusion Matrix (Test Set)**:
  - Normalisasi: [runs/evaluate/test_v18/confusion_matrix_normalized.png](runs/evaluate/test_v18/confusion_matrix_normalized.png)
  - Jumlah absolut: [runs/evaluate/test_v18/confusion_matrix.png](runs/evaluate/test_v18/confusion_matrix.png) & [confusion_matrix_counts.csv](runs/evaluate/test_v18/confusion_matrix_counts.csv)
- **Kurva Evaluasi (Test Set)**:
  - [BoxPR_curve.png](runs/evaluate/test_v18/BoxPR_curve.png), [BoxF1_curve.png](runs/evaluate/test_v18/BoxF1_curve.png), [BoxP_curve.png](runs/evaluate/test_v18/BoxP_curve.png), [BoxR_curve.png](runs/evaluate/test_v18/BoxR_curve.png)
- **Contoh Hasil Prediksi vs Ground Truth (Test Set)**:
  - [val_batch0_pred.jpg](runs/evaluate/test_v18/val_batch0_pred.jpg) vs [val_batch0_labels.jpg](runs/evaluate/test_v18/val_batch0_labels.jpg)
  - [val_batch1_pred.jpg](runs/evaluate/test_v18/val_batch1_pred.jpg) vs [val_batch1_labels.jpg](runs/evaluate/test_v18/val_batch1_labels.jpg)
  - [val_batch2_pred.jpg](runs/evaluate/test_v18/val_batch2_pred.jpg) vs [val_batch2_labels.jpg](runs/evaluate/test_v18/val_batch2_labels.jpg)

### 3.5 Analisis Kelas dengan Performa Terbaik dan Terendah
Berdasarkan `test_v18/per_class_metrics.csv`, `test_v18/confusion_matrix_counts.csv`, dan perbandingan terhadap iterasi `v17`:
1. **Performa Terbaik**:
   - **`telur_ayam_ras`** tertinggi di seluruh metrik (`mAP@50 = 0.9871`, `mAP@50-95 = 0.8369`, `F1 = 0.9473`, `848` TP, hanya `14` FN, `0` salah klasifikasi antar-kelas).
   - **`daging_ayam_ras`** menempati peringkat kedua (`mAP@50 = 0.9489`, `mAP@50-95 = 0.8041`, `F1 = 0.8782`, hanya `4` FN).
   - **`gula_pasir`** (`mAP@50 = 0.8769`, `F1 = 0.8406`) dan **`bawang_putih`** (`mAP@50 = 0.8587`, `F1 = 0.7958`).
2. **Dampak Pembaruan Dataset Cabai Rawit (`v17` -> `v18`)**:
   - **`cabai_rawit_hijau`** melonjak drastis: F1 naik dari `0.5785` -> **`0.7286`** (**+0.1501**), `mAP@50` naik dari `0.5926` -> **`0.7993`** (**+0.2067**), dan FP background turun tajam dari `133` menjadi hanya `37`.
   - **`cabai_rawit_merah`** naik dari F1 `0.6796` -> **`0.7321`** (**+0.0525**), `Precision` naik dari `0.6318` -> `0.7459`.
   - Dampaknya mendorong **F1-Score overall** dari `0.7875` (`v17`) menembus target menjadi **`0.8022`** (`v18`).
3. **Performa Terendah pada `v18`**:
   - **`cabai_merah_besar`** memiliki F1 terendah (`0.6933`, `mAP@50 = 0.7157`) karena Recall rendah (`0.5781`, dengan `13` FN background dan `6` objek tertukar ke `cabai_rawit_merah` / `cabai_merah_keriting`), meskipun Precision-nya tinggi (`0.8659`).
   - **`bawang_merah`** (`mAP@50-95 = 0.3724`) dan **`cabai_rawit_merah`** (`mAP@50-95 = 0.3866`) memiliki `mAP@50` baik (`0.8209` & `0.7316`), namun akurasi kotak ketat pada ambang IoU tinggi masih menantang akibat objek kecil/bertumpuk.

---

## 4. Implementasi Model pada API (Subbab 5.6.4)

Sumber audit: [app/main.py](app/main.py), [app/core/config.py](app/core/config.py), [app/services/vision_service.py](app/services/vision_service.py), [app/api/routes/detection.py](app/api/routes/detection.py), dan [Dockerfile](Dockerfile).

### 4.1 Format, Checkpoint, dan Pemuatan Model
- **Format & Checkpoint**: PyTorch `.pt` — lokal menggunakan `runs/train/yolo11n_v18_20261210/weights/best.pt`, sedangkan pada image Docker/Cloud Run disalin ke `/app/models/best.pt` (`MODEL_WEIGHTS=/app/models/best.pt`, `MODEL_DEVICE=cpu`, `torch==2.8.0+cpu`).
- **Mekanisme Pemuatan (Singleton Startup)**: `VisionService` memuat `YOLO(weights_path)` **satu kali saat startup** melalui FastAPI `lifespan`, dan menangani setiap request secara stateless di memori (`io.BytesIO`).

### 4.2 Alur Preprocessing, Inferensi, dan Postprocessing
1. **Preprocessing (`VisionService.decode_and_validate_image`)**: validasi berkas tidak kosong & ukuran `<= 10 MB`, verifikasi integritas (`PIL.Image.verify()`), koreksi orientasi EXIF (`ImageOps.exif_transpose()`), konversi `RGB`, dilanjutkan letterbox resize `imgsz = 640` dan normalisasi internal Ultralytics.
2. **Inferensi (`VisionService.predict`)**: `model.predict(source=image, conf=conf, imgsz=640, verbose=False)` (+ `device` bila diset di env).
3. **Postprocessing**: NMS internal Ultralytics, ekstraksi koordinat `x1, y1, x2, y2` piksel skala asli (2 desimal) dan `confidence` (4 desimal), pengurutan menurun berdasarkan `confidence`, deduplikasi kelas ke `komoditas_terdeteksi`, serta pencocokan opsional dengan harga SISKAPERBAPO Kabupaten Malang (`include_prices=true`).

### 4.3 Confidence Threshold dan IoU Threshold
| Parameter | Nilai Aktual di API | Keterangan |
|---|---|---|
| **Confidence Threshold (`conf`)** | Default **`0.25`** (`DEFAULT_CONF_THRESHOLD`) | Dapat diubah via env `DEFAULT_CONF` atau query `?conf=...` (`0.0–1.0`) |
| **IoU Threshold NMS (`iou`)** | Default **`0.7`** (`DEFAULT_CFG.iou` Ultralytics `8.3.205`) | Tidak di-override di `vision_service.py`, sehingga memakai standar NMS Ultralytics (`iou = 0.7`, `max_det = 300`) |

### 4.4 Penanganan Input Tidak Valid dan Kondisi Tanpa Deteksi

| Skenario | HTTP Status | Respons / Penanganan Aktual |
|---|---|---|
| **Gambar valid, tidak ada objek terdeteksi** | `200 OK` | `jumlah_deteksi: 0`, `detections: []`, `komoditas_terdeteksi: []`, `metadata_harga: null`, `pesan: "Objek bahan pangan belum berhasil diidentifikasi. Silakan coba gambar lain."` |
| **Berkas bukan gambar / rusak** | `400 Bad Request` | `{"detail": "Berkas tidak valid atau tidak dapat dibaca sebagai gambar."}` (inferensi tidak dijalankan) |
| **Berkas kosong (`0 bytes`)** | `400 Bad Request` | `{"detail": "Berkas gambar kosong."}` |
| **Ukuran berkas > 10 MB** | `400 Bad Request` | `{"detail": "Ukuran berkas gambar melebihi batas 10 MB."}` |
| **Parameter `conf` di luar `0.0–1.0`** | `422 Unprocessable Entity` | Validasi otomatis FastAPI `Query(ge=0.0, le=1.0)` |
| **Bobot model tidak ditemukan** | `500 Internal Server Error` | Pesan `FileNotFoundError` dengan path bobot yang dicari |

---

## 5. Indeks Artefak Handover (`v18`)

| Kategori | Lokasi Artefak |
|---|---|
| Konfigurasi dataset & impor | [data/dataset_v18/data.yaml](data/dataset_v18/data.yaml), [configs/roboflow_import.yaml](configs/roboflow_import.yaml) |
| Laporan split & manifest | [data/dataset_v18/split_report.json](data/dataset_v18/split_report.json), [data/dataset_v18/split_manifest.csv](data/dataset_v18/split_manifest.csv) |
| Konfigurasi & log training `v18` | [runs/train/yolo11n_v18_20261210/args.yaml](runs/train/yolo11n_v18_20261210/args.yaml), [experiment_config.json](runs/train/yolo11n_v18_20261210/experiment_config.json), [results.csv](runs/train/yolo11n_v18_20261210/results.csv), [results.png](runs/train/yolo11n_v18_20261210/results.png) |
| Checkpoint model produksi | [runs/train/yolo11n_v18_20261210/weights/best.pt](runs/train/yolo11n_v18_20261210/weights/best.pt) (`5,21 MiB`), [last.pt](runs/train/yolo11n_v18_20261210/weights/last.pt) |
| Hasil evaluasi split test `v18` | [runs/evaluate/test_v18/metrics.json](runs/evaluate/test_v18/metrics.json), [per_class_metrics.csv](runs/evaluate/test_v18/per_class_metrics.csv), [confusion_matrix_counts.csv](runs/evaluate/test_v18/confusion_matrix_counts.csv) |
| Visualisasi evaluasi & prediksi | [confusion_matrix_normalized.png](runs/evaluate/test_v18/confusion_matrix_normalized.png), [BoxPR_curve.png](runs/evaluate/test_v18/BoxPR_curve.png), [BoxF1_curve.png](runs/evaluate/test_v18/BoxF1_curve.png), [val_batch0_pred.jpg](runs/evaluate/test_v18/val_batch0_pred.jpg) – `val_batch2_pred.jpg` |
| Implementasi API & Deployment | [app/main.py](app/main.py), [app/services/vision_service.py](app/services/vision_service.py), [app/api/routes/detection.py](app/api/routes/detection.py), [app/core/config.py](app/core/config.py), [Dockerfile](Dockerfile) |
| Pengujian otomatis API | [tests/test_app.py](tests/test_app.py) |

---

## 6. Kesimpulan Kesiapan Artefak untuk Subbab 5.6.1 – 5.6.4

**Kesimpulan: SUDAH CUKUP dan siap digunakan untuk menyusun seluruh Subbab 5.6.1 – 5.6.4** dengan model produksi final **`v18`** (`F1-Score overall = 0.8022`, `mAP@50 = 0.8304`, `Precision = 0.8159`, `Recall = 0.7889`). Seluruh catatan transparansi (spesifikasi CPU/RAM host, riwayat preprocessing offline Roboflow, default parameter `evaluate.py`, dan perbedaan benchmark GPU lokal vs CPU Cloud Run) sudah ditandai secara jelas di setiap bagian terkait.
