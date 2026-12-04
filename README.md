# Deteksi Api dan Asap Menggunakan YOLO11n

Proyek ini dibuat untuk mendeteksi api (*fire*) dan asap (*smoke*) pada gambar menggunakan model **YOLO11n**. Model dilatih kembali (*fine-tuning*) menggunakan dataset FASDD_CV dengan beberapa jenis augmentasi untuk melihat pengaruhnya terhadap hasil deteksi, terutama pada gambar yang gelap dan memiliki *noise*.

Model yang sudah dilatih juga digunakan dalam REST API berbasis FastAPI agar pengguna dapat mengunggah gambar dan mendapatkan hasil deteksi.

## 1. Dataset

Dataset yang digunakan adalah [FASDD_CV](https://universe.roboflow.com/forestfiresmoke/fasdd_cv-dx83j), yang memiliki dua kelas, yaitu `fire` dan `smoke`.

Setelah pemeriksaan dan penghapusan tiga gambar dengan anotasi yang tidak valid, jumlah dataset yang digunakan adalah:

| Dataset | Jumlah Gambar |
|---|---:|
| Training | 47.658 |
| Validation | 31.769 |
| Testing | 15.884 |
| **Total** | **95.311** |

## 2. Eksperimen

Terdapat tiga eksperimen yang dilakukan:

| Eksperimen | Augmentasi |
|---|---|
| E1 | Augmentasi standar Ultralytics |
| E2 | Augmentasi standar + Random Gamma |
| E3 | Augmentasi standar + Random Gamma + ISO Noise |

Ketiga model dilatih menggunakan konfigurasi yang sama, yaitu 100 epoch, batch size 8, ukuran gambar 640 × 640 piksel, dan seed 42.

Setelah pelatihan, setiap model diuji pada empat kondisi:

- **T1:** Gambar asli (100% kecerahan).
- **T2:** Kecerahan diturunkan menjadi 75%.
- **T3:** Kecerahan diturunkan menjadi 50%.
- **T4:** Kecerahan 50% dengan tambahan ISO Noise.

## 3. Struktur Folder

```text
firesmoke_detection-main/
├── Configs/
├── Data/
│   ├── data.yaml
│   └── prepare_dataset.py
├── Training/
│   ├── train_e1.py
│   ├── train_e2.py
│   ├── train_e3.py
│   └── yolo11n.pt
├── Evaluation/
│   ├── prepare_eval_set.py
│   ├── evaluate_12.py
│   ├── analyze_errors.py
│   ├── evaluation_summary.csv
│   └── Error_Analysis_T4/
├── Models/
│   ├── E1/best.pt
│   ├── E2/best.pt
│   └── E3/best.pt
├── inference_api/
│   ├── app/
│   ├── main.py
│   └── env.example
├── requirements.txt
└── README.md
```

Folder `Training` berisi kode pelatihan, `Evaluation` berisi kode dan hasil pengujian, `Models` berisi bobot model yang sudah dilatih, sedangkan `inference_api` berisi kode REST API.

## 4. Kebutuhan Library

Proyek ini dikembangkan menggunakan Python 3.11 dengan beberapa library utama, seperti Ultralytics, PyTorch, Albumentations, OpenCV, dan FastAPI. Seluruh library yang dibutuhkan beserta versinya telah dicantumkan dalam file requirements.txt.

## 5. Persiapan Dataset

Unduh dan ekstrak dataset FASDD_CV terlebih dahulu. Setelah itu, sesuaikan lokasi `SOURCE` dan `DEST` pada file `Data/prepare_dataset.py`.

Jalankan:

```bash
python Data/prepare_dataset.py
```

Kode ini digunakan untuk memeriksa pembagian dataset, mengecualikan tiga gambar dengan anotasi tidak valid, serta menyiapkan folder gambar dan label untuk YOLO.

Setelah proses selesai, ubah bagian `path` dalam `Data/data.yaml` sesuai lokasi dataset pada komputer yang digunakan.

```yaml
path: /lokasi/dataset/FASDD_CV_Kaggle_Training
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: fire
  1: smoke
```

**Catatan:** `/lokasi/dataset/FASDD_CV_Kaggle_Training` hanya merupakan contoh. Ganti dengan lokasi folder dataset yang sebenarnya. Pada Windows, proses pembuatan *symbolic link* oleh `prepare_dataset.py` mungkin memerlukan izin tambahan.

## 6. Pelatihan Model

Pelatihan dapat dijalankan dari folder utama proyek menggunakan perintah berikut.

**E1 – Baseline**

```bash
python Training/train_e1.py
```

**E2 – Random Gamma**

```bash
python Training/train_e2.py
```

**E3 – Random Gamma + ISO Noise**

```bash
python Training/train_e3.py
```

Konfigurasi pelatihan terdapat pada `Configs/train_base.yaml`.

Hasil pelatihan disimpan pada folder `outputs/training/`. Bobot terbaik dari eksperimen yang sudah dilakukan juga tersedia pada folder `Models/E1`, `Models/E2`, dan `Models/E3`, masing-masing dengan nama `best.pt`.

Bobot tersebut dapat digunakan untuk pengujian atau prediksi tanpa perlu melatih model dari awal.

## 7. Pengujian dan Evaluasi

Sebelum pengujian, siapkan dataset dengan empat kondisi T1–T4:

```bash
python Evaluation/prepare_eval_set.py
```

Untuk menguji semua model pada seluruh kondisi:

```bash
python Evaluation/evaluate_12.py --all
```

Jika hanya ingin menguji E3 pada T4:

```bash
python Evaluation/evaluate_12.py --model E3 --condition T4
```

Evaluasi menggunakan metrik Precision, Recall, AP, mAP@50, dan mAP@50:95.

Ringkasan hasil pengujian tersedia pada `Evaluation/evaluation_summary.csv`.

Untuk melakukan analisis kesalahan prediksi:

```bash
python Evaluation/analyze_errors.py
```

Contoh gambar hasil prediksi yang berhasil maupun gagal tersedia pada folder `Evaluation/Error_Analysis_T4/`. Gambar tersebut memperlihatkan perbandingan anotasi asli (*ground truth*) dengan hasil prediksi E1, E2, dan E3.

### Hasil Pengujian

Berikut hasil ketiga model pada kondisi T4, yaitu gambar dengan kecerahan 50% dan tambahan ISO Noise.

| Model | mAP@50 | mAP@50:95 |
|---|---:|---:|
| E1 | 67,51% | 44,93% |
| E2 | 67,79% | 45,18% |
| E3 | **80,30%** | **56,84%** |

Pada kondisi T4, model E3 mendapatkan hasil terbaik dengan mAP@50 sebesar 80,30%, lebih tinggi 12,79 poin persentase dibandingkan E1.

## 8. Menjalankan REST API

Model hasil pelatihan digunakan dalam REST API berbasis FastAPI.

Pertama, masuk ke folder API:

```bash
cd inference_api
```

Salin file `env.example` menjadi `.env`, lalu sesuaikan konfigurasi model.

Contoh isi `.env`:

```env
MODEL_PATH=../Models/E3/best.pt
DEVICE=cpu
IMAGE_SIZE=640
DEFAULT_CONFIDENCE=0.25
IOU_THRESHOLD=0.5
MAX_DETECTIONS=300
MAX_FILE_SIZE=10485760
```

Pastikan `MODEL_PATH` sesuai dengan lokasi bobot yang ingin digunakan. Nilai konfigurasi lainnya dapat disesuaikan dengan kebutuhan.

Jalankan API menggunakan:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Setelah server berjalan, buka:

http://127.0.0.1:8000/docs

API juga dapat diuji melalui Postman.

### Endpoint API

| Endpoint | Metode | Fungsi |
|---|---|---|
| `/health` | GET | Memeriksa apakah API berjalan |
| `/predict` | POST | Mendeteksi api dan asap dengan keluaran JSON |
| `/predict/images` | POST | Menghasilkan gambar dengan anotasi hasil deteksi |

Untuk menggunakan `/predict` dan `/predict/images`, unggah gambar melalui parameter `file`.

Format gambar yang didukung adalah JPG, JPEG, dan PNG dengan ukuran maksimal 10 MB.

Hasil prediksi JSON berisi nama kelas, nilai *confidence*, koordinat *bounding box*, dan jumlah objek yang terdeteksi. Sementara itu, endpoint `/predict/images` menghasilkan gambar yang sudah diberi kotak deteksi dan label objek.

## 9. Catatan

Dataset tidak disertakan langsung dalam repository sehingga perlu diunduh dan disiapkan terlebih dahulu.

Kode pelatihan, evaluasi, analisis kesalahan, API, dan bobot model sudah disediakan agar hasil proyek dapat diperiksa dan digunakan kembali.

Pengujian dalam proyek ini menggunakan perubahan kecerahan dan *noise* sintetis. Oleh karena itu, hasilnya belum tentu sama ketika digunakan pada semua kondisi kamera dan pencahayaan di lingkungan nyata.
