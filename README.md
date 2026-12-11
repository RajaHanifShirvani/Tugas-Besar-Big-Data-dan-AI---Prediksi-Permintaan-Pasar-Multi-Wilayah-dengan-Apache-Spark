# Prediksi Permintaan Pasar Multi-Wilayah dengan Apache Spark

Tugas Besar **Artificial Intelligence dan Big Data** — Studi Kasus 2: *Prediksi Permintaan Pasar*.

| Anggota | NIM |
|---|---|
| Daniandra Prayusdisty Ilham | `103012300052` |
| Raja Hanif Shirvani | `103012300315` |

Proyek ini memprediksi penjualan harian **per toko, per kategori produk** untuk 14 hari ke depan menggunakan
dataset [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
dari jaringan supermarket Corporación Favorita, Ekuador: ±3 juta baris transaksi harian (2013–2017),
54 toko di 22 kota / 16 provinsi, 33 kategori produk, ditambah 4 tabel pendukung (toko, harga minyak, hari libur,
jumlah transaksi). Seluruh pemrosesan data dan pelatihan model dijalankan dengan
**Apache Spark (PySpark + Spark MLlib)**.

## Ringkasan pipeline

```
CSV Kaggle ──► Ingest (Spark, skema eksplisit, hitung seluruh baris, filter periode)
          ──► Preprocessing (cleaning, broadcast join 5 tabel, fill harga minyak, libur per wilayah,
                             fitur transaksi toko t-14, log1p)
          ──► Fitur (kalender, lag 14/21/28 & rolling mean via window function, anti-leakage)
          ──► Model Spark MLlib (Baseline, Linear Regression, Random Forest, Gradient-Boosted Trees)
          ──► Visualisasi Matplotlib + angka otomatis untuk laporan LaTeX
```

## Struktur repositori

```
├── run_pipeline.py          # titik masuk: menjalankan seluruh tahap
├── notebook_pipeline.ipynb  # versi notebook langkah demi langkah (untuk demo/presentasi)
├── run_windows.ps1          # setup + jalan dalam satu perintah (Windows)
├── TUTORIAL_MENJALANKAN.md  # panduan menjalankan langkah demi langkah
├── src/
│   ├── config.py            # parameter (periode, horizon uji, memori Spark, dll.)
│   ├── spark_session.py     # konfigurasi SparkSession (+ perbaikan khusus Windows)
│   ├── ingest.py            # baca CSV + filter periode
│   ├── preprocess.py        # cleaning, integrasi, transformasi
│   ├── features.py          # rekayasa fitur (window functions)
│   ├── train.py             # pelatihan & evaluasi model MLlib
│   ├── visualize.py         # EDA + grafik hasil model
│   └── report_values.py     # menulis report/results_values.tex
├── .github/workflows/pipeline.yml   # GitHub Actions: jalankan pipeline penuh (manual)
├── .github/workflows/test.yml       # GitHub Actions: uji cepat otomatis setiap push
├── scripts/download_data.sh         # unduh dataset via Kaggle API
├── tests/make_sample_data.py        # data sintetis kecil untuk uji cepat
└── report/                          # laporan LaTeX (main.tex, results_values.tex, figures/)
```

## Data

1. Buka https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data, tekan
   **Join Competition**, lalu **Download All** (`store-sales-time-series-forecasting.zip`, ±21 MB).
2. Ekstrak ke `data/raw/`. File yang dipakai: `train.csv`, `stores.csv`, `oil.csv`,
   `holidays_events.csv`, `transactions.csv` (`test.csv` dan `sample_submission.csv` tidak dipakai).

Atau otomatis via Kaggle API: `bash scripts/download_data.sh data/raw` (perlu `~/.kaggle/kaggle.json`).

## Cara menjalankan

> Panduan lengkap langkah demi langkah untuk Windows: **[TUTORIAL_MENJALANKAN.md](TUTORIAL_MENJALANKAN.md)**
> (atau satu perintah: `powershell -ExecutionPolicy Bypass -File run_windows.ps1`).
> Versi langkah demi langkah dengan grafik & tabel di tiap tahap: **[notebook_pipeline.ipynb](notebook_pipeline.ipynb)**
> (Jupyter; kernel `Python (favorita-spark)`).

### Lokal (Windows / Linux / macOS)
Prasyarat: Python 3.9–3.12, Java 8/11/17/21+ (`java -version`), RAM ≥ 8 GB.

```bash
python -m venv venv                       # Windows: lihat catatan di bawah
venv/bin/pip install -r requirements.txt  # Windows: venv\Scripts\pip ...
python run_pipeline.py --data-dir data/raw
```

**Catatan Windows** (sudah diuji di Windows 11, Python 3.10, Java 22, PySpark 3.5.3):
1. **Virtualenv harus di folder TANPA spasi.** Skrip `spark-submit.cmd` gagal bila path PySpark mengandung spasi
   (gejala: `'AKHIR' is not recognized as an internal or external command`).
   ```powershell
   python -m venv D:\venvs\favorita
   D:\venvs\favorita\Scripts\python -m pip install -r requirements.txt
   D:\venvs\favorita\Scripts\python run_pipeline.py --data-dir data/raw
   ```
2. **Tanpa `winutils.exe` (HADOOP_HOME)** Spark tidak bisa menulis Parquet/model di Windows. Pipeline mendeteksi ini
   otomatis dan menyimpan data fitur sebagai *checkpoint* lokal Spark (memori + disk), jadi tetap jalan; hanya
   `data/processed/features.parquet`, `outputs/best_model/` dan opsi `--reuse-processed` yang tidak tersedia.
   Masalah *loopback connection* JDK ≥ 16 juga ditangani otomatis (`src/spark_session.py`).

### GitHub Actions
1. Simpan kredensial Kaggle sebagai *repository secret* `KAGGLE_USERNAME` dan `KAGGLE_KEY`
   (Settings → Secrets and variables → Actions). Jangan menulis kredensial di kode.
2. Tab **Actions** → *Store Sales Demand Forecasting Pipeline* → **Run workflow**.
3. Hasil (grafik, `results_values.tex`, metrik) tersedia sebagai artefak **hasil-laporan** dan, bila
   `commit_results` dicentang, di-*commit* ke repo.

Workflow `test.yml` berjalan otomatis setiap *push* dan menguji pipeline dengan data sintetis.

### Opsi parameter

| Argumen | Default | Keterangan |
|---|---|---|
| `--start`, `--end` | `2013-01-01`, `2017-08-15` | periode analisis; default = seluruh data (±3 jt baris, ±9 menit); `--start 2016-01-01` lebih cepat |
| `--test-days` | `14` | horizon peramalan / panjang data uji |
| `--sample` | `1.0` | fraksi data latih; turunkan bila RAM terbatas |
| `--fast` | off | model lebih kecil (uji cepat) |
| `--driver-memory` | `4g` | memori driver Spark |
| `--cores` | `4` | jumlah core Spark; naikkan bersama `--driver-memory` (±1 GB per core untuk model pohon) |
| `--skip-full-count` | off | lewati penghitungan seluruh baris mentah |
| `--reuse-processed` | off | pakai Parquet hasil run sebelumnya (hanya ulang model & grafik; tidak di Windows tanpa winutils) |

### Uji cepat tanpa dataset asli
```bash
python tests/make_sample_data.py data/sample
python run_pipeline.py --data-dir data/sample --start 2017-03-01 --fast --driver-memory 2g
```
Data sintetis **hanya** untuk memastikan kode berjalan. Jangan gunakan hasilnya di laporan.

## Output

| Lokasi | Isi |
|---|---|
| `outputs/metrics.json` | RMSLE, NWRMSLE, MAE, RMSE, WAPE, R², waktu latih tiap model |
| `outputs/feature_importance.json` | kepentingan fitur |
| `outputs/stats.json` | statistik data (jumlah baris, toko, provinsi, dll.) |
| `outputs/forecast_top_items.csv` | prediksi vs aktual harian 3 kategori produk terlaris (data uji) |
| `outputs/best_model/` | model Spark ML terbaik (`PipelineModel.load`; tidak di Windows tanpa winutils) |
| `report/figures/*.png` | 13 grafik untuk laporan |
| `report/results_values.tex` | angka hasil dalam bentuk makro LaTeX |

## Laporan LaTeX
Laporan ada di `report/` dan mengikuti template Telkom University (`main.tex` + satu berkas per bab,
`References.bib`, gambar dari `report/figures/`). Kompilasi dengan pdfLaTeX + BibTeX, misalnya di Overleaf:
*New Project → Upload Project* → unggah `laporan_overleaf.zip` (di folder induk proyek), lalu *Recompile*.
Identitas penulis diisi di bagian `IDENTITAS` pada `main.tex`.

## Metodologi singkat
- **Cleaning:** hapus duplikat/null, penjualan negatif → 0, `onpromotion` kosong → 0,
  harga minyak di-*forward/backward fill*, libur yang dipindahkan dan *Work Day* dibuang.
- **Integrasi:** penjualan di-*broadcast join* dengan toko, minyak, libur nasional/provinsi/kota, dan
  jumlah transaksi toko 14 hari sebelumnya.
- **Transformasi:** target `log1p(sales)`. Kategori diubah dengan `StringIndexer` (+ `OneHotEncoder`
  dan `StandardScaler` untuk regresi linear).
- **Anti-leakage:** semua fitur lag/rolling/transaksi hanya memakai data ≥ 14 hari sebelumnya (sama dengan horizon).
  Rata-rata toko–kategori dihitung dari periode latih saja. Validasi memakai split berbasis waktu.
- **Metrik utama:** RMSLE (metrik resmi kompetisi) dan NWRMSLE (bobot 1,25 untuk kategori *perishable*).

## Lisensi data
Data milik Corporación Favorita dan disediakan melalui Kaggle untuk keperluan non-komersial sesuai aturan kompetisi.
Data tidak disertakan di repositori ini.
