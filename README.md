# Prediksi Permintaan Pasar Multi-Wilayah dengan Apache Spark

Tugas Besar **Artificial Intelligence dan Big Data** — Studi Kasus 2: *Prediksi Permintaan Pasar*.

| Anggota | NIM |
|---|---|
| Daniandra Prayudisty Ilham | 103012300052 |
| Raja Hanif Shirvani | 103012300315 |

Proyek ini memprediksi penjualan harian **per toko, per kategori produk** untuk 14 hari ke depan menggunakan
dataset [Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
dari jaringan supermarket Corporación Favorita, Ekuador: ±3 juta baris transaksi harian (2013–2017),
54 toko di 22 kota / 16 provinsi, 33 kategori produk, ditambah 4 tabel pendukung (toko, harga minyak, hari libur,
jumlah transaksi). Seluruh pemrosesan data dan pelatihan model dijalankan dengan
**Apache Spark (PySpark + Spark MLlib)**.

## Hasil utama

Diuji sekali pada 2-15 Agustus 2017. Pengaturan model dipilih pada data validasi (19 Juli - 1 Agustus).

| Model | RMSLE | WAPE |
|---|---|---|
| Pembanding terkuat (rata-rata hari yang sama, 14/21/28 hari lalu) | 0,5531 | 17,0% |
| Linear Regression | 0,5385 | 21,1% |
| Random Forest | 0,4398 | 16,5% |
| **Gradient-Boosted Trees** | **0,4166** | **16,5%** |

RMSLE 24,7% lebih baik daripada pembanding terkuat dan unggul pada 5 dari 5 periode uji ulang. Dalam satuan
unit keunggulannya kecil, terutama karena kesalahan besar pada perlengkapan sekolah saat awal tahun ajaran.

## Ringkasan pipeline

```
CSV Kaggle ──► Ingest (Spark, skema eksplisit, hitung seluruh baris, filter periode)
          ──► Preprocessing (cleaning, broadcast join 5 tabel, libur per wilayah, harga minyak &
                             transaksi toko 14 hari sebelumnya, log1p)
          ──► Fitur (kalender, lag 14/21/28 & rata-rata bergerak via window function) ──► Parquet
          ──► Model Spark MLlib (3 pembanding, Linear Regression, Random Forest, Gradient-Boosted Trees;
                                  pengaturan dipilih pada data validasi)
          ──► Visualisasi Matplotlib + angka otomatis untuk laporan LaTeX
```

## Struktur repositori

```
├── run_pipeline.py          # titik masuk: menjalankan seluruh tahap
├── notebook_pipeline.ipynb  # seluruh tahap dalam satu notebook; sumber semua angka laporan
├── 01_ ... 04_*.ipynb       # tahap yang sama, dipecah per notebook
├── 05_uji_ulang_dan_kinerja_spark.ipynb  # uji ulang 5 periode, Spark vs pandas, uji core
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
├── scripts/experiments.py           # percobaan tambahan untuk notebook 05
├── tools/winfs/                     # pengganti winutils.exe (dikompilasi otomatis di Windows)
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
2. **`winutils.exe` tidak diperlukan.** Biasanya Spark di Windows memerlukannya untuk menulis berkas. Proyek ini
   mengompilasi kelas kecil `tools/winfs/NoPermLocalFileSystem.java` secara otomatis (perlu JDK, bukan hanya JRE),
   sehingga Parquet dan model tetap tersimpan. Tanpa `javac`, data fitur disimpan sebagai *checkpoint* lokal Spark.
   Windows 11 juga dapat menaruh proses latar belakang dalam mode hemat daya sehingga Spark jauh lebih lambat;
   `src/spark_session.py` mematikannya untuk proses Spark. Tetap colokkan charger saat menjalankan.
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
| `--start`, `--end` | `2013-01-01`, `2017-08-15` | periode analisis; default = seluruh data (±3 jt baris, ±22 menit termasuk pencarian pengaturan model) |
| `--test-days` | `14` | horizon peramalan / panjang data uji |
| `--sample` | `1.0` | fraksi data latih; turunkan bila RAM terbatas |
| `--fast` | off | model lebih kecil, tanpa pencarian pengaturan (uji cepat) |
| `--no-tune` | off | pakai pengaturan bawaan, lewati pencarian pada data validasi |
| `--driver-memory` | `4g` | memori driver Spark |
| `--cores` | `4` | jumlah core Spark; naikkan bersama `--driver-memory` (±1 GB per core untuk model pohon) |
| `--skip-full-count` | off | lewati penghitungan seluruh baris mentah |
| `--reuse-processed` | off | pakai Parquet hasil run sebelumnya (hanya ulang model & grafik) |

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
| `outputs/validation.json` | hasil semua pengaturan model pada data validasi |
| `outputs/feature_importance.json`, `permutation_importance.json` | kepentingan fitur (bawaan Spark dan permutasi) |
| `outputs/backtest.json`, `segments.json`, `spark_*.json`, `spark_plan.txt` | hasil percobaan tambahan |
| `outputs/stats.json` | statistik data (jumlah baris, toko, provinsi, dll.) |
| `outputs/forecast_top_items.csv` | prediksi vs aktual harian 3 kategori produk terlaris (data uji) |
| `outputs/best_model/` | model Spark ML terbaik (`PipelineModel.load`) |
| `report/figures/*.png` | 13 grafik untuk laporan |
| `report/results_values.tex` | angka hasil dalam bentuk makro LaTeX |

## Laporan LaTeX
Laporan ada di `report/` dan mengikuti template Telkom University (`main.tex` + satu berkas per bab,
`References.bib`, gambar dari `report/figures/`). Kompilasi dengan pdfLaTeX + BibTeX, misalnya di Overleaf:
*New Project → Upload Project* → unggah isi folder `report/`, lalu *Recompile*.

## Metodologi singkat
- **Cleaning:** hapus duplikat/null, penjualan negatif → 0, `onpromotion` kosong → 0,
  harga minyak di-*forward/backward fill*, libur yang dipindahkan dan *Work Day* dibuang.
- **Integrasi:** penjualan di-*broadcast join* dengan toko, minyak, libur nasional/provinsi/kota, dan
  jumlah transaksi toko 14 hari sebelumnya.
- **Baris yang tidak dilatih:** hari toko tutup atau belum buka (nolnya bukan permintaan) dan baris tanpa riwayat penjualan.
- **Transformasi:** target `log1p(sales)`. Kategori diubah dengan `StringIndexer` (+ `OneHotEncoder`
  dan `StandardScaler` untuk regresi linear).
- **Anti-leakage:** penjualan, transaksi, dan harga minyak hanya memakai data ≥ 14 hari sebelumnya (sama dengan horizon).
  Rata-rata jangka panjang bersifat kumulatif. Data dibagi latih → validasi → uji berdasarkan waktu.
- **Metrik utama:** RMSLE (metrik resmi kompetisi) dan NWRMSLE (bobot 1,25 untuk kategori *perishable*).

## Lisensi data
Data milik Corporación Favorita dan disediakan melalui Kaggle untuk keperluan non-komersial sesuai aturan kompetisi.
Data tidak disertakan di repositori ini.
