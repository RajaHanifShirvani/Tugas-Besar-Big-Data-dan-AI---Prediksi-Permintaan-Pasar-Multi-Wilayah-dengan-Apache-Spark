# Tutorial Menjalankan Proyek (Windows)

Panduan langkah demi langkah menjalankan pipeline prediksi permintaan pasar dengan Apache Spark
di laptop Windows. Sudah diuji di Windows 11, RAM 12 GB, Python 3.10, Java 22.

## 1. Prasyarat (sekali saja)

| Perangkat | Cek di PowerShell | Jika belum ada |
|---|---|---|
| Python 3.9–3.12 | `python --version` | https://www.python.org/downloads/ (centang *Add to PATH*) |
| Java JDK 17/21/22 | `java -version` | https://adoptium.net/ (Temurin JDK 17/21) |

Spark berjalan di atas Java, jadi Java wajib ada. Hadoop/winutils **tidak** perlu diinstal.

## 2. Siapkan virtualenv (sekali saja)

> **Penting:** folder virtualenv **tidak boleh mengandung spasi**. Spark di Windows gagal bila path
> instalasinya berspasi, misalnya `D:\project\TUGAS AKHIR ...` (gejala:
> `'AKHIR' is not recognized as an internal or external command`).
> Karena itu virtualenv dibuat di `D:\venvs\favorita`, bukan di dalam folder proyek.

Buka PowerShell, lalu:

```powershell
cd "D:\project\TUGAS AKHIR BIG DATA DAN AI\favorita-demand-forecasting"
python -m venv D:\venvs\favorita
D:\venvs\favorita\Scripts\python -m pip install -r requirements.txt
```

Instalasi PySpark (~300 MB) bisa memakan waktu 5–15 menit.

## 3. Siapkan dataset

1. Buka https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
2. Login, klik **Join Competition** → **I Understand and Accept**, lalu **Download All**.
3. Ekstrak zip, lalu salin 5 file berikut ke folder `data\raw\` di dalam proyek:
   `train.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`
   (`test.csv` dan `sample_submission.csv` tidak dipakai).

## 4. Jalankan pipeline

```powershell
cd "D:\project\TUGAS AKHIR BIG DATA DAN AI\favorita-demand-forecasting"
D:\venvs\favorita\Scripts\python run_pipeline.py --data-dir data/raw
```

Selama berjalan, log menampilkan tahap-tahap berikut:

```
[pipeline] memproses 2012-11-20 s.d. 2017-08-15     <- ingest + filter periode (+42 hari histori)
[pipeline] preprocessing selesai dalam ... detik    <- cleaning, join 5 tabel, fitur, simpan Parquet
[tune] Random Forest (pohon 50, kedalaman 10): ...  <- mencoba pengaturan pada data validasi (terlama)
[train] train=... test=...                          <- latih ulang dengan pengaturan terpilih
[train] Gradient-Boosted Trees: RMSLE ... WAPE ...  <- hasil pada data uji
[train] model terbaik disimpan ke outputs/best_model
[report] nilai hasil ditulis ke report\results_values.tex
[pipeline] selesai dalam ... menit
```

Peringatan `WARN ... winutils.exe` **normal**; proyek ini memakai pengganti buatan sendiri (`tools/winfs`)
sehingga Parquet dan model tetap tersimpan.

### Variasi perintah

| Tujuan | Perintah tambahan |
|---|---|
| Periode lebih pendek / lebih cepat (default = seluruh data 2013–2017, ±22 menit) | `--start 2016-01-01` |
| Laptop terasa berat / RAM kecil | `--sample 0.5` (pakai 50% data latih) |
| Model lebih kecil & cepat (untuk demo) | `--fast` |
| Lewati pencarian pengaturan model (±8 menit) | `--no-tune` |
| Memori Spark lebih besar (RAM ≥ 16 GB) | `--driver-memory 8g --cores 8` |
| Uji cepat tanpa dataset asli (±5 menit) | lihat langkah 6 |

Contoh: `D:\venvs\favorita\Scripts\python run_pipeline.py --data-dir data/raw --start 2016-01-01 --sample 0.5`

### Alternatif: satu perintah

Skrip `run_windows.ps1` membuat virtualenv (di `C:\venvs\favorita`) bila belum ada, memeriksa dataset, lalu
menjalankan pipeline sambil menyimpan log ke `outputs_log.txt`:

```powershell
powershell -ExecutionPolicy Bypass -File run_windows.ps1
```

Parameter: `-Start 2016-01-01`, `-Sample 0.5`, `-Memory 6g`, `-Fast`, `-Test` (uji data sintetis),
`-VenvDir D:\venvs\favorita` (pakai virtualenv yang sudah ada).

### Alternatif: Jupyter Notebook di Antigravity (disarankan untuk presentasi)

`notebook_pipeline.ipynb` menjalankan tahap yang sama langkah demi langkah dan menampilkan hasil tiap
tahap (skema data, statistik cleaning, contoh fitur, 13 grafik, tabel metrik) langsung di dalam notebook.

1. **Daftarkan kernel** (sekali saja; di laptop ini sudah dilakukan):
   ```powershell
   D:\venvs\favorita\Scripts\python -m pip install ipykernel
   D:\venvs\favorita\Scripts\python -m ipykernel install --user --name favorita-spark --display-name "Python (favorita-spark)"
   ```
2. Di Antigravity: **File → Open Folder** → pilih folder `favorita-demand-forecasting`.
3. Pasang ekstensi **Jupyter** dan **Python** bila belum ada (panel *Extensions*, `Ctrl+Shift+X`).
4. Buka `notebook_pipeline.ipynb` → klik **Select Kernel** (kanan atas) → *Jupyter Kernel…* →
   **Python (favorita-spark)**. Jika tidak muncul: *Python Environments…* → *Enter interpreter path* →
   `D:\venvs\favorita\Scripts\python.exe`.
5. Klik **Run All**. Total ±22 menit; mencoba pengaturan model pada data validasi paling lama (±15 menit).

**Untuk demo video**, jalankan `01`, `02`, lalu `04` (total ±1 menit). Notebook `04` membaca hasil yang sudah
tersimpan, jadi model tidak perlu dilatih ulang. Percobaan Spark vs pandas ada di notebook `05`.

> Jangan memilih kernel Python lain (mis. Python 3.10 bawaan): PySpark tidak terpasang di sana, dan
> kernel yang terpasang di folder berspasi akan gagal menjalankan Spark. Sel pertama notebook mengecek hal ini.

## 5. Lihat hasil

| Lokasi | Isi |
|---|---|
| `report\figures\*.png` | 13 grafik (tren penjualan, per provinsi, per kategori, promosi, heatmap, perbandingan model, aktual vs prediksi, galat per provinsi/kategori, prediksi per kategori, feature importance) |
| `outputs\metrics.json` | RMSLE, NWRMSLE, MAE, RMSE, WAPE, R² dan waktu latih tiap model |
| `outputs\stats.json` | statistik data (jumlah baris, toko, provinsi, dll.) |
| `outputs\forecast_top_items.csv` | prediksi vs aktual harian 3 kategori terlaris |
| `outputs\feature_importance.json` | fitur paling berpengaruh |
| `report\results_values.tex` | semua angka di atas sebagai makro LaTeX untuk laporan |
| `outputs_log.txt` | log eksekusi (jika memakai `run_windows.ps1`) |

## 6. Uji cepat (tanpa dataset asli)

Untuk memastikan instalasi benar, atau untuk demo singkat:

```powershell
D:\venvs\favorita\Scripts\python tests\make_sample_data.py data\sample
D:\venvs\favorita\Scripts\python run_pipeline.py --data-dir data/sample --start 2017-03-01 --fast --driver-memory 2g
```

Hasil uji cepat **bukan** hasil penelitian. Jangan dipakai di laporan; jalankan ulang langkah 4 sesudahnya.

## 7. Masalah umum

| Gejala | Penyebab & solusi |
|---|---|
| `'AKHIR' is not recognized as an internal or external command` | virtualenv berada di path berspasi → buat ulang di `D:\venvs\favorita` (langkah 2) |
| `Java gateway process exited` / `java not found` | Java belum terinstal atau belum ada di PATH → instal JDK, buka ulang PowerShell |
| `Unable to establish loopback connection` | sudah ditangani otomatis oleh `src/spark_session.py`; jika masih muncul, set `SPARK_SHORT_TMP=C:\tmp` |
| Spark tiba-tiba sangat lambat | colokkan charger dan tutup aplikasi berat. Mode hemat daya Windows sudah dimatikan otomatis untuk Spark |
| `OutOfMemoryError` / laptop sangat lambat | tutup aplikasi lain, kurangi core (`--cores 2`), pakai `--sample 0.5` atau `--fast`, atau perpendek periode `--start 2017-01-01` |
| `FileNotFoundException ... train.csv` | file dataset belum ada di `data\raw\` (langkah 3) |
| `Could not open requirements file` | PowerShell tidak berada di folder proyek → jalankan `cd` ke `favorita-demand-forecasting` dulu |
| Notebook: `ModuleNotFoundError: pyspark` / `src` | kernel salah → pilih **Python (favorita-spark)**; buka *folder* proyek, bukan file notebook saja |
| `BindException: Cannot assign requested address ... 'sparkDriver'` | IP laptop berubah (ganti WiFi). Sudah ditangani (Spark diikat ke `127.0.0.1`); jika masih muncul, **Restart** kernel notebook lalu jalankan ulang |
| Notebook: kernel tidak muncul di daftar | jalankan perintah `ipykernel install` di atas, lalu *Developer: Reload Window* di Antigravity |
