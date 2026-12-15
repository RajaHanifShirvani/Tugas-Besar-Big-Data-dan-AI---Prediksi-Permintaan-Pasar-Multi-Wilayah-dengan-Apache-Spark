"""Konfigurasi global pipeline prediksi permintaan (dataset Kaggle "Store Sales - Time Series
Forecasting", jaringan supermarket Corporación Favorita, Ekuador)."""
from dataclasses import dataclass, field
from datetime import date, timedelta


@dataclass
class Config:
    # Lokasi data & output
    data_dir: str = "data/raw"            # berisi train.csv, stores.csv, oil.csv, dst.
    work_dir: str = "data/processed"      # parquet hasil preprocessing
    out_dir: str = "outputs"              # metrik, prediksi, model
    fig_dir: str = "report/figures"       # gambar untuk laporan LaTeX
    report_dir: str = "report"            # tempat results_values.tex ditulis

    # Rentang analisis. Default = seluruh data 2013-01-01 s.d. 2017-08-15 (~3 juta baris,
    # di laptop 12 GB RAM). Pakai mis. --start 2016-01-01 untuk run lebih cepat.
    start_date: str = "2013-01-01"
    end_date: str = "2017-08-15"
    history_days: int = 42                # histori tambahan untuk fitur lag (bila tersedia)
    test_days: int = 14                   # horizon peramalan = panjang data uji & validasi

    # Pelatihan
    train_sample_fraction: float = 1.0    # turunkan (mis. 0.5) bila RAM terbatas
    fast: bool = False                    # mode cepat: model lebih kecil, tanpa pencarian pengaturan
    tune: bool = True                     # pilih pengaturan model pada data validasi
    seed: int = 42
    count_full_raw: bool = True           # hitung total baris train.csv mentah

    # Spark
    driver_memory: str = "4g"
    # Jumlah core Spark. Setiap task pohon (RF/GBT) memakai memori sendiri, jadi terlalu banyak
    # core paralel di heap kecil memicu OutOfMemoryError. 4 core aman untuk heap 4 GB.
    cores: int = 4
    shuffle_partitions: int = 16

    lags: list = field(default_factory=lambda: [14, 21, 28])

    @property
    def load_start(self) -> str:
        d = date.fromisoformat(self.start_date) - timedelta(days=self.history_days)
        return d.isoformat()

    @property
    def val_start(self) -> str:
        """Awal data validasi: `test_days` hari tepat sebelum data uji."""
        d = date.fromisoformat(self.test_start) - timedelta(days=self.test_days)
        return d.isoformat()

    @property
    def test_start(self) -> str:
        d = date.fromisoformat(self.end_date) - timedelta(days=self.test_days - 1)
        return d.isoformat()
