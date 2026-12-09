"""Tahap 3 - Feature engineering (kalender, lag, rolling) dengan Spark."""
from pyspark.sql import functions as F, Window

# Satu deret waktu = satu toko x satu kategori produk
KEYS = ["store_nbr", "family"]

NUMERIC_FEATURES = [
    "onpromotion", "oil", "is_holiday_national", "is_holiday_regional", "is_holiday_local", "is_event",
    "dow", "dom", "month", "weekofyear", "is_weekend", "is_payday", "perishable",
    "lag_14", "lag_21", "lag_28", "roll_mean_14", "roll_mean_28", "roll_promo_14",
    "trans_lag_14", "trans_roll_14", "store_item_mean", "cluster",
]
CATEGORICAL_FEATURES = ["family", "store_type", "city", "state"]


def add_features(df, cfg, stats: dict):
    df = (df.withColumn("dow", F.dayofweek("date"))                 # 1=Minggu..7=Sabtu
            .withColumn("dom", F.dayofmonth("date"))
            .withColumn("month", F.month("date"))
            .withColumn("weekofyear", F.weekofyear("date"))
            .withColumn("is_weekend", F.col("dow").isin(1, 7).cast("int"))
            # Gaji sektor publik Ekuador dibayar tanggal 15 dan akhir bulan
            .withColumn("is_payday", ((F.col("dom") == 15)
                                      | (F.col("date") == F.last_day("date"))).cast("int"))
            .withColumn("day_idx", F.datediff("date", F.lit(cfg.load_start))))

    # Semua fitur lag & rolling memakai SATU window (partisi toko-kategori, urut hari) sehingga
    # Spark cukup sekali shuffle + sort, bukan self-join berulang (hemat memori).
    w = Window.partitionBy(*KEYS).orderBy("day_idx")

    # Lag berbasis tanggal (rangeBetween pada day_idx, bukan baris) supaya hari yang tidak
    # tercatat (mis. toko tutup 25 Desember) tidak menggeser lag.
    for k in cfg.lags:
        df = df.withColumn(f"lag_{k}", F.sum("y").over(w.rangeBetween(-k, -k)))
    df = df.fillna(0.0, subset=[f"lag_{k}" for k in cfg.lags])

    # Rolling mean hanya memakai data >= 14 hari sebelumnya agar tidak bocor
    # (horizon uji = 14 hari, jadi informasi yang lebih baru belum tersedia saat meramal).
    df = (df.withColumn("roll_mean_14", F.sum("y").over(w.rangeBetween(-27, -14)) / 14.0)
            .withColumn("roll_mean_28", F.sum("y").over(w.rangeBetween(-41, -14)) / 28.0)
            .withColumn("roll_promo_14", F.sum("onpromotion").over(w.rangeBetween(-27, -14)) / 14.0))
    df = df.fillna(0.0, subset=["roll_mean_14", "roll_mean_28", "roll_promo_14"])

    # Rata-rata historis toko-kategori dihitung HANYA dari periode latih (hindari leakage)
    hist = (df.filter(F.col("date") < F.lit(cfg.test_start))
              .groupBy(*KEYS).agg(F.avg("y").alias("store_item_mean")))
    df = df.join(hist, KEYS, "left").fillna(0.0, subset=["store_item_mean"])

    # Buang baris histori (hanya dipakai untuk membentuk lag)
    df = df.filter(F.col("date") >= F.lit(cfg.start_date))
    df = df.fillna({"store_type": "UNKNOWN", "city": "UNKNOWN", "state": "UNKNOWN", "cluster": 0})
    return df
