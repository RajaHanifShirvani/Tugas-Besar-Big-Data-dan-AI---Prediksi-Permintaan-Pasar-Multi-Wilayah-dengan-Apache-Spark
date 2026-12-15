"""Tahap 3 - Feature engineering (kalender, lag, rolling) dengan Spark."""
from pyspark.sql import functions as F, Window

# Satu deret waktu = satu toko x satu kategori produk
KEYS = ["store_nbr", "family"]

NUMERIC_FEATURES = [
    "onpromotion", "oil_lag_14", "is_holiday_national", "is_holiday_regional", "is_holiday_local", "is_event",
    "dow", "dom", "month", "weekofyear", "is_weekend", "is_payday", "perishable",
    "lag_14", "lag_21", "lag_28", "roll_mean_14", "roll_mean_28", "roll_promo_14",
    "trans_lag_14", "trans_roll_14", "store_item_mean", "cluster",
]
CATEGORICAL_FEATURES = ["family", "store_type", "city", "state"]


# Jendela histori terpanjang berakhir 41 hari sebelumnya -> 41 hari pertama data tidak punya histori penuh
MAX_HISTORY = 41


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

    # Toko dianggap buka bila total penjualan semua kategorinya > 0. Nol pada hari toko tutup
    # (mis. 1 Januari) atau sebelum toko dibuka adalah nol STRUKTURAL, bukan permintaan nol.
    # Hanya dipakai untuk menyaring data latih & menghitung rata-rata, tidak menjadi fitur.
    store_day = (df.groupBy("store_nbr", "date")
                   .agg((F.sum("unit_sales") > 0).cast("int").alias("store_open")))
    df = df.join(F.broadcast(store_day), ["store_nbr", "date"], "left")
    y_open = F.when(F.col("store_open") == 1, F.col("y"))          # null bila toko tutup

    # Semua fitur lag & rolling memakai SATU window (partisi toko-kategori, urut hari) sehingga
    # Spark cukup sekali shuffle + sort, bukan self-join berulang (hemat memori).
    w = Window.partitionBy(*KEYS).orderBy("day_idx")

    # Anti-leakage: semua jendela berakhir >= 14 hari sebelumnya (sama dengan horizon), dan
    # rata-rata jangka panjang bersifat kumulatif sehingga tidak ada baris yang melihat targetnya.
    df = (df.withColumn("roll_mean_14", F.avg(y_open).over(w.rangeBetween(-27, -14)))
            .withColumn("roll_mean_28", F.avg(y_open).over(w.rangeBetween(-41, -14)))
            .withColumn("store_item_mean",
                        F.avg(y_open).over(w.rangeBetween(Window.unboundedPreceding, -14)))
            .withColumn("roll_promo_14", F.avg("onpromotion").over(w.rangeBetween(-27, -14))))

    # Lag berbasis tanggal (rangeBetween pada day_idx, bukan baris). Bila toko tutup pada hari itu
    # (25 Desember, 1 Januari), dipakai rata-rata 4 minggu, bukan 0, agar tidak terbaca "tidak laku".
    for k in cfg.lags:
        df = df.withColumn(f"lag_{k}", F.coalesce(F.sum(y_open).over(w.rangeBetween(-k, -k)),
                                                  F.col("roll_mean_28")))

    # Baris layak latih: toko buka, dan histori tersedia (bukan 41 hari pertama data,
    # bukan hari-hari awal setelah toko baru dibuka).
    first = F.date_add(F.lit(stats["first_date"]).cast("date"), MAX_HISTORY)
    df = (df.withColumn("has_history", ((F.col("date") >= first)
                                        & F.col("roll_mean_14").isNotNull()).cast("int"))
            .withColumn("train_ok", F.col("store_open") * F.col("has_history")))
    df = df.fillna(0.0, subset=["roll_mean_14", "roll_mean_28", "store_item_mean", "roll_promo_14"]
                   + [f"lag_{k}" for k in cfg.lags])

    # Buang baris histori (hanya dipakai untuk membentuk lag)
    df = df.filter(F.col("date") >= F.lit(cfg.start_date))
    df = df.fillna({"store_type": "UNKNOWN", "city": "UNKNOWN", "state": "UNKNOWN", "cluster": 0})
    return df


def training_row_stats(df, stats: dict):
    """Mencatat asal baris nol dan jumlah baris yang tidak dipakai melatih model."""
    r = df.agg(
        F.sum(F.when((F.col("unit_sales") == 0) & (F.col("store_open") == 0), 1).otherwise(0)).alias("zs"),
        F.sum(F.when((F.col("unit_sales") == 0) & (F.col("store_open") == 1), 1).otherwise(0)).alias("zd"),
        F.sum(F.when((F.col("store_open") == 1) & (F.col("has_history") == 0), 1).otherwise(0)).alias("nh"),
    ).first()
    stats["zero_structural_rows"], stats["zero_demand_rows"] = int(r["zs"]), int(r["zd"])
    stats["no_history_rows"] = int(r["nh"])
