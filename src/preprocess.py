"""Tahap 2 - Preprocessing: cleaning, integrasi 5 tabel, dan transformasi."""
from datetime import date, timedelta

from pyspark.sql import functions as F, Window

# Kategori yang di dataset Favorita asli ditandai perishable (mudah rusak).
# Dipakai untuk bobot evaluasi NWRMSLE (bobot 1,25) seperti kompetisi Favorita.
PERISHABLE_FAMILIES = ["BREAD/BAKERY", "DAIRY", "DELI", "EGGS", "MEATS", "POULTRY",
                       "PRODUCE", "SEAFOOD"]


def clean_sales(train, stats: dict):
    """Cleaning tabel penjualan harian (toko x kategori produk)."""
    n0 = train.count()
    df = train.dropna(subset=["date", "store_nbr", "family", "sales"])
    df = df.dropDuplicates(["date", "store_nbr", "family"])

    # Semua hitungan diambil dalam SATU kali baca (satu job Spark), bukan satu job per angka
    r = df.agg(F.count("*").alias("n"), F.min("date").alias("first"),
               F.sum((F.col("sales") < 0).cast("int")).alias("neg"),
               F.sum(F.col("onpromotion").isNull().cast("int")).alias("promo"),
               F.sum((F.col("sales") <= 0).cast("int")).alias("zero")).first()
    stats["loaded_rows"], stats["dropped_null_dup_rows"] = n0, n0 - r["n"]
    stats["negative_sales_rows"], stats["null_promo_rows"] = r["neg"], r["promo"]
    stats["zero_sales_rows"], stats["first_date"] = r["zero"], str(r["first"])

    # Penjualan negatif (koreksi/retur) bukan permintaan -> dipotong ke 0
    df = df.withColumn("unit_sales", F.greatest(F.col("sales"), F.lit(0.0))).drop("sales", "id")
    # onpromotion = jumlah produk dalam kategori yang sedang dipromosikan; kosong -> 0
    return df.fillna(0, subset=["onpromotion"])


def clean_oil(oil, start, end):
    """Harga minyak hanya ada di hari kerja dan ada nilai kosong -> forward/backward fill
    di atas kalender lengkap."""
    spark = oil.sparkSession
    cal = spark.sql(
        f"SELECT explode(sequence(to_date('{start}'), to_date('{end}'), interval 1 day)) AS date"
    )
    o = cal.join(oil.select("date", F.col("dcoilwtico").cast("double").alias("oil")), "date", "left")
    w_ff = Window.orderBy("date").rowsBetween(Window.unboundedPreceding, 0)
    w_bf = Window.orderBy("date").rowsBetween(0, Window.unboundedFollowing)
    o = o.withColumn("oil", F.last("oil", ignorenulls=True).over(w_ff))
    o = o.withColumn("oil", F.first("oil", ignorenulls=True).over(w_bf))
    return o


def oil_feature(oil, cfg):
    """Harga minyak hari ini belum diketahui saat meramal 14 hari ke depan, jadi yang dipakai adalah
    harga `horizon` hari sebelumnya (nilai tanggal t-14 dipasang pada baris tanggal t)."""
    start = (date.fromisoformat(cfg.load_start) - timedelta(days=cfg.test_days)).isoformat()
    return (clean_oil(oil, start, cfg.end_date)
            .withColumn("date", F.date_add("date", cfg.test_days))
            .select("date", F.col("oil").alias("oil_lag_14")))


def holiday_flags(holidays):
    """Libur dipisah sesuai cakupan (nasional / regional=provinsi / lokal=kota).
    Libur yang dipindahkan (transferred=True) tidak dirayakan pada tanggal tsb;
    'Work Day' adalah hari kerja pengganti sehingga dikecualikan."""
    h = holidays.filter((F.col("transferred").cast("string") != "true")
                        & (F.col("type") != "Work Day"))
    # type 'Event' (gempa Manabí 2016, Piala Dunia, Black Friday, Cyber Monday, Hari Ibu) bukan
    # hari libur -> dijadikan fitur tersendiri agar tidak mencemari penanda libur.
    ev = (h.filter(F.col("type") == "Event").select("date").distinct()
          .withColumn("is_event", F.lit(1)))
    h = h.filter(F.col("type") != "Event")
    nat = (h.filter(F.col("locale") == "National").select("date").distinct()
           .withColumn("is_holiday_national", F.lit(1)))
    reg = (h.filter(F.col("locale") == "Regional")
           .select("date", F.col("locale_name").alias("state")).distinct()
           .withColumn("is_holiday_regional", F.lit(1)))
    loc = (h.filter(F.col("locale") == "Local")
           .select("date", F.col("locale_name").alias("city")).distinct()
           .withColumn("is_holiday_local", F.lit(1)))
    return nat, reg, loc, ev


def transaction_features(transactions, horizon: int):
    """Jumlah transaksi (struk) per toko hanya diketahui untuk masa lalu, jadi yang dipakai
    adalah nilai >= `horizon` hari sebelumnya: transaksi pada t-14 dan rata-rata t-27..t-14."""
    t = transactions.select("store_nbr", "date", F.col("transactions").cast("double").alias("tr"))
    t = t.withColumn("day_idx", F.datediff("date", F.lit("2000-01-01")))
    w = Window.partitionBy("store_nbr").orderBy("day_idx")
    t = (t.withColumn("trans_roll_14", F.avg("tr").over(w.rangeBetween(-13, 0)))
          .withColumn("date", F.date_add("date", horizon))      # geser ke tanggal pemakaian
          .select("store_nbr", "date", F.col("tr").alias("trans_lag_14"), "trans_roll_14"))
    return t


def integrate(t: dict, cfg, stats: dict):
    sales = clean_sales(t["train"], stats)

    stores = t["stores"].withColumnRenamed("type", "store_type")
    oil = oil_feature(t["oil"], cfg)
    nat, reg, loc, ev = holiday_flags(t["holidays"])
    trans = transaction_features(t["transactions"], cfg.test_days)

    # Semua tabel dimensi kecil -> broadcast join (tanpa shuffle tabel penjualan)
    df = (sales.join(F.broadcast(stores), "store_nbr", "left")
               .join(F.broadcast(oil), "date", "left")
               .join(F.broadcast(nat), "date", "left")
               .join(F.broadcast(reg), ["date", "state"], "left")
               .join(F.broadcast(loc), ["date", "city"], "left")
               .join(F.broadcast(ev), "date", "left")
               .join(F.broadcast(trans), ["store_nbr", "date"], "left"))
    df = df.fillna(0, subset=["is_holiday_national", "is_holiday_regional", "is_holiday_local",
                              "is_event"])
    df = df.fillna(0.0, subset=["trans_lag_14", "trans_roll_14"])
    df = df.withColumn("is_holiday", F.greatest("is_holiday_national", "is_holiday_regional",
                                                "is_holiday_local"))
    df = df.withColumn("perishable", F.col("family").isin(PERISHABLE_FAMILIES).cast("int"))

    # Transformasi target: log1p mengatasi distribusi penjualan yang sangat miring (skewed)
    df = df.withColumn("y", F.log1p("unit_sales"))
    # Bobot pelatihan & evaluasi: kategori perishable diberi bobot 1.25
    df = df.withColumn("weight", F.when(F.col("perishable") == 1, 1.25).otherwise(1.0))
    return df
