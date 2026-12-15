"""Tahap 1 - Ingest: membaca CSV mentah "Store Sales" dengan Spark dan memfilter periode analisis."""
import os
import time

from pyspark.sql import functions as F, types as T

# train.csv: id,date,store_nbr,family,sales,onpromotion
TRAIN_SCHEMA = T.StructType([
    T.StructField("id", T.LongType()),
    T.StructField("date", T.DateType()),
    T.StructField("store_nbr", T.IntegerType()),
    T.StructField("family", T.StringType()),
    T.StructField("sales", T.DoubleType()),
    T.StructField("onpromotion", T.IntegerType()),   # jumlah produk yang sedang dipromosikan
])


def _csv(spark, path, **kw):
    return spark.read.csv(path, header=True, inferSchema=True, **kw)


def load_raw(spark, cfg, stats: dict):
    d = cfg.data_dir
    train_all = spark.read.csv(os.path.join(d, "train.csv"), header=True,
                               schema=TRAIN_SCHEMA, dateFormat="yyyy-MM-dd")
    if cfg.count_full_raw:
        t0 = time.time()
        r = train_all.agg(F.count("*").alias("n"), F.min("date").alias("lo"),
                          F.max("date").alias("hi")).first()
        stats["raw_rows"], stats["raw_start"], stats["raw_end"] = r["n"], str(r["lo"]), str(r["hi"])
        stats["read_seconds"] = time.time() - t0

    # Ambil periode analisis + histori untuk fitur lag
    train = train_all.filter(F.col("date").between(F.lit(cfg.load_start), F.lit(cfg.end_date)))

    tables = {
        "train": train,
        "stores": _csv(spark, os.path.join(d, "stores.csv")),
        "holidays": _csv(spark, os.path.join(d, "holidays_events.csv"))
                    .withColumn("date", F.to_date("date")),
        "oil": _csv(spark, os.path.join(d, "oil.csv")).withColumn("date", F.to_date("date")),
        "transactions": _csv(spark, os.path.join(d, "transactions.csv"))
                        .withColumn("date", F.to_date("date")),
    }
    return tables
