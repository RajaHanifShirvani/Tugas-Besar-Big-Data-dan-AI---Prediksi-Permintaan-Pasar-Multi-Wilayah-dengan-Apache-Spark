"""Menjalankan seluruh pipeline: ingest -> preprocessing -> fitur -> model -> visualisasi -> nilai laporan.

Dataset: Kaggle "Store Sales - Time Series Forecasting" (Corporación Favorita, Ekuador).

Contoh:
    python run_pipeline.py --data-dir data/raw                       # seluruh data 2013-2017 (~3 jt baris)
    python run_pipeline.py --data-dir data/raw --start 2016-01-01    # periode lebih pendek, lebih cepat
    python run_pipeline.py --data-dir data/raw --sample 0.5 --fast   # untuk RAM terbatas
"""
import argparse
import json
import os
import time

from src.config import Config
from src.features import add_features, training_row_stats
from src.ingest import load_raw
from src.preprocess import integrate
from src.report_values import write_values
from pyspark import StorageLevel

from src.spark_session import can_write_files, get_spark
from src.train import train_and_evaluate
from src.visualize import eda, model_plots


def parse_args():
    p = argparse.ArgumentParser(description="Prediksi permintaan Store Sales (Favorita) dengan PySpark")
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--start", default=Config.start_date)
    p.add_argument("--end", default=Config.end_date)
    p.add_argument("--test-days", type=int, default=Config.test_days)
    p.add_argument("--sample", type=float, default=1.0, help="fraksi data latih (0-1]")
    p.add_argument("--fast", action="store_true", help="model lebih kecil & cepat")
    p.add_argument("--no-tune", action="store_true",
                   help="lewati pencarian pengaturan model pada data validasi")
    p.add_argument("--driver-memory", default=Config.driver_memory)
    p.add_argument("--cores", type=int, default=Config.cores,
                   help="jumlah core Spark (naikkan bersama --driver-memory)")
    p.add_argument("--skip-full-count", action="store_true",
                   help="lewati penghitungan total baris train.csv mentah")
    p.add_argument("--reuse-processed", action="store_true",
                   help="pakai parquet hasil preprocessing sebelumnya")
    return p.parse_args()


def main():
    a = parse_args()
    cfg = Config(data_dir=a.data_dir, start_date=a.start, end_date=a.end, test_days=a.test_days,
                 train_sample_fraction=a.sample, fast=a.fast, driver_memory=a.driver_memory, cores=a.cores,
                 count_full_raw=not a.skip_full_count, tune=not a.no_tune)
    for d in (cfg.work_dir, cfg.out_dir, cfg.fig_dir):
        os.makedirs(d, exist_ok=True)
    spark = get_spark(cfg)
    stats, t0 = {}, time.time()
    feat_path = os.path.join(cfg.work_dir, "features.parquet")
    stats_path = os.path.join(cfg.work_dir, "prep_stats.json")

    tables = load_raw(spark, cfg, stats)
    writable = can_write_files()
    if a.reuse_processed and os.path.exists(os.path.join(feat_path, "_SUCCESS")):
        print("[pipeline] memakai parquet yang sudah ada")
        with open(stats_path) as f:
            stats.update(json.load(f))
        df = spark.read.parquet(feat_path)   # kolumnar: hanya kolom yang dipakai yang dibaca
    else:
        print(f"[pipeline] memproses {cfg.load_start} s.d. {cfg.end_date}")
        df = add_features(integrate(tables, cfg, stats), cfg, stats)
        if writable:
            # Simpan ke Parquet (kolumnar, terkompresi) dan partisi per bulan
            df.write.mode("overwrite").partitionBy("month").parquet(feat_path)
            df = spark.read.parquet(feat_path)   # kolumnar: hanya kolom yang dipakai yang dibaca
        else:
            print("[pipeline] PERINGATAN: Windows tanpa HADOOP_HOME/winutils -> Parquet tidak "
                  "ditulis; data fitur disimpan sebagai checkpoint lokal Spark (memori + disk).")
            df = df.persist(StorageLevel.MEMORY_AND_DISK).localCheckpoint(eager=True)
        with open(stats_path, "w") as f:
            json.dump(stats, f, default=str)
    training_row_stats(df, stats)
    stats["prep_seconds"] = time.time() - t0
    print(f"[pipeline] preprocessing selesai dalam {time.time() - t0:.0f} detik")

    eda(df, tables["transactions"], cfg, stats)
    results, pred, imp = train_and_evaluate(df, cfg, stats)
    model_plots(results, pred, imp, cfg, stats)
    stats["total_seconds"] = time.time() - t0
    write_values(stats, results, cfg)
    print(f"[pipeline] selesai dalam {stats['total_seconds'] / 60:.1f} menit")
    spark.stop()


if __name__ == "__main__":
    main()
