"""Eksperimen pelengkap laporan. Jalankan SETELAH run_pipeline.py / notebook_pipeline.ipynb.

    python scripts/experiments.py backtest     # uji ulang model terbaik pada beberapa periode 14 hari
    python scripts/experiments.py kategori     # model vs pembanding menurut kelompok kategori (data uji)
    python scripts/experiments.py skala        # Spark vs pandas untuk data 1x, 2x, 5x, 10x
    python scripts/experiments.py core         # waktu Spark dengan 1, 2, dan 4 core
    python scripts/experiments.py rencana      # rencana eksekusi Spark (bukti broadcast join)
    python scripts/experiments.py permutasi    # kepentingan fitur (diacak di dalam kategori, 4 pengacakan) + rentang harga minyak
    python scripts/experiments.py grafik       # gambar ulang grafik dari hasil yang tersimpan

Hasil: outputs/backtest.json, outputs/permutation_importance.json, outputs/permutation_seeds.json,
outputs/oil_range.json, outputs/segments.json, outputs/spark_scale.json, outputs/spark_cores.json,
outputs/spark_plan.txt, report/figures/fig_spark_*.png
"""
import json
import os
import subprocess
import sys
import time
from datetime import date, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

MEM_LIMIT_GB = 4.0                 # batas memori yang sama untuk Spark (driver 4g) dan pandas
SCALES = [1, 2, 5, 10]
CORES = [1, 2, 4]
# Jendela validasi (19 Juli - 1 Agustus) sengaja tidak dipakai: pengaturan model dipilih di sana.
SEEDS = [1, 7, 123]               # pengacakan tambahan untuk uji kestabilan permutasi
ORIGINS = ["2017-05-24", "2017-06-07", "2017-06-21", "2017-07-05", "2017-08-02"]


def _load(name):
    with open(os.path.join("outputs", name), encoding="utf-8") as f:
        return json.load(f)


def _dump(name, obj):
    with open(os.path.join("outputs", name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ------------------------------------------------------------------ 1. backtest
def backtest():
    import statistics as st
    from pyspark.sql import functions as F
    from src.config import Config
    from src.spark_session import get_spark
    from src.train import BASELINES, _slim, evaluate, make_pipeline

    cfg, stats = Config(), _load("stats.json")
    best, strong = stats["best_model"], stats["strong_baseline"]
    spark = get_spark(cfg, "Backtest")
    df = spark.read.parquet("data/processed/features.parquet")
    rows = []
    for o in ORIGINS:
        end = (date.fromisoformat(o) + timedelta(days=cfg.test_days - 1)).isoformat()
        tr = _slim(df.filter((F.col("date") < F.lit(o)) & (F.col("train_ok") == 1))).cache()
        te = df.filter(F.col("date").between(F.lit(o), F.lit(end))).cache()
        t0 = time.time()
        model = make_pipeline(best, stats["best_params"][best], cfg.seed).fit(tr)
        secs = time.time() - t0
        a = evaluate(model.transform(te), best)
        b = evaluate(te.withColumn("prediction", BASELINES[strong]()), strong)
        rows.append({"start": o, "end": end, "train_rows": tr.count(), "seconds": secs, "model": a, "baseline": b})
        print(f"[backtest] {o} s.d. {end}: {best} RMSLE {a['rmsle']:.4f} WAPE {100 * a['wape']:.1f}% | "
              f"{strong} RMSLE {b['rmsle']:.4f} WAPE {100 * b['wape']:.1f}%", flush=True)
        tr.unpersist(); te.unpersist()
    out = {"windows": rows, "best_model": best, "strong_baseline": strong, "summary": {}}
    for k in ("model", "baseline"):
        for m in ("rmsle", "wape"):
            v = [r[k][m] for r in rows]
            out["summary"][f"{k}_{m}"] = {"mean": st.mean(v), "sd": st.stdev(v)}
    _dump("backtest.json", out)
    print("[backtest]", out["summary"])
    spark.stop()


def segments():
    """Di kelompok kategori mana model unggul? Memakai outputs/best_model pada data uji."""
    import numpy as np
    from pyspark.ml import PipelineModel
    from pyspark.sql import functions as F
    from src.config import Config
    from src.spark_session import get_spark
    from src.train import BASELINES

    cfg, stats = Config(), _load("stats.json")
    spark = get_spark(cfg, "Kategori")
    test = spark.read.parquet("data/processed/features.parquet").filter(F.col("date") >= F.lit(cfg.test_start))
    p = (PipelineModel.load("outputs/best_model").transform(test)
         .withColumn("model", F.greatest("prediction", F.lit(0.0)))
         .withColumn("baseline", BASELINES[stats["strong_baseline"]]())
         .select("date", "store_nbr", "family", "unit_sales", "y", "model", "baseline").toPandas())
    spark.stop()

    def score(q):
        r = {"rows": len(q)}
        for c in ("model", "baseline"):
            r[f"{c}_rmsle"] = float(np.sqrt(((q[c] - q["y"]) ** 2).mean()))
            r[f"{c}_wape"] = float((np.expm1(q[c]) - q["unit_sales"]).abs().sum() / q["unit_sales"].sum())
        return r

    rank = p.groupby("family")["unit_sales"].sum().rank(ascending=False)
    sekolah = "SCHOOL AND OFFICE SUPPLIES"
    out = {"Semua kategori": score(p), f"Tanpa {sekolah}": score(p[p["family"] != sekolah]),
           "5 kategori terbesar": score(p[p["family"].map(rank) <= 5]),
           "Kategori ke-6 s.d. 15": score(p[p["family"].map(rank).between(6, 15)]),
           "18 kategori terkecil": score(p[p["family"].map(rank) > 15])}
    err = (np.expm1(p["model"]) - p["unit_sales"]) ** 2
    out["andil_10_baris_terburuk"] = float(err.nlargest(10).sum() / err.sum())
    w = p.loc[err.idxmax()]
    out["baris_terburuk"] = {"tanggal": str(w["date"]), "toko": int(w["store_nbr"]), "kategori": w["family"],
                             "aktual": float(w["unit_sales"]), "prediksi": float(np.expm1(w["model"]))}
    _dump("segments.json", out)
    for k, v in out.items():
        print("[kategori]", k, v)


def permutation():
    """Menghitung ulang kepentingan fitur memakai outputs/best_model, tanpa melatih ulang."""
    from pyspark.ml import PipelineModel
    from pyspark.sql import functions as F
    from src.config import Config
    from src.spark_session import get_spark
    from src.train import evaluate, permutation_importance

    cfg, stats = Config(), _load("stats.json")
    saved = next(r for r in _load("metrics.json") if r["model"] == stats["best_model"])["rmsle"]
    spark = get_spark(cfg, "Permutasi")
    test = spark.read.parquet("data/processed/features.parquet").filter(F.col("date") >= F.lit(cfg.test_start))
    model = PipelineModel.load("outputs/best_model")
    base = evaluate(model.transform(test), stats["best_model"])["rmsle"]
    assert abs(base - saved) < 1e-6, f"Model tersimpan ({base}) tidak cocok dengan metrics.json ({saved})"
    out = permutation_importance(model, test, base, cfg.seed)
    _dump("permutation_importance.json", out)
    for f, v in out:
        print(f"[permutasi] {f:22s} {v:+.4f}")

    # Bukti untuk laporan 3.4.3: (1) urutan tetap sama dengan pengacakan lain,
    # (2) harga minyak (fitur oil_lag_14) hampir tidak berubah selama periode uji.
    seeds = {str(cfg.seed): out}
    for s in SEEDS:
        seeds[str(s)] = permutation_importance(model, test, base, s)
        print(f"[permutasi] seed {s}:", [(f, round(v, 3)) for f, v in seeds[str(s)][:3]], flush=True)
    _dump("permutation_seeds.json", seeds)
    df = spark.read.parquet("data/processed/features.parquet")
    r_uji = test.agg(F.min("oil_lag_14"), F.max("oil_lag_14")).first()
    r_all = df.agg(F.min("oil_lag_14"), F.max("oil_lag_14")).first()
    _dump("oil_range.json", {"uji": [r_uji[0], r_uji[1]], "seluruh_data": [r_all[0], r_all[1]]})
    print(f"[permutasi] harga minyak uji {r_uji[0]:.1f}-{r_uji[1]:.1f}, seluruh data {r_all[0]:.1f}-{r_all[1]:.1f}")
    spark.stop()


# ------------------------------------------------------------------ 2. Spark vs pandas
def _prepare_scaled(k):
    """train.csv diperbesar k kali: toko digandakan dengan nomor baru (toko + 1000 i)."""
    import pandas as pd
    d = os.path.join("data", "processed", "skala", f"k{k}")
    path = os.path.join(d, "train.csv")
    if not os.path.exists(path):
        os.makedirs(d, exist_ok=True)
        t = pd.read_csv("data/raw/train.csv")
        for i in range(k):
            t.assign(store_nbr=t["store_nbr"] + 1000 * i).to_csv(path, mode="w" if i == 0 else "a",
                                                                 header=i == 0, index=False)
    s = pd.read_csv("data/raw/stores.csv")
    pd.concat([s.assign(store_nbr=s["store_nbr"] + 1000 * i) for i in range(k)]).to_csv(
        os.path.join(d, "stores.csv"), index=False)
    return d


def _job_spark(d, cores):
    """Beban kerja yang sama dengan _job_pandas: baca CSV, gabung 2 tabel, ln(1+y), 3 lag, 1 rata-rata."""
    from pyspark.sql import functions as F, Window
    from src.config import Config
    from src.ingest import TRAIN_SCHEMA
    from src.spark_session import get_spark
    spark = get_spark(Config(cores=cores), "Skala")
    t0 = time.time()
    tr = spark.read.csv(os.path.join(d, "train.csv"), header=True, schema=TRAIN_SCHEMA)
    st = spark.read.csv(os.path.join(d, "stores.csv"), header=True, inferSchema=True)
    oil = spark.read.csv("data/raw/oil.csv", header=True, inferSchema=True).withColumn("date", F.to_date("date"))
    df = (tr.join(F.broadcast(st), "store_nbr", "left").join(F.broadcast(oil), "date", "left")
            .withColumn("y", F.log1p("sales")))
    w = Window.partitionBy("store_nbr", "family").orderBy("date")
    for k in (14, 21, 28):
        df = df.withColumn(f"lag_{k}", F.lag("y", k).over(w))
    df = df.withColumn("roll_mean_14", F.avg("y").over(w.rowsBetween(-27, -14)))
    r = df.agg(F.count("*"), F.sum("lag_14"), F.sum("lag_21"), F.sum("lag_28"), F.sum("roll_mean_14"),
               F.count("city"), F.sum("dcoilwtico")).first()
    secs = time.time() - t0
    spark.stop()
    print("HASIL", json.dumps({"seconds": secs, "rows": r[0], "check": round(r[1], 2)}), flush=True)


def _job_pandas(d):
    import numpy as np
    import pandas as pd
    t0 = time.time()
    tr = pd.read_csv(os.path.join(d, "train.csv"), parse_dates=["date"])
    st = pd.read_csv(os.path.join(d, "stores.csv"))
    oil = pd.read_csv("data/raw/oil.csv", parse_dates=["date"])
    df = tr.merge(st, on="store_nbr", how="left").merge(oil, on="date", how="left")
    del tr
    df["y"] = np.log1p(df["sales"])
    df = df.sort_values(["store_nbr", "family", "date"])
    g = df.groupby(["store_nbr", "family"])["y"]
    for k in (14, 21, 28):
        df[f"lag_{k}"] = g.shift(k)
    df["roll_mean_14"] = g.transform(lambda s: s.shift(14).rolling(14, min_periods=1).mean())
    check = float(df["lag_14"].sum())
    print("HASIL", json.dumps({"seconds": time.time() - t0, "rows": len(df), "check": round(check, 2)}), flush=True)


def _run_limited(args, limit_gb):
    """Menjalankan proses terpisah; dihentikan bila memorinya melewati batas."""
    import psutil
    p = subprocess.Popen([sys.executable, __file__] + args, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    peak, killed, proc = 0, False, psutil.Process(p.pid)
    while p.poll() is None:
        try:
            # private/commit: memori yang diminta proses, termasuk yang dipindah Windows ke disk
            mem = sum(getattr(q.memory_info(), "private", q.memory_info().rss)
                      for q in [proc] + proc.children(recursive=True))
            peak = max(peak, mem)
            if limit_gb and mem > limit_gb * 1e9:
                for q in proc.children(recursive=True) + [proc]:
                    q.kill()
                killed = True
                break
        except psutil.Error:
            pass
        time.sleep(0.2)
    out = p.communicate()[0] or ""
    line = next((x for x in out.splitlines() if x.startswith("HASIL")), None)
    r = json.loads(line[6:]) if line else {"seconds": None}
    return {**r, "peak_gb": peak / 1e9, "over_limit": killed}


def scale():
    rows = []
    for k in SCALES:
        d = _prepare_scaled(k)
        for tool in ("pandas", "spark"):
            args = ["_pandas", d] if tool == "pandas" else ["_spark", d, "4"]
            r = _run_limited(args, MEM_LIMIT_GB)      # batas yang sama untuk pandas dan Spark
            r.update(k=k, tool=tool, csv_mb=os.path.getsize(os.path.join(d, "train.csv")) / 1e6)
            print("[skala]", r, flush=True)
            rows.append(r)
        if k > 2:
            os.remove(os.path.join(d, "train.csv"))        # berkas besar, tidak perlu disimpan
    _dump("spark_scale.json", rows)


def cores():
    d = _prepare_scaled(2)
    rows = []
    for c in CORES:
        runs = [_run_limited(["_spark", d, str(c)], None)["seconds"] for _ in range(3)]
        rows.append({"cores": c, "seconds": sorted(runs)[1], "runs": runs})
        print("[core]", rows[-1], flush=True)
    _dump("spark_cores.json", rows)
    os.remove(os.path.join(d, "train.csv"))


# ------------------------------------------------------------------ 3. rencana eksekusi Spark
def plan():
    from src.config import Config
    from src.features import add_features
    from src.ingest import load_raw
    from src.preprocess import integrate
    from src.spark_session import get_spark
    cfg, stats = Config(), {}
    spark = get_spark(cfg, "FavoritaDemandForecasting")
    df = add_features(integrate(load_raw(spark, cfg, stats), cfg, stats), cfg, stats)
    df.write.format("noop").mode("overwrite").save()
    text = df._jdf.queryExecution().executedPlan().toString()
    with open(os.path.join("outputs", "spark_plan.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    print("[rencana] BroadcastHashJoin:", text.count("BroadcastHashJoin"),
          "| SortMergeJoin:", text.count("SortMergeJoin"), "| Window:", text.count("Window ["))
    spark.stop()


# ------------------------------------------------------------------ 4. grafik
def plots():
    import matplotlib.pyplot as plt
    from src.visualize import C1, C2
    sc, co = _load("spark_scale.json"), _load("spark_cores.json")
    fig, axs = plt.subplots(1, 2, figsize=(4.6, 1.9), layout="constrained", gridspec_kw={"width_ratios": [1.6, 1]})
    for tool, c, m in (("pandas", C2, "s--"), ("spark", C1, "o-")):
        ok = [r for r in sc if r["tool"] == tool and r["seconds"]]
        axs[0].plot([r["k"] * 3 for r in ok], [r["seconds"] for r in ok], m, color=c, ms=3,
                    label="Spark" if tool == "spark" else "pandas")
    bad = [r for r in sc if r["tool"] == "pandas" and not r["seconds"]]
    if bad:
        # Tanda gagal ditaruh di atas area data, supaya tidak terbaca sebagai waktu pandas
        top = max(r["seconds"] for r in sc if r["seconds"]) * 1.35
        axs[0].scatter([r["k"] * 3 for r in bad], [top] * len(bad), marker="x", color=C2, s=18, zorder=3)
        for r in bad:
            axs[0].annotate(f"pandas gagal\n(> {MEM_LIMIT_GB:.0f} GB)", (r["k"] * 3, top), ha="center", va="top",
                            textcoords="offset points", xytext=(0, -4), fontsize=6, color=C2)
        axs[0].set_ylim(top=top * 1.08); axs[0].set_xlim(right=34)
    axs[0].set_xlabel("Jumlah baris (juta)"); axs[0].set_ylabel("Waktu (detik)")
    axs[0].set_ylim(bottom=0); axs[0].legend(frameon=False, loc="upper left"); axs[0].set_title("Ukuran data")
    axs[1].bar([str(r["cores"]) for r in co], [r["seconds"] for r in co], color=C1)
    for i, r in enumerate(co):
        axs[1].text(i, r["seconds"], f"{r['seconds']:.0f}", ha="center", va="bottom", fontsize=6)
    axs[1].set_xlabel("Jumlah core"); axs[1].set_title("Spark, 6 juta baris")
    fig.savefig("report/figures/fig_spark_performance.png"); plt.close(fig)
    print("[grafik] report/figures/fig_spark_performance.png")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "_spark":
        _job_spark(sys.argv[2], int(sys.argv[3]))
    elif cmd == "_pandas":
        _job_pandas(sys.argv[2])
    elif cmd in ("backtest", "skala", "core", "rencana", "grafik", "kategori", "permutasi"):
        {"backtest": backtest, "skala": scale, "core": cores, "rencana": plan, "kategori": segments,
         "permutasi": permutation, "grafik": plots}[cmd]()
    else:
        print(__doc__)
