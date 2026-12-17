"""Tahap 4 - Pemodelan dengan Spark MLlib: tiga pembanding sederhana, Linear Regression,
Random Forest, dan Gradient-Boosted Trees.

Data dibagi tiga berdasarkan waktu: latih -> validasi (14 hari) -> uji (14 hari). Pengaturan model
dan model terbaik dipilih HANYA dari data validasi; data uji dipakai sekali untuk hasil akhir.
CrossValidator/TrainValidationSplit bawaan Spark tidak dipakai karena membagi data secara acak."""
import json
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import functions as F, Window

from .features import CATEGORICAL_FEATURES, KEYS, NUMERIC_FEATURES
from .spark_session import can_write_files

LR, RF, GBT = "Linear Regression", "Random Forest", "Gradient-Boosted Trees"
# Pembanding sederhana: lag 14/21/28 jatuh pada hari yang sama dalam seminggu
BASELINES = {
    "Pembanding: rata-rata 2 minggu": lambda: F.col("roll_mean_14"),
    "Pembanding: hari sama 2 minggu lalu": lambda: F.col("lag_14"),
    "Pembanding: rata-rata hari sama": lambda: (F.col("lag_14") + F.col("lag_21") + F.col("lag_28")) / 3,
}
GRID = {
    RF: [dict(numTrees=50, maxDepth=10), dict(numTrees=50, maxDepth=12)],
    GBT: [dict(maxIter=60, maxDepth=6, stepSize=0.1), dict(maxIter=60, maxDepth=8, stepSize=0.1),
          dict(maxIter=100, maxDepth=8, stepSize=0.05), dict(maxIter=60, maxDepth=10, stepSize=0.1)],
}
DEFAULTS = {LR: {}, RF: GRID[RF][0], GBT: GRID[GBT][1]}
FAST = {LR: {}, RF: dict(numTrees=20, maxDepth=8), GBT: dict(maxIter=20, maxDepth=5, stepSize=0.1)}


def _indexers():
    return [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
            for c in CATEGORICAL_FEATURES]


def make_pipeline(name, params, seed=42):
    """Pipeline Spark ML untuk satu model. Semua model dilatih dengan bobot (perishable 1,25)."""
    idx_cols = [f"{c}_idx" for c in CATEGORICAL_FEATURES]
    common = dict(featuresCol="features", labelCol="y", weightCol="weight")
    if name == LR:
        # Regresi linear: kategori di-one-hot dan fitur diseragamkan skalanya (StandardScaler)
        ohe_cols = [f"{c}_ohe" for c in CATEGORICAL_FEATURES]
        return Pipeline(stages=_indexers() + [
            OneHotEncoder(inputCols=idx_cols, outputCols=ohe_cols, handleInvalid="keep"),
            VectorAssembler(inputCols=NUMERIC_FEATURES + ohe_cols, outputCol="raw_features"),
            StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True),
            LinearRegression(maxIter=50, regParam=0.01, elasticNetParam=0.0, **common)])
    # maxBins 64 > jumlah nilai kategori terbanyak (33), jadi kategori diperlakukan sebagai nominal
    tree = dict(maxBins=64, seed=seed, maxMemoryInMB=128, **common, **params)
    model = (RandomForestRegressor(subsamplingRate=0.7, **tree) if name == RF
             else GBTRegressor(subsamplingRate=0.8, **tree))
    return Pipeline(stages=_indexers() + [
        VectorAssembler(inputCols=NUMERIC_FEATURES + idx_cols, outputCol="features"), model])


def _slim(df):
    """Hanya kolom yang dibutuhkan model, supaya cache hemat memori."""
    return df.select(*dict.fromkeys(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["y", "weight"]))


def evaluate(pred, name):
    """Metrik pada skala log (RMSLE, NWRMSLE) dan skala unit asli (MAE, RMSE, WAPE)."""
    p = (pred.withColumn("prediction", F.greatest(F.col("prediction"), F.lit(0.0)))
             .withColumn("pred_units", F.expm1("prediction")))
    r = p.agg(
        F.sqrt(F.avg((F.col("prediction") - F.col("y")) ** 2)).alias("rmsle"),
        F.sqrt(F.sum(F.col("weight") * (F.col("prediction") - F.col("y")) ** 2)
               / F.sum("weight")).alias("nwrmsle"),
        F.avg(F.abs(F.col("pred_units") - F.col("unit_sales"))).alias("mae"),
        F.sqrt(F.avg((F.col("pred_units") - F.col("unit_sales")) ** 2)).alias("rmse"),
        (F.sum(F.abs(F.col("pred_units") - F.col("unit_sales")))
         / F.sum("unit_sales")).alias("wape"),
        F.avg("y").alias("y_mean"),
        F.sum((F.col("y") - F.col("prediction")) ** 2).alias("ss_res"),
    ).first()
    ss_tot = p.agg(F.sum((F.col("y") - F.lit(r["y_mean"])) ** 2)).first()[0]
    return {"model": name, "rmsle": r["rmsle"], "nwrmsle": r["nwrmsle"], "mae": r["mae"],
            "rmse": r["rmse"], "wape": r["wape"], "r2": 1 - r["ss_res"] / ss_tot}


def _params_text(params):
    nama = {"numTrees": "pohon", "maxIter": "pohon", "maxDepth": "kedalaman", "stepSize": "langkah"}
    return ", ".join(f"{nama[k]} {v}" for k, v in params.items()) or "-"


def _choose(rows, stats):
    chosen = [r for r in rows if r.get("chosen")]
    stats["best_params"] = {r["model"]: r["raw_params"] for r in chosen}
    stats["best_model"] = min(chosen, key=lambda r: r["rmsle"])["model"]


def tune(df, cfg, stats: dict, reuse=False):
    """Memilih pengaturan setiap model dan model terbaik pada data validasi (bukan data uji).
    reuse=True memakai kembali outputs/validation.json bila ada (pencarian memakan waktu lama)."""
    path = os.path.join(cfg.out_dir, "validation.json")
    if reuse and os.path.exists(path):
        with open(path) as f:
            rows = json.load(f)
        _choose(rows, stats)
        print("[tune] memakai hasil validasi tersimpan:", path)
        return rows
    fit = _slim(df.filter((F.col("date") < F.lit(cfg.val_start)) & (F.col("train_ok") == 1))).cache()
    val = df.filter((F.col("date") >= F.lit(cfg.val_start))
                    & (F.col("date") < F.lit(cfg.test_start))).cache()
    stats["fit_rows"], stats["val_rows"] = fit.count(), val.count()
    print(f"[tune] latih={stats['fit_rows']:,} validasi={stats['val_rows']:,} "
          f"({cfg.val_start} s.d. sebelum {cfg.test_start})")
    rows, best = [], {}
    for name, expr in BASELINES.items():
        rows.append({**evaluate(val.withColumn("prediction", expr()), name), "params": "-", "raw_params": {},
                     "seconds": 0.0, "baseline": True})
    for name in (LR, RF, GBT):
        for params in GRID.get(name, [{}]):
            t0 = time.time()
            m = make_pipeline(name, params, cfg.seed).fit(fit)
            secs = time.time() - t0
            r = {**evaluate(m.transform(val), name), "params": _params_text(params),
                 "raw_params": params, "seconds": secs, "baseline": False}
            print(f"[tune] {name} ({r['params']}): RMSLE {r['rmsle']:.4f} WAPE {100 * r['wape']:.1f}% {secs:.0f} dtk")
            rows.append(r)
            if name not in best or r["rmsle"] < best[name]["rmsle"]:
                best[name] = r
    for r in best.values():
        r["chosen"] = True
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)
    _choose(rows, stats)
    fit.unpersist(); val.unpersist()
    return rows


def permutation_importance(model, test, base_rmsle, seed=42):
    """Kenaikan RMSLE data uji bila nilai satu fitur diacak DI DALAM kategori produk yang sama, agar
    tidak terbentuk kombinasi yang tidak realistis (mis. promosi GROCERY I dipindah ke BOOKS).
    Fitur `family` tidak diuji karena tidak bisa diacak di dalam dirinya sendiri."""
    feats = [f for f in NUMERIC_FEATURES + CATEGORICAL_FEATURES if f != "family"]
    w = Window.partitionBy("family")
    base = (test.select(*dict.fromkeys(feats + KEYS + ["date", "y"]))
                .withColumn("_i", F.row_number().over(w.orderBy("date", "store_nbr"))).cache())
    out = []
    for f in feats:
        # row_number atas urutan acak -> pasangan baris baru untuk kolom f saja
        shuf = (base.select("family", F.col(f).alias("_v"), F.rand(seed).alias("_r"))
                    .select("family", "_v", F.row_number().over(w.orderBy("_r")).alias("_i")))
        p = model.transform(base.join(shuf, ["family", "_i"]).withColumn(f, F.col("_v")))
        r = p.agg(F.sqrt(F.avg((F.greatest("prediction", F.lit(0.0)) - F.col("y")) ** 2))).first()[0]
        out.append((f, r - base_rmsle))
    base.unpersist()
    return sorted(out, key=lambda x: -x[1])


def train_and_evaluate(df, cfg, stats: dict):
    os.makedirs(cfg.out_dir, exist_ok=True)
    if cfg.fast or not cfg.tune:
        stats["best_params"] = FAST if cfg.fast else DEFAULTS
        stats["best_model"] = GBT
    elif "best_params" not in stats:
        tune(df, cfg, stats)
    params = stats["best_params"]

    # Data latih akhir = semua hari sebelum data uji (termasuk validasi), hanya baris layak latih
    before = df.filter(F.col("date") < F.lit(cfg.test_start))
    train = _slim(before.filter(F.col("train_ok") == 1))
    test = df.filter(F.col("date") >= F.lit(cfg.test_start)).cache()
    if cfg.train_sample_fraction < 1.0:
        train = train.sample(fraction=cfg.train_sample_fraction, seed=cfg.seed)
    train = train.cache()
    stats["train_rows"], stats["test_rows"] = train.count(), test.count()
    stats["excluded_rows"] = before.count() - stats["train_rows"]
    print(f"[train] train={stats['train_rows']:,} (dikeluarkan {stats['excluded_rows']:,}) "
          f"test={stats['test_rows']:,}")

    results, models = [], {}
    for name, expr in BASELINES.items():
        results.append({**evaluate(test.withColumn("prediction", expr()), name),
                        "train_seconds": 0.0, "baseline": True})
    strong = min(results, key=lambda r: r["rmsle"])
    stats["strong_baseline"] = strong["model"]

    for name in (LR, RF, GBT):
        t0 = time.time()
        model = make_pipeline(name, params[name], cfg.seed).fit(train)
        secs = time.time() - t0
        m = {**evaluate(model.transform(test), name), "train_seconds": secs, "baseline": False,
             "params": _params_text(params[name])}
        print(f"[train] {name}: RMSLE {m['rmsle']:.4f} WAPE {100 * m['wape']:.1f}% {secs:.0f} dtk")
        results.append(m)
        models[name] = model
    train.unpersist()

    best = next(r for r in results if r["model"] == stats["best_model"])
    best_model = models[best["model"]]
    stats["improve_vs_strong"] = 100 * (1 - best["rmsle"] / strong["rmsle"])
    stats["improve_vs_weak"] = 100 * (1 - best["rmsle"] / results[0]["rmsle"])
    if can_write_files():
        try:
            best_model.write().overwrite().save(os.path.join(cfg.out_dir, "best_model"))
            print("[train] model terbaik disimpan ke outputs/best_model")
        except Exception as e:  # penyimpanan model opsional
            print(f"[train] gagal menyimpan model: {str(e)[:300]}")
    else:
        print("[train] model tidak disimpan (Windows tanpa winutils/javac)")

    pred = (best_model.transform(test)
            .withColumn("pred_units", F.expm1(F.greatest(F.col("prediction"), F.lit(0.0)))))

    # Kepentingan fitur dari model pohon (berbasis impurity) dan dari pengacakan nilai (permutasi)
    tree = best_model if hasattr(best_model.stages[-1], "featureImportances") else models[GBT]
    names = tree.stages[-2].getInputCols()
    importances = sorted(zip(names, tree.stages[-1].featureImportances.toArray().tolist()),
                         key=lambda x: -x[1])
    perm = permutation_importance(best_model, test, best["rmsle"], cfg.seed)

    for fname, obj in [("metrics.json", results), ("feature_importance.json", importances),
                       ("permutation_importance.json", perm)]:
        with open(os.path.join(cfg.out_dir, fname), "w") as f:
            json.dump(obj, f, indent=2)
    return results, pred, importances
