"""Tahap 4 - Pemodelan dengan Spark MLlib: baseline, Linear Regression, Random Forest, GBT."""
import json
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import functions as F

from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from .spark_session import can_write_files


def _indexers():
    return [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
            for c in CATEGORICAL_FEATURES]


def build_pipelines(cfg):
    idx_cols = [f"{c}_idx" for c in CATEGORICAL_FEATURES]
    ohe_cols = [f"{c}_ohe" for c in CATEGORICAL_FEATURES]

    # Linear Regression: kategori di-one-hot dan fitur dinormalisasi (StandardScaler)
    lr = Pipeline(stages=_indexers() + [
        OneHotEncoder(inputCols=idx_cols, outputCols=ohe_cols, handleInvalid="keep"),
        VectorAssembler(inputCols=NUMERIC_FEATURES + ohe_cols, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True),
        LinearRegression(featuresCol="features", labelCol="y", weightCol="weight",
                         maxIter=50, regParam=0.01, elasticNetParam=0.0),
    ])

    tree_assembler = VectorAssembler(inputCols=NUMERIC_FEATURES + idx_cols, outputCol="features")
    n_trees, rf_depth, gbt_iter, gbt_depth = (20, 8, 20, 5) if cfg.fast else (50, 10, 60, 8)
    rf = Pipeline(stages=_indexers() + [tree_assembler, RandomForestRegressor(
        featuresCol="features", labelCol="y", weightCol="weight", numTrees=n_trees,
        maxDepth=rf_depth, maxBins=64, subsamplingRate=0.7, seed=cfg.seed,
        maxMemoryInMB=128)])
    gbt = Pipeline(stages=_indexers() + [tree_assembler, GBTRegressor(
        featuresCol="features", labelCol="y", weightCol="weight", maxIter=gbt_iter,
        maxDepth=gbt_depth, stepSize=0.1, maxBins=64, subsamplingRate=0.8, seed=cfg.seed,
        maxMemoryInMB=128)])
    return {"Linear Regression": lr, "Random Forest": rf, "Gradient-Boosted Trees": gbt}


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


def train_and_evaluate(df, cfg, stats: dict):
    os.makedirs(cfg.out_dir, exist_ok=True)
    train = df.filter(F.col("date") < F.lit(cfg.test_start))
    test = df.filter(F.col("date") >= F.lit(cfg.test_start)).cache()
    if cfg.train_sample_fraction < 1.0:
        train = train.sample(fraction=cfg.train_sample_fraction, seed=cfg.seed)
    train = train.cache()
    stats["train_rows"], stats["test_rows"] = train.count(), test.count()
    print(f"[train] train={stats['train_rows']:,} test={stats['test_rows']:,}")

    results, models = [], {}
    # Baseline naif: penjualan sama dengan rata-rata 14 hari yang tersedia (roll_mean_14)
    results.append(evaluate(test.withColumn("prediction", F.col("roll_mean_14")),
                            "Baseline (Rolling Mean)"))
    results[-1]["train_seconds"] = 0.0

    for name, pipe in build_pipelines(cfg).items():
        t0 = time.time()
        model = pipe.fit(train)
        secs = time.time() - t0
        m = evaluate(model.transform(test), name)
        m["train_seconds"] = secs
        print(f"[train] {name}: {m}")
        results.append(m)
        models[name] = model

    best = min((r for r in results if r["model"] in models), key=lambda r: r["rmsle"])
    best_model = models[best["model"]]
    stats["best_model"] = best["model"]
    if can_write_files():
        try:
            best_model.write().overwrite().save(os.path.join(cfg.out_dir, "best_model"))
        except Exception as e:  # penyimpanan model opsional
            print(f"[train] gagal menyimpan model: {str(e)[:300]}")
    else:
        print("[train] model tidak disimpan (Windows tanpa winutils)")

    pred = (best_model.transform(test)
            .withColumn("pred_units", F.expm1(F.greatest(F.col("prediction"), F.lit(0.0)))))

    # Feature importance (untuk model pohon)
    importances = []
    last = best_model.stages[-1]
    if hasattr(last, "featureImportances"):
        names = best_model.stages[-2].getInputCols()
        importances = sorted(zip(names, last.featureImportances.toArray().tolist()),
                             key=lambda x: -x[1])
    elif "Gradient-Boosted Trees" in models:
        gm = models["Gradient-Boosted Trees"]
        names = gm.stages[-2].getInputCols()
        importances = sorted(zip(names, gm.stages[-1].featureImportances.toArray().tolist()),
                             key=lambda x: -x[1])

    with open(os.path.join(cfg.out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(cfg.out_dir, "feature_importance.json"), "w") as f:
        json.dump(importances, f, indent=2)
    return results, pred, importances
