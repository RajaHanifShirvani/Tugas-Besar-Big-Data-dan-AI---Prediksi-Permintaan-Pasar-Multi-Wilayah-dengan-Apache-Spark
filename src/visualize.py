"""Tahap 5 - Analisis & visualisasi. Agregasi dilakukan di Spark, hasil kecilnya
dibawa ke pandas lalu digambar dengan Matplotlib."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
C1, C2, C3 = "#2a6f97", "#e07a5f", "#81b29a"
DOW = {1: "Minggu", 2: "Senin", 3: "Selasa", 4: "Rabu", 5: "Kamis", 6: "Jumat", 7: "Sabtu"}


def _save(fig, cfg, name):
    os.makedirs(cfg.fig_dir, exist_ok=True)
    fig.savefig(os.path.join(cfg.fig_dir, name))
    plt.close(fig)


def eda(df, transactions, cfg, stats: dict):
    s = stats
    s["n_rows"] = df.count()
    s["n_stores"] = df.select("store_nbr").distinct().count()
    s["n_series"] = df.select("store_nbr", "family").distinct().count()   # deret toko x kategori
    s["n_cities"] = df.select("city").distinct().count()
    s["n_states"] = df.select("state").distinct().count()
    s["n_families"] = df.select("family").distinct().count()
    s["total_units"] = df.agg(F.sum("unit_sales")).first()[0]

    # 1. Tren penjualan harian
    daily = (df.groupBy("date").agg(F.sum("unit_sales").alias("units"),
                                    F.max("is_holiday_national").alias("hol"),
                                    F.max("is_event").alias("ev"))
               .orderBy("date").toPandas())
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(daily["date"], daily["units"] / 1e3, color=C1, lw=1.0)
    h = daily[daily["hol"] == 1]
    ax.scatter(h["date"], h["units"] / 1e3, color=C2, zorder=3, s=16, label="Libur nasional")
    e = daily[(daily["ev"] == 1) & (daily["hol"] == 0)]
    ax.scatter(e["date"], e["units"] / 1e3, color=C3, marker="^", zorder=3, s=16,
               label="Event (gempa, Black Friday, dll.)")
    ax.set_ylabel("Unit terjual (ribu)"); ax.set_title("Total penjualan harian seluruh toko")
    ax.legend(frameon=False); fig.autofmt_xdate()
    _save(fig, cfg, "fig_daily_sales.png")

    # 2. Penjualan per provinsi
    st = (df.groupBy("state").agg(F.sum("unit_sales").alias("units"),
                                  F.countDistinct("store_nbr").alias("stores"))
            .orderBy("units").toPandas())
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(st["state"], st["units"] / 1e6, color=C1)
    for i, (u, n) in enumerate(zip(st["units"], st["stores"])):
        ax.text(u / 1e6, i, f"  {n} toko", va="center", fontsize=7)
    ax.set_xlabel("Unit terjual (juta)"); ax.set_title("Total penjualan per provinsi")
    _save(fig, cfg, "fig_sales_by_state.png")
    top = st.iloc[-1]
    s["top_state"], s["top_state_share"] = top["state"], 100 * top["units"] / st["units"].sum()
    s["top_state_stores"] = int(top["stores"])

    # 3. Penjualan per kategori produk (10 teratas)
    fam = (df.groupBy("family").agg(F.sum("unit_sales").alias("units"))
             .orderBy(F.desc("units")).limit(10).toPandas()[::-1])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(fam["family"], fam["units"] / 1e6, color=C3)
    ax.set_xlabel("Unit terjual (juta)"); ax.set_title("10 kategori produk terlaris")
    _save(fig, cfg, "fig_top_family.png")
    s["top_family"] = fam.iloc[-1]["family"]

    # 4. Pola hari dalam seminggu (rata-rata total harian)
    dow = (df.groupBy("date", "dow").agg(F.sum("unit_sales").alias("u"))
             .groupBy("dow").agg(F.avg("u").alias("units")).orderBy("dow").toPandas())
    dow["hari"] = dow["dow"].map(DOW)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(dow["hari"], dow["units"] / 1e3, color=[C2 if d in (1, 7) else C1 for d in dow["dow"]])
    ax.set_ylabel("Rata-rata unit/hari (ribu)"); ax.set_title("Pola penjualan per hari")
    _save(fig, cfg, "fig_dow.png")
    pk = dow.loc[dow["units"].idxmax()]; lo = dow.loc[dow["units"].idxmin()]
    s["peak_dow"], s["low_dow"] = pk["hari"], lo["hari"]
    s["peak_low_ratio"] = 100 * (pk["units"] / lo["units"] - 1)

    # 5. Efek promosi per kategori (onpromotion = jumlah produk dipromosikan -> biner ada/tidak)
    dfp = df.withColumn("promo", (F.col("onpromotion") > 0).cast("int"))
    pr = (dfp.groupBy("family", "promo").agg(F.avg("unit_sales").alias("avg"))
             .toPandas().pivot(index="family", columns="promo", values="avg").dropna())
    # reindex (bukan .loc) agar kategori yang tidak punya data promo & non-promo tidak memicu KeyError
    pr = pr.reindex(fam["family"][::-1].tolist()).dropna() if len(pr) else pr
    if len(pr) and {0, 1} <= set(pr.columns):
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        x = range(len(pr)); w = 0.4
        ax.bar([i - w / 2 for i in x], pr[0], w, color=C1, label="Tanpa promosi")
        ax.bar([i + w / 2 for i in x], pr[1], w, color=C2, label="Promosi")
        ax.set_xticks(list(x)); ax.set_xticklabels(pr.index, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("Rata-rata unit / toko-kategori-hari"); ax.legend(frameon=False)
        ax.set_title("Efek promosi pada kategori terlaris")
        _save(fig, cfg, "fig_promo_effect.png")
    # Kenaikan penjualan saat promosi dibandingkan DI DALAM kategori yang sama (median antarkategori).
    # Perbandingan rata-rata keseluruhan menyesatkan karena promosi terkonsentrasi di kategori besar.
    allp = (dfp.groupBy("family", "promo").agg(F.avg("unit_sales").alias("avg")).toPandas()
               .pivot(index="family", columns="promo", values="avg"))
    if {0, 1} <= set(allp.columns):
        allp = allp[(allp[0] > 0) & allp[1].notna()]
        s["promo_lift"] = 100 * float((allp[1] / allp[0] - 1).median())
    else:
        s["promo_lift"] = float("nan")
    overall = dfp.groupBy("promo").agg(F.avg("unit_sales").alias("a")).toPandas()
    a = dict(zip(overall["promo"], overall["a"]))
    s["promo_lift_naive"] = 100 * (a.get(1, float("nan")) / a.get(0, float("nan")) - 1)
    s["promo_share"] = 100 * dfp.agg(F.avg("promo")).first()[0]

    # 6. Heatmap provinsi x bulan, dinormalisasi per provinsi PER TAHUN sehingga yang terlihat
    # adalah pola musiman dalam setahun (bukan tren pertumbuhan jangka panjang).
    # Rata-rata per hari dalam bulan tsb agar bulan yang terpotong di tepi periode tetap adil.
    hm = (df.withColumn("ym", F.date_format("date", "yyyy-MM"))
            .groupBy("state", "ym")
            .agg((F.sum("unit_sales") / F.countDistinct("date")).alias("u")).toPandas())
    hm["year"] = hm["ym"].str[:4]
    hm["u"] = hm["u"] / hm.groupby(["state", "year"])["u"].transform("mean")
    hm = hm.pivot(index="state", columns="ym", values="u").fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(hm.values, aspect="auto", cmap="RdBu_r", vmin=0.7, vmax=1.3)
    ax.set_yticks(range(len(hm))); ax.set_yticklabels(hm.index, fontsize=7)
    step = max(1, len(hm.columns) // 12)
    ax.set_xticks(range(0, len(hm.columns), step))
    ax.set_xticklabels(hm.columns[::step], fontsize=7, rotation=45, ha="right")
    ax.set_xlabel("Bulan"); ax.grid(False)
    ax.set_title("Indeks penjualan bulanan per provinsi (1 = rata-rata provinsi pada tahun tsb)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    _save(fig, cfg, "fig_heatmap_state_week.png")

    # 7. Distribusi target sebelum & sesudah transformasi log1p
    smp = df.select("unit_sales", "y").sample(fraction=min(1.0, 200000 / max(s["n_rows"], 1)),
                                              seed=cfg.seed).toPandas()
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
    axs[0].hist(smp["unit_sales"].clip(upper=smp["unit_sales"].quantile(0.99)), bins=60, color=C1)
    axs[0].set_title("unit_sales (asli, dipotong p99)")
    axs[1].hist(smp["y"], bins=60, color=C3); axs[1].set_title("log1p(unit_sales)")
    _save(fig, cfg, "fig_target_dist.png")
    s["skew_raw"], s["skew_log"] = smp["unit_sales"].skew(), smp["y"].skew()

    # 8. Transaksi harian per provinsi (tabel transactions)
    if transactions is not None:
        s["n_transactions"] = (transactions.filter(F.col("date").between(F.lit(cfg.start_date),
                                                                          F.lit(cfg.end_date)))
                               .agg(F.sum("transactions")).first()[0])


def model_plots(results, pred, importances, cfg, stats: dict):
    res = pd.DataFrame(results)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    cols = [C2 if m == stats.get("best_model") else C1 for m in res["model"]]
    axs[0].barh(res["model"], res["rmsle"], color=cols); axs[0].set_title("RMSLE (lebih kecil lebih baik)")
    axs[1].barh(res["model"], res["wape"] * 100, color=cols); axs[1].set_title("WAPE (%)")
    axs[1].set_yticklabels([])
    _save(fig, cfg, "fig_model_comparison.png")

    daily = (pred.groupBy("date").agg(F.sum("unit_sales").alias("actual"),
                                      F.sum("pred_units").alias("pred"))
                 .orderBy("date").toPandas())
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(daily["date"], daily["actual"] / 1e3, "-o", color=C1, ms=3, label="Aktual")
    ax.plot(daily["date"], daily["pred"] / 1e3, "--s", color=C2, ms=3, label="Prediksi")
    ax.set_ylabel("Unit (ribu)"); ax.legend(frameon=False); fig.autofmt_xdate()
    ax.set_title(f"Aktual vs prediksi total harian - {stats.get('best_model')} (data uji)")
    _save(fig, cfg, "fig_actual_vs_pred.png")
    stats["daily_total_error"] = 100 * (daily["pred"].sum() / daily["actual"].sum() - 1)

    st = (pred.groupBy("state").agg(
            (F.sum(F.abs(F.col("pred_units") - F.col("unit_sales"))) / F.sum("unit_sales"))
            .alias("wape")).orderBy("wape").toPandas())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(st["state"], st["wape"] * 100, color=C3)
    ax.set_xlabel("WAPE (%)"); ax.set_title("Galat prediksi per provinsi")
    _save(fig, cfg, "fig_error_by_state.png")
    stats["best_state_err"], stats["worst_state_err"] = st.iloc[0]["state"], st.iloc[-1]["state"]

    # Prediksi permintaan produk tertentu: 3 kategori produk terlaris di data uji (total semua toko)
    top_fams = [r["family"] for r in
                pred.groupBy("family").agg(F.sum("unit_sales").alias("u"))
                    .orderBy(F.desc("u")).limit(3).collect()]
    if top_fams:
        it = (pred.filter(F.col("family").isin(top_fams))
                  .groupBy("family", "date")
                  .agg(F.sum("unit_sales").alias("actual"), F.sum("pred_units").alias("pred"))
                  .orderBy("family", "date").toPandas())
        it.to_csv(os.path.join(cfg.out_dir, "forecast_top_items.csv"), index=False)
        fig, axs = plt.subplots(len(top_fams), 1, figsize=(8, 2.2 * len(top_fams)), sharex=True,
                                squeeze=False)
        errs = {}
        for ax, fam in zip(axs[:, 0], top_fams):
            g = it[it["family"] == fam]
            err = 100 * (g["pred"] - g["actual"]).abs().sum() / max(g["actual"].sum(), 1e-9)
            errs[fam] = err
            ax.plot(g["date"], g["actual"] / 1e3, "-o", color=C1, ms=3, label="Aktual")
            ax.plot(g["date"], g["pred"] / 1e3, "--s", color=C2, ms=3, label="Prediksi")
            ax.set_title(f"Kategori {fam} (semua toko) - WAPE harian {err:.1f}%", fontsize=8)
            ax.set_ylabel("Unit (ribu)")
        axs[0, 0].legend(frameon=False, fontsize=7)
        fig.autofmt_xdate()
        _save(fig, cfg, "fig_item_forecast.png")
        stats["top_items"] = top_fams
        stats["top_item_wape"] = errs

    # Galat per kategori produk (tingkat toko-kategori-hari)
    fe = (pred.groupBy("family").agg(
            (F.sum(F.abs(F.col("pred_units") - F.col("unit_sales"))) / F.sum("unit_sales"))
            .alias("wape"), F.sum("unit_sales").alias("u"))
              .filter(F.col("u") > 0).orderBy("wape").toPandas())
    if len(fe):
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh(fe["family"], fe["wape"].clip(upper=1.5) * 100, color=C1)
        ax.set_xlabel("WAPE (%) (dipotong 150%)"); ax.tick_params(axis="y", labelsize=6)
        ax.set_title("Galat prediksi per kategori produk")
        _save(fig, cfg, "fig_error_by_family.png")
        stats["best_family_err"], stats["worst_family_err"] = fe.iloc[0]["family"], fe.iloc[-1]["family"]

    if importances:
        imp = pd.DataFrame(importances[:15], columns=["fitur", "imp"])[::-1]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(imp["fitur"], imp["imp"], color=C1)
        ax.set_title("Feature importance (15 teratas)")
        _save(fig, cfg, "fig_feature_importance.png")
        stats["top_feature"], stats["second_feature"] = importances[0][0], importances[1][0]
