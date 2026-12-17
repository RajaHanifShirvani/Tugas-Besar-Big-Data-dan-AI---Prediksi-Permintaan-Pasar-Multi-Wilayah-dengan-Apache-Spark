"""Tahap 5 - Analisis & visualisasi. Agregasi dilakukan di Spark, hasil kecilnya
dibawa ke pandas lalu digambar dengan Matplotlib."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

# Grafik digambar SEUKURAN tampilannya di laporan (lebar halaman isi = 6,5 inci), sehingga huruf
# 7 pt di sini juga tercetak 7 pt dan tetap terbaca.
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "standard",
                     "figure.constrained_layout.use": True, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "lines.linewidth": 1.0, "axes.linewidth": 0.6})
C1, C2, C3, C4 = "#2a6f97", "#e07a5f", "#81b29a", "#b8b8b8"
NAMA_FITUR = {
    "lag_14": "Penjualan 14 hari lalu", "lag_21": "Penjualan 21 hari lalu", "lag_28": "Penjualan 28 hari lalu",
    "roll_mean_14": "Rata-rata 2 minggu", "roll_mean_28": "Rata-rata 4 minggu",
    "store_item_mean": "Rata-rata jangka panjang", "onpromotion": "Jumlah produk promosi",
    "roll_promo_14": "Rata-rata promosi 2 minggu", "oil_lag_14": "Harga minyak 14 hari lalu",
    "trans_lag_14": "Transaksi toko 14 hari lalu", "trans_roll_14": "Rata-rata transaksi toko",
    "dow": "Hari dalam minggu", "dom": "Tanggal", "month": "Bulan", "weekofyear": "Minggu ke-",
    "is_weekend": "Akhir pekan", "is_payday": "Hari gajian", "perishable": "Mudah rusak",
    "is_holiday_national": "Libur nasional", "is_holiday_regional": "Libur provinsi",
    "is_holiday_local": "Libur kota", "is_event": "Peristiwa khusus", "cluster": "Klaster toko",
    "family": "Kategori produk", "store_type": "Tipe toko", "city": "Kota", "state": "Provinsi",
}


def nama_fitur(f):
    return NAMA_FITUR.get(f[:-4] if f.endswith("_idx") else f, f)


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
    fig, ax = plt.subplots(figsize=(3.8, 1.6))
    ax.plot(daily["date"], daily["units"] / 1e3, color=C1, lw=0.6)
    h = daily[daily["hol"] == 1]
    ax.scatter(h["date"], h["units"] / 1e3, color=C2, zorder=3, s=5, label="Libur nasional")
    e = daily[(daily["ev"] == 1) & (daily["hol"] == 0)]
    ax.scatter(e["date"], e["units"] / 1e3, color=C3, marker="^", zorder=3, s=5,
               label="Peristiwa khusus (gempa, dll.)")
    ax.set_ylabel("Unit terjual (ribu)"); ax.set_title("Total penjualan harian seluruh toko")
    ax.set_ylim(top=daily["units"].max() / 1e3 * 1.22)
    ax.legend(frameon=False, ncol=2, loc="upper left"); fig.autofmt_xdate()
    _save(fig, cfg, "fig_daily_sales.png")
    yr = daily.assign(year=pd.to_datetime(daily["date"]).dt.year)
    s["yearly_median_units"] = {int(k): float(v) for k, v in yr.groupby("year")["units"].median().items()}
    s["yearly_peak"] = {int(y): [str(g.loc[g["units"].idxmax(), "date"]), float(g["units"].max())]
                        for y, g in yr.groupby("year")}

    # 2. Penjualan per provinsi
    st = (df.groupBy("state").agg(F.sum("unit_sales").alias("units"),
                                  F.countDistinct("store_nbr").alias("stores"))
            .orderBy("units").toPandas())
    fig, ax = plt.subplots(figsize=(3.6, 2.35))
    ax.barh(st["state"], st["units"] / 1e6, color=C1)
    for i, (u, n) in enumerate(zip(st["units"], st["stores"])):
        ax.text(u / 1e6, i, f" {n} toko", va="center", fontsize=6)
    ax.set_xlim(right=st["units"].max() / 1e6 * 1.22)
    ax.set_xlabel("Unit terjual (juta)"); ax.set_title("Total penjualan per provinsi")
    _save(fig, cfg, "fig_sales_by_state.png")
    top = st.iloc[-1]
    s["top_state"], s["top_state_share"] = top["state"], 100 * top["units"] / st["units"].sum()
    s["top_state_stores"] = int(top["stores"])

    # 3. Penjualan per kategori produk (10 teratas)
    fam = (df.groupBy("family").agg(F.sum("unit_sales").alias("units"))
             .orderBy(F.desc("units")).limit(10).toPandas()[::-1])
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    ax.barh(fam["family"], fam["units"] / 1e6, color=C3)
    ax.set_xlabel("Unit terjual (juta)"); ax.set_title("10 kategori produk terlaris")
    _save(fig, cfg, "fig_top_family.png")
    s["top_family"] = fam.iloc[-1]["family"]

    # 4. Pola hari dalam seminggu (rata-rata total harian)
    dow = (df.groupBy("date", "dow").agg(F.sum("unit_sales").alias("u"))
             .groupBy("dow").agg(F.avg("u").alias("units")).orderBy("dow").toPandas())
    dow["hari"] = dow["dow"].map(DOW)
    fig, ax = plt.subplots(figsize=(2.6, 2.35))
    ax.bar(dow["hari"], dow["units"] / 1e3, color=[C2 if d in (1, 7) else C1 for d in dow["dow"]])
    ax.set_ylabel("Rata-rata unit/hari (ribu)"); ax.set_title("Pola penjualan per hari")
    ax.tick_params(axis="x", labelsize=6, rotation=45)
    _save(fig, cfg, "fig_dow.png")
    pk = dow.loc[dow["units"].idxmax()]; lo = dow.loc[dow["units"].idxmin()]
    s["peak_dow"], s["low_dow"] = pk["hari"], lo["hari"]
    s["peak_low_ratio"] = 100 * (pk["units"] / lo["units"] - 1)

    # 5. Efek promosi. Promosi baru tercatat sejak 2014 dan makin sering, sementara penjualan juga
    # tumbuh. Karena itu hari promosi & tanpa promosi dibandingkan DI DALAM kategori, toko, dan tahun
    # yang sama, lalu diambil mediannya. Hari toko tutup tidak ikut dihitung.
    dfp = (df.filter(F.col("store_open") == 1)
             .withColumn("promo", (F.col("onpromotion") > 0).cast("int"))
             .withColumn("year", F.year("date")))
    s["promo_share"] = 100 * df.agg(F.avg((F.col("onpromotion") > 0).cast("int"))).first()[0]
    s["promo_first_date"] = str(df.filter(F.col("onpromotion") > 0).agg(F.min("date")).first()[0])
    g = (dfp.groupBy("family", "store_nbr", "year", "promo").agg(F.avg("unit_sales").alias("avg")).toPandas()
            .pivot_table(index=["family", "store_nbr", "year"], columns="promo", values="avg"))
    s["promo_lift"] = float("nan")
    if {0, 1} <= set(g.columns):
        g = g[(g[0] > 0) & g[1].notna()]
        lift = 100 * (g[1] / g[0] - 1)
        s["promo_lift"], s["promo_groups"] = float(lift.median()), int(len(lift))
        per = lift.groupby("family").median().reindex(fam["family"]).dropna()
        s["promo_lift_family"] = {k: float(v) for k, v in per.items()}
        if len(per):
            fig, ax = plt.subplots(figsize=(2.55, 2.45))
            ax.barh(per.index, per.values, color=C2)
            ax.axvline(s["promo_lift"], color="k", ls="--", lw=1,
                       label=f"Median ({s['promo_lift']:.0f}%)")
            ax.set_xlabel("Kenaikan saat promosi (%)"); ax.legend(frameon=False, loc="center right")
            ax.set_title("Efek promosi")
            _save(fig, cfg, "fig_promo_effect.png")
    overall = dfp.groupBy("promo").agg(F.avg("unit_sales").alias("a")).toPandas()
    a = dict(zip(overall["promo"], overall["a"]))
    s["promo_lift_naive"] = 100 * (a.get(1, float("nan")) / a.get(0, float("nan")) - 1)

    # 6. Heatmap provinsi x bulan, dinormalisasi per provinsi PER TAHUN sehingga yang terlihat
    # adalah pola musiman dalam setahun (bukan tren pertumbuhan jangka panjang).
    # Rata-rata per hari agar bulan yang terpotong tetap adil. Bulan sebelum toko buka dibiarkan
    # kosong (abu-abu), bukan 0, supaya tidak terbaca sebagai "penjualan sangat rendah".
    hm = (df.withColumn("ym", F.date_format("date", "yyyy-MM"))
            .groupBy("state", "ym")
            .agg((F.sum("unit_sales") / F.countDistinct("date")).alias("u")).toPandas())
    hm["u"] = hm["u"].where(hm["u"] > 0)
    hm["year"] = hm["ym"].str[:4]
    hm["u"] = hm["u"] / hm.groupby(["state", "year"])["u"].transform("mean")
    hm = hm.pivot(index="state", columns="ym", values="u")
    fig, ax = plt.subplots(figsize=(3.75, 2.45))
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("lightgrey")
    im = ax.imshow(np.ma.masked_invalid(hm.values.astype(float)), aspect="auto", cmap=cmap, vmin=0.7, vmax=1.3)
    ax.set_yticks(range(len(hm))); ax.set_yticklabels(hm.index, fontsize=6)
    step = max(1, len(hm.columns) // 7)
    ax.set_xticks(range(0, len(hm.columns), step))
    ax.set_xticklabels(hm.columns[::step], fontsize=6, rotation=45, ha="right")
    ax.grid(False)
    ax.set_title("Indeks bulanan (1 = rata-rata provinsi tahun itu)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(labelsize=6)
    _save(fig, cfg, "fig_heatmap_state_month.png")
    hm.round(3).to_csv(os.path.join(cfg.out_dir, "heatmap_state_month.csv"))

    # 7. Distribusi target sebelum & sesudah transformasi log1p. Kemencengan dihitung dari SELURUH
    # baris di Spark; histogramnya digambar dari sampel acak +-200 ribu baris.
    sk = df.agg(F.skewness("unit_sales").alias("a"), F.skewness("y").alias("b")).first()
    s["skew_raw"], s["skew_log"] = sk["a"], sk["b"]
    smp = df.select("unit_sales", "y").sample(fraction=min(1.0, 200000 / max(s["n_rows"], 1)),
                                              seed=cfg.seed).toPandas()
    fig, axs = plt.subplots(1, 2, figsize=(4.2, 1.6))
    axs[0].hist(smp["unit_sales"].clip(upper=smp["unit_sales"].quantile(0.99)), bins=60, color=C1)
    axs[0].set_title("Penjualan (unit)")
    axs[1].hist(smp["y"], bins=60, color=C3); axs[1].set_title("ln(1 + penjualan)")
    for ax in axs:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 3))
    _save(fig, cfg, "fig_target_dist.png")

    # 8. Transaksi harian per provinsi (tabel transactions)
    if transactions is not None:
        s["n_transactions"] = (transactions.filter(F.col("date").between(F.lit(cfg.start_date),
                                                                          F.lit(cfg.end_date)))
                               .agg(F.sum("transactions")).first()[0])


def model_plots(results, pred, importances, cfg, stats: dict):
    res = pd.DataFrame(results)
    fig, axs = plt.subplots(1, 2, figsize=(4.6, 1.8))
    cols = [C2 if m == stats.get("best_model") else (C4 if b else C1)
            for m, b in zip(res["model"], res["baseline"])]
    axs[0].barh(res["model"], res["rmsle"], color=cols); axs[0].set_title("RMSLE (kecil = baik)")
    axs[1].barh(res["model"], res["wape"] * 100, color=cols); axs[1].set_title("WAPE (%)")
    axs[1].set_yticklabels([])
    for ax, v, f in [(axs[0], res["rmsle"], "{:.3f}"), (axs[1], res["wape"] * 100, "{:.1f}")]:
        ax.set_xlim(0, v.max() * 1.18)
        for i, x in enumerate(v):
            ax.text(x, i, " " + f.format(x).replace(".", ","), va="center", fontsize=6)
    _save(fig, cfg, "fig_model_comparison.png")

    daily = (pred.groupBy("date").agg(F.sum("unit_sales").alias("actual"),
                                      F.sum("pred_units").alias("pred"))
                 .orderBy("date").toPandas())
    fig, ax = plt.subplots(figsize=(3.35, 2.1))
    ax.plot(daily["date"], daily["actual"] / 1e3, "-o", color=C1, ms=2.5, label="Aktual")
    ax.plot(daily["date"], daily["pred"] / 1e3, "--s", color=C2, ms=2.5, label="Prediksi")
    ax.set_ylabel("Unit (ribu)"); ax.legend(frameon=False); fig.autofmt_xdate()
    ax.set_title("Total harian seluruh toko")
    _save(fig, cfg, "fig_actual_vs_pred.png")
    stats["daily_total_error"] = 100 * (daily["pred"].sum() / daily["actual"].sum() - 1)

    st = (pred.groupBy("state").agg(
            (F.sum(F.abs(F.col("pred_units") - F.col("unit_sales"))) / F.sum("unit_sales"))
            .alias("wape")).orderBy("wape").toPandas())
    fig, ax = plt.subplots(figsize=(2.95, 2.5))
    ax.barh(st["state"], st["wape"] * 100, color=C3)
    ax.set_xlabel("WAPE (%)"); ax.set_title("WAPE per provinsi")
    _save(fig, cfg, "fig_error_by_state.png")
    stats["state_wape"] = {k: 100 * float(v) for k, v in zip(st["state"], st["wape"])}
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
        fig, axs = plt.subplots(len(top_fams), 1, figsize=(2.9, 0.82 * len(top_fams)), sharex=True,
                                squeeze=False)
        errs, bias = {}, {}
        for ax, fam in zip(axs[:, 0], top_fams):
            g = it[it["family"] == fam]
            err = 100 * (g["pred"] - g["actual"]).abs().sum() / max(g["actual"].sum(), 1e-9)
            errs[fam] = err
            bias[fam] = 100 * (g["pred"].sum() / max(g["actual"].sum(), 1e-9) - 1)
            ax.plot(g["date"], g["actual"] / 1e3, "-o", color=C1, ms=2, label="Aktual")
            ax.plot(g["date"], g["pred"] / 1e3, "--s", color=C2, ms=2, label="Prediksi")
            ax.set_title(f"{fam}, WAPE harian {err:.1f}%".replace(".", ","), fontsize=6.5, pad=2)
            ax.set_ylabel("Ribu unit", fontsize=6)
        axs[0, 0].legend(frameon=False, ncol=2, loc="upper right")
        fig.autofmt_xdate()
        _save(fig, cfg, "fig_item_forecast.png")
        stats["top_items"] = top_fams
        stats["top_item_wape"], stats["top_item_bias"] = errs, bias

    # Galat per kategori produk (tingkat toko-kategori-hari)
    fe = (pred.groupBy("family").agg(
            (F.sum(F.abs(F.col("pred_units") - F.col("unit_sales"))) / F.sum("unit_sales"))
            .alias("wape"), F.sum("unit_sales").alias("u"))
              .filter(F.col("u") > 0).orderBy("wape").toPandas())
    if len(fe):
        # Batang tegak selebar halaman, agar nama 33 kategori tetap terbaca
        fv = fe.sort_values("wape", ascending=False)
        fig, ax = plt.subplots(figsize=(6.3, 2.4))
        ax.bar(fv["family"].str.title().str.replace(r"\bIi\b", "II", regex=True), fv["wape"].clip(upper=1.5) * 100, color=C1, width=0.7)
        ax.set_ylabel("WAPE (%), dipotong 150%"); ax.set_xlim(-0.6, len(fv) - 0.4)
        ax.tick_params(axis="x", labelsize=6, rotation=90); ax.grid(axis="x", visible=False)
        ax.set_title("WAPE per kategori produk")
        _save(fig, cfg, "fig_error_by_family.png")
        stats["family_wape"] = {k: 100 * float(v) for k, v in zip(fe["family"], fe["wape"])}
        stats["best_family_err"], stats["worst_family_err"] = fe.iloc[0]["family"], fe.iloc[-1]["family"]

    if importances:
        imp = pd.DataFrame(importances[:15], columns=["fitur", "imp"])[::-1]
        fig, ax = plt.subplots(figsize=(3.3, 2.5))
        ax.barh(imp["fitur"].map(nama_fitur), imp["imp"], color=C1)
        ax.set_title("Kepentingan fitur (15 teratas)")
        _save(fig, cfg, "fig_feature_importance.png")
        stats["top_feature"], stats["second_feature"] = importances[0][0], importances[1][0]
