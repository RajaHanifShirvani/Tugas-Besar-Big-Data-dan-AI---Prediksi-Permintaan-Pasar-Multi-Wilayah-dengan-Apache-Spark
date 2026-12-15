"""Menulis angka hasil pipeline ke report/results_values.tex agar laporan LaTeX
selalu sinkron dengan hasil eksekusi terakhir."""
import json
import os


def _tex(v):
    s = str(v)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")]:
        s = s.replace(a, b)
    return s


def _num(v, d=0):
    if v is None:
        return "--"
    if d == 0:
        return f"{int(round(v)):,}".replace(",", ".")  # format Indonesia: 1.234.567
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def write_values(stats, results, cfg):
    by = {r["model"]: r for r in results}
    best = by[stats["best_model"]]
    base = by[stats["strong_baseline"]]
    v = {
        "RawRows": _num(stats.get("raw_rows")),
        "LoadedRows": _num(stats.get("loaded_rows")),
        "NegRows": _num(stats.get("negative_sales_rows")),
        "NullPromoRows": _num(stats.get("null_promo_rows")),
        "DropRows": _num(stats.get("dropped_null_dup_rows")),
        "Rows": _num(stats.get("n_rows")),
        "TrainRows": _num(stats.get("train_rows")),
        "TestRows": _num(stats.get("test_rows")),
        "RawStart": stats.get("raw_start", "--"), "RawEnd": stats.get("raw_end", "--"),
        "ZeroRows": _num(stats.get("zero_sales_rows")),
        "Stores": _num(stats.get("n_stores")), "Series": _num(stats.get("n_series")),
        "Cities": _num(stats.get("n_cities")), "States": _num(stats.get("n_states")),
        "Families": _num(stats.get("n_families")),
        "TotalUnits": _num(stats.get("total_units")),
        "StartDate": cfg.start_date, "EndDate": cfg.end_date, "TestStart": cfg.test_start,
        "TestDays": str(cfg.test_days),
        "TopState": _tex(stats.get("top_state")), "TopStateShare": _num(stats.get("top_state_share"), 1),
        "TopStateStores": _num(stats.get("top_state_stores")),
        "TopFamily": _tex(stats.get("top_family")),
        "PeakDow": stats.get("peak_dow"), "LowDow": stats.get("low_dow"),
        "PeakLowRatio": _num(stats.get("peak_low_ratio"), 1),
        "PromoLift": _num(stats.get("promo_lift"), 1), "PromoShare": _num(stats.get("promo_share"), 1),
        "SkewRaw": _num(stats.get("skew_raw"), 2), "SkewLog": _num(stats.get("skew_log"), 2),
        "BestModel": _tex(stats["best_model"]),
        "BestRmsle": _num(best["rmsle"], 4), "BestNwrmsle": _num(best["nwrmsle"], 4),
        "BestMae": _num(best["mae"], 2), "BestWape": _num(100 * best["wape"], 1),
        "BestRsq": _num(best["r2"], 3),
        "BaseRmsle": _num(base["rmsle"], 4),
        "StrongBase": _tex(stats["strong_baseline"]),
        "BaseWape": _num(100 * base["wape"], 1),
        "Improve": _num(100 * (1 - best["rmsle"] / base["rmsle"]), 1),
        "ZeroStructural": _num(stats.get("zero_structural_rows")),
        "ZeroDemand": _num(stats.get("zero_demand_rows")),
        "NoHistory": _num(stats.get("no_history_rows")),
        "ExcludedRows": _num(stats.get("excluded_rows")),
        "ReadSeconds": _num(stats.get("read_seconds")), "PrepSeconds": _num(stats.get("prep_seconds")),
        "TotalMinutes": _num((stats.get("total_seconds") or 0) / 60, 1),
        "DailyTotalErr": _num(stats.get("daily_total_error"), 1),
        "BestStateErr": _tex(stats.get("best_state_err")),
        "WorstStateErr": _tex(stats.get("worst_state_err")),
        "BestFamilyErr": _tex(stats.get("best_family_err")),
        "WorstFamilyErr": _tex(stats.get("worst_family_err")),
        "TopFeature": _tex(stats.get("top_feature")),
        "SecondFeature": _tex(stats.get("second_feature")),
    }
    lines = ["% FILE INI DIBUAT OTOMATIS oleh run_pipeline.py -- jangan diedit manual.",
             r"\def\resultsready{1}"]
    lines += [rf"\newcommand{{\val{k}}}{{{val}}}" for k, val in v.items()]

    rows = []
    for r in results:
        name = _tex(r["model"])
        if r["model"] == stats["best_model"]:
            name = rf"\textbf{{{name}}}"
        rows.append(f"{name} & {_num(r['rmsle'], 4)} & {_num(r['nwrmsle'], 4)} & "
                    f"{_num(r['mae'], 2)} & {_num(100 * r['wape'], 1)} & {_num(r['r2'], 3)} & "
                    f"{_num(r['train_seconds'], 0)} \\\\")
    lines.append(r"\newcommand{\valMetricRows}{" + "\n".join(rows) + "}")

    path = os.path.join(cfg.report_dir, "results_values.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(cfg.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=str)
    print(f"[report] nilai hasil ditulis ke {path}")
