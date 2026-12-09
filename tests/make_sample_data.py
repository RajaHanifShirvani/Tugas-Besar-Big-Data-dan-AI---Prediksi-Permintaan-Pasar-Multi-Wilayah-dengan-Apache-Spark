"""Membuat data SINTETIS kecil berformat Kaggle "Store Sales" untuk uji cepat pipeline
(bukan untuk laporan). Pemakaian:
    python tests/make_sample_data.py data/sample
    python run_pipeline.py --data-dir data/sample --start 2017-03-01 --fast
"""
import os
import sys

import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "data/sample"
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)
states = {"Quito": "Pichincha", "Guayaquil": "Guayas", "Cuenca": "Azuay", "Ambato": "Tungurahua"}
stores = pd.DataFrame([(i + 1, c, states[c], rng.choice(list("ABCDE")), int(rng.integers(1, 18)))
                       for i, c in enumerate(list(states) * 3)],
                      columns=["store_nbr", "city", "state", "type", "cluster"])
fams = ["GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY", "BREAD/BAKERY", "BOOKS", "EGGS"]
base = {f: b for f, b in zip(fams, [900, 600, 400, 300, 250, 150, 0.2, 60])}
dates = pd.date_range("2016-12-01", "2017-08-15")
dates = dates[~((dates.month == 12) & (dates.day == 25))]          # toko tutup saat Natal
rows = []
for d in dates:
    for s in stores.store_nbr:
        for f in fams:
            promo = int(rng.poisson(3)) if rng.random() < 0.3 else 0
            mu = base[f] * (1.3 if d.dayofweek >= 5 else 1) * (1 + 0.05 * promo) * (0.6 + s / 15)
            rows.append((d.date(), s, f, float(rng.poisson(mu)) * (1.0 if f != "PRODUCE" else 1.137),
                         promo))
tr = pd.DataFrame(rows, columns=["date", "store_nbr", "family", "sales", "onpromotion"])
tr.insert(0, "id", range(len(tr)))
tr.to_csv(f"{out}/train.csv", index=False)
stores.to_csv(f"{out}/stores.csv", index=False)
pd.DataFrame({"date": ["2017-01-01", "2017-05-24", "2017-07-25", "2017-08-10"],
              "type": ["Holiday"] * 4, "locale": ["National", "National", "Local", "Regional"],
              "locale_name": ["Ecuador", "Ecuador", "Guayaquil", "Pichincha"],
              "description": ["x"] * 4, "transferred": [False] * 4}).to_csv(
    f"{out}/holidays_events.csv", index=False)
oil = pd.DataFrame({"date": dates[dates.dayofweek < 5], "dcoilwtico": 48.0})
oil.loc[oil.sample(5, random_state=0).index, "dcoilwtico"] = np.nan
oil.to_csv(f"{out}/oil.csv", index=False)
pd.DataFrame([(d.date(), s, int(rng.integers(800, 3000))) for d in dates for s in stores.store_nbr],
             columns=["date", "store_nbr", "transactions"]).to_csv(f"{out}/transactions.csv",
                                                                   index=False)
print(f"data sintetis: {len(tr):,} baris -> {out}")
