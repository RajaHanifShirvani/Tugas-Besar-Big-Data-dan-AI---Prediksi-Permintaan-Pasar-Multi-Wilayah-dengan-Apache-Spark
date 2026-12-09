#!/usr/bin/env bash
# Mengunduh & mengekstrak dataset "Store Sales - Time Series Forecasting" dari Kaggle ke data/raw
# Prasyarat: file kaggle.json di ~/.kaggle/ (atau env KAGGLE_USERNAME/KAGGLE_KEY) dan sudah
# menekan "Join Competition" di https://www.kaggle.com/competitions/store-sales-time-series-forecasting
set -euo pipefail
DEST="${1:-data/raw}"
mkdir -p "$DEST"
kaggle competitions download -c store-sales-time-series-forecasting -p "$DEST"
cd "$DEST"
unzip -o store-sales-time-series-forecasting.zip
rm -f store-sales-time-series-forecasting.zip test.csv sample_submission.csv
ls -lh
