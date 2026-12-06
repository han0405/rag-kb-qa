#!/usr/bin/env bash
# Download the Mini-Project source data. The Citi Bike Data Sharing Policy (citibikenyc.com/data-sharing-policy)
# allows use for any lawful purpose and forbids redistribution as a stand-alone dataset, so the files are not included.
# NOAA GHCN-Daily (station USW00094728, Central Park) has no use restriction; cite doi:10.7289/V5D21VHZ.
#
#   bash q3/download_data.sh            -> q3/data/raw/citibike_csv/YYYYMM/*.csv, q3/data/raw/noaa.csv
#   python q3/to_parquet.py             -> q3/data/raw/citibike_parquet/YYYYMM.parquet
#   python q3/ingest.py q3/data/raw/citibike_parquet q3/data/raw/noaa.csv
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw/citibike_csv
for m in 202510 202511 202512 202601 202602 202603 202604 202605 202606 202607 202608 202609; do
  f="${m}-citibike-tripdata.zip"
  [ -f "data/raw/$f" ] || curl -fsSL -o "data/raw/$f" "https://s3.amazonaws.com/tripdata/$f"
  mkdir -p "data/raw/citibike_csv/$m"
  unzip -q -o -j "data/raw/$f" '*.csv' -d "data/raw/citibike_csv/$m"
done
curl -fsSL -o data/raw/noaa.csv \
  "https://www.ncei.noaa.gov/access/services/data/v1?dataset=daily-summaries&stations=USW00094728&startDate=2025-10-01&endDate=2026-09-30&dataTypes=PRCP,SNOW,SNWD,TMAX,TMIN,AWND&units=metric&format=csv"
