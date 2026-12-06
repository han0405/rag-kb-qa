"""Convert each month's Citi Bike CSV parts to one typed Parquet file (no rows dropped)."""
import os
import sys

import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "raw", "citibike_csv")
DST = os.path.join(HERE, "data", "raw", "citibike_parquet")
TYPES = {"ride_id": pa.string(), "rideable_type": pa.string(), "started_at": pa.timestamp("ms"),
         "ended_at": pa.timestamp("ms"), "start_station_name": pa.string(), "start_station_id": pa.string(),
         "end_station_name": pa.string(), "end_station_id": pa.string(), "start_lat": pa.float64(),
         "start_lng": pa.float64(), "end_lat": pa.float64(), "end_lng": pa.float64(), "member_casual": pa.string()}
os.makedirs(DST, exist_ok=True)
for m in sorted(os.listdir(SRC)):
    parts = [pv.read_csv(os.path.join(SRC, m, f), convert_options=pv.ConvertOptions(column_types=TYPES))
             for f in sorted(os.listdir(os.path.join(SRC, m))) if f.endswith(".csv")]
    pq.write_table(pa.concat_tables(parts, promote_options="permissive"), os.path.join(DST, f"{m}.parquet"))
    print(m, sum(p.num_rows for p in parts), file=sys.stderr)
