"""Q3 ingestion with Spark. Run: python q3/ingest.py <trip_parquet_dir> <noaa_csv>"""
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "processed")
os.makedirs(OUT, exist_ok=True)
MIN_S, MAX_S = 60, 24 * 3600          # Citi Bike drops trips under 60 s; longer than a day = lost bike


def main(trip_dir, noaa_csv):
    spark = (SparkSession.builder.master("local[*]").appName("q3-citibike")
             .config("spark.driver.memory", "3g").config("spark.sql.shuffle.partitions", "32")
             .config("spark.ui.enabled", "false").config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    files = sorted(os.path.join(trip_dir, f) for f in os.listdir(trip_dir) if f.endswith(".parquet"))
    t0 = time.time()
    raw = (spark.read.parquet(*files)
           .select("ride_id", "rideable_type", "started_at", "ended_at", "start_station_id", "start_station_name",
                   "end_station_id", "end_station_name", "member_casual")
           .withColumn("dur_s", F.col("ended_at").cast("timestamp").cast("long") - F.col("started_at").cast("timestamp").cast("long"))
           .withColumn("month", F.date_format("started_at", "yyyy-MM")))
    # validation rules, first match wins; duplicates of ride_id after that
    rule = (F.when(F.col("ride_id").isNull(), "missing_ride_id")
            .when(F.col("started_at").isNull() | F.col("ended_at").isNull(), "missing_timestamp")
            .when(F.col("dur_s") < 0, "ends_before_start")
            .when(F.col("dur_s") < MIN_S, "under_60s")
            .when(F.col("dur_s") > MAX_S, "over_24h")
            .when(~F.col("member_casual").isin("member", "casual"), "invalid_rider_type")
            .when(F.col("start_station_id").isNull(), "missing_start_station"))
    df = raw.withColumn("violation", rule)
    dup = F.row_number().over(Window.partitionBy("ride_id").orderBy("started_at"))
    df = df.withColumn("violation", F.when(F.col("violation").isNull() & (dup > 1), "duplicate_ride_id")
                       .otherwise(F.col("violation"))).cache()
    counts = {r["violation"] or "valid": r["count"] for r in df.groupBy("violation").count().collect()}
    json.dump(counts, open(os.path.join(OUT, "quarantine_counts.json"), "w"), indent=1)
    valid = df.filter(F.col("violation").isNull())
    # station x month
    starts = (valid.groupBy("start_station_id", "month")
              .agg(F.count("*").alias("starts"),
                   F.avg((F.col("member_casual") == "member").cast("double")).alias("member_share"),
                   F.avg((F.col("rideable_type") == "electric_bike").cast("double")).alias("ebike_share"),
                   F.expr("percentile_approx(dur_s, 0.5, 10000)").alias("median_s"))
              .withColumnRenamed("start_station_id", "station_id"))
    ends = (valid.filter(F.col("end_station_id").isNotNull()).groupBy("end_station_id", "month")
            .agg(F.count("*").alias("ends")).withColumnRenamed("end_station_id", "station_id"))
    names = (valid.groupBy("start_station_id", "month", "start_station_name").count()
             .withColumn("r", F.row_number().over(Window.partitionBy("start_station_id", "month")
                                                  .orderBy(F.desc("count"))))
             .filter("r = 1").select(F.col("start_station_id").alias("station_id"), "month",
                                     F.col("start_station_name").alias("name")))
    sm = starts.join(ends, ["station_id", "month"], "left").join(names, ["station_id", "month"], "left") \
               .fillna({"ends": 0}).toPandas()
    sm["median_min"] = (sm["median_s"] / 60).round(1)
    sm = sm.drop(columns="median_s").sort_values(["station_id", "month"])
    sm.to_parquet(os.path.join(OUT, "station_month.parquet"), index=False)
    hist = (sm.groupby(["station_id", "name"])["month"].agg(["min", "max", "count"]).reset_index()
            .rename(columns={"min": "first_month", "max": "last_month", "count": "months"}))
    hist.to_csv(os.path.join(OUT, "station_names.csv"), index=False)
    # days + weather
    days = (valid.groupBy(F.to_date("started_at").alias("date"))
            .agg(F.count("*").alias("trips"),
                 F.avg((F.col("member_casual") == "member").cast("double")).alias("member_share"))
            .toPandas())
    import pandas as pd
    w = pd.read_csv(noaa_csv)
    w["date"] = pd.to_datetime(w["DATE"]).dt.date
    days = days.merge(w[["date", "TMAX", "TMIN", "PRCP", "SNOW"]], on="date", how="left").sort_values("date")
    days.to_csv(os.path.join(OUT, "days.csv"), index=False)
    log = {m: dict(rows=int(g["starts"].sum()),
                   content_hash=hashlib.sha256(g.sort_values("station_id").to_csv(index=False).encode()).hexdigest()[:16])
           for m, g in sm.groupby("month")}
    json.dump(dict(months=log, seconds=round(time.time() - t0, 1), files=[os.path.basename(f) for f in files]),
              open(os.path.join(OUT, "ingest_log.json"), "w"), indent=1)
    print(counts, len(sm), "station-months", len(days), "days", round(time.time() - t0, 1), "s")
    spark.stop()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
