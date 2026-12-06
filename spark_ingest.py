"""Q1 ingestion with Spark: schemas, validation and quarantine, chunking with mapInPandas, Parquet."""
import os
import sys

import pandas as pd
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

import hw5lib as H
import northbeam as N

ARTICLE_SCHEMA = T.StructType([
    T.StructField("article_id", T.StringType()), T.StructField("version", T.IntegerType()),
    T.StructField("title", T.StringType()), T.StructField("category", T.StringType()),
    T.StructField("body", T.StringType()), T.StructField("effective_date", T.StringType()),
    T.StructField("status", T.StringType()), T.StructField("source", T.StringType())])
TICKET_SCHEMA = T.StructType([T.StructField(c, T.StringType()) for c in
                              ["ticket_id", "created_at", "category", "customer_message", "agent_reply"]])
CHUNK_SCHEMA = T.StructType([T.StructField(c, T.IntegerType() if c == "version" else T.StringType())
                             for c in N.CHUNK_COLS])


def spark_session():
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (SparkSession.builder.master("local[2]").appName("hw5")
             .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "4")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_raw(spark):
    arts = spark.read.schema(ARTICLE_SCHEMA).json(os.path.join(H.DATA_DIR, "kb_articles.jsonl"))
    tix = (spark.read.option("header", True).option("multiLine", True).option("escape", '"')
           .schema(TICKET_SCHEMA).csv(os.path.join(H.DATA_DIR, "tickets.csv")))
    return arts, tix


def validate_articles(raw):
    """Row rules in a fixed order, then duplicate keys. Returns (valid, quarantine)."""
    norm = lambda c: F.lower(F.trim(F.col(c)))
    df = raw.withColumn("eff", F.to_date("effective_date", "yyyy-MM-dd"))
    rule = (F.when(F.col("article_id").isNull() | (F.trim("article_id") == ""), "missing_article_id")
            .when(F.col("version").isNull(), "missing_version")
            .when(F.col("body").isNull() | (F.trim("body") == ""), "empty_body")
            .when(F.col("eff").isNull() | (F.date_format("eff", "yyyy-MM-dd") != F.col("effective_date"))
                  | (F.year("eff") < 2000) | (F.year("eff") > 2100), "invalid_date")
            .when(~norm("status").isin(*N.VALID_STATUS), "invalid_status")
            .when(~norm("category").isin(*N.VALID_CATEGORY), "invalid_category")
            .when(~norm("source").isin(*N.VALID_SOURCE), "invalid_source"))
    df = df.withColumn("violation", rule)
    for c in ("status", "category", "source"):
        df = df.withColumn(c, F.when(F.col("violation").isNull(), norm(c)).otherwise(F.col(c)))
    df = df.withColumn("_h", F.sha2(F.concat_ws("|", *[F.coalesce(F.col(c).cast("string"), F.lit("None"))
                                                         for c in N.ARTICLE_FIELDS]), 256))
    ok = F.col("violation").isNull()
    key = Window.partitionBy("article_id", "version")
    n_var = F.size(F.collect_set(F.when(ok, F.col("_h"))).over(key))
    copy_no = F.row_number().over(Window.partitionBy("article_id", "version", "_h").orderBy(F.lit(1)))
    df = (df.withColumn("_nvar", n_var).withColumn("_copy", copy_no)
          .withColumn("violation", F.when(ok & (F.col("_nvar") > 1), "duplicate_key_conflict")
                      .when(ok & (F.col("_copy") > 1), "duplicate_exact").otherwise(F.col("violation"))))
    cols = N.ARTICLE_FIELDS
    valid = df.filter(F.col("violation").isNull()).select(*cols)
    quarantine = df.filter(F.col("violation").isNotNull()).select(*cols, "violation")
    return valid, quarantine


def validate_tickets(raw):
    ts = F.to_timestamp("created_at", "yyyy-MM-dd'T'HH:mm:ss'Z'")
    rule = (F.when(~F.col("ticket_id").rlike(r"^T-\d+$") | F.col("ticket_id").isNull(), "missing_ticket_id")
            .when(F.col("customer_message").isNull() | (F.trim("customer_message") == ""), "empty_message")
            .when(ts.isNull(), "invalid_date")
            .when(~F.lower(F.trim("category")).isin(*N.TICKET_CATEGORY), "invalid_category"))
    df = raw.withColumn("violation", rule)
    first = F.row_number().over(Window.partitionBy("ticket_id").orderBy("created_at"))
    df = df.withColumn("violation", F.when(F.col("violation").isNull() & (first > 1), "duplicate_ticket_id")
                       .otherwise(F.col("violation")))
    return (df.filter(F.col("violation").isNull()).drop("violation"),
            df.filter(F.col("violation").isNotNull()))


def _articles_to_chunks(batches):
    for p in batches:
        yield pd.DataFrame([c for r in p.to_dict("records") for c in N.chunk_article(r)], columns=N.CHUNK_COLS)


def _tickets_to_chunks(batches):
    for p in batches:
        yield pd.DataFrame([c for r in p.to_dict("records") for c in N.chunk_ticket(r)], columns=N.CHUNK_COLS)


def build_chunks(valid_articles, valid_tickets):
    """Cleaning, masking and chunking run on the executors through mapInPandas."""
    return (valid_articles.mapInPandas(_articles_to_chunks, CHUNK_SCHEMA)
            .unionByName(valid_tickets.mapInPandas(_tickets_to_chunks, CHUNK_SCHEMA)))


def write_parquet(chunks_sdf, out_dir):
    chunks_sdf.write.mode("overwrite").partitionBy("category").parquet(out_dir)
    return sorted((d.split("=")[1], len(pd.read_parquet(os.path.join(out_dir, d))))
                  for d in os.listdir(out_dir) if d.startswith("category="))
