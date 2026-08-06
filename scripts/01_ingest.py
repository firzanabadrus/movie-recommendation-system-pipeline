import os
from pyspark.sql import SparkSession

BASE   = r"C:\MoviePipeline"
DATA   = os.path.join(BASE, "data")
BRONZE = os.path.join(BASE, "pipeline", "bronze")

spark = SparkSession.builder \
    .appName("MoviePipeline_Ingest") \
    .config("spark.jars.packages",
            "io.delta:delta-spark_2.13:4.3.0") \
    .config("spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print(f"Spark {spark.version} started")



# ── Read raw CSVs ─────────────────────────────────────
movies_raw = spark.read.csv(
    os.path.join(DATA, "movies_metadata.csv"),
    header=True, inferSchema=True,
    multiLine=True, escape='"'
)

ratings_raw = spark.read.csv(
    os.path.join(DATA, "ratings_small.csv"),
    header=True, inferSchema=True
)

keywords_raw = spark.read.csv(
    os.path.join(DATA, "keywords.csv"),
    header=True, inferSchema=True
)

credits_raw = spark.read.csv(
    os.path.join(DATA, "credits.csv"),
    header=True, inferSchema=True
)

print(f"Movies  : {movies_raw.count():,} rows, {len(movies_raw.columns)} cols")
print(f"Ratings : {ratings_raw.count():,} rows")
print(f"Keywords: {keywords_raw.count():,} rows")
print(f"Credits : {credits_raw.count():,} rows")
movies_raw.printSchema()


# ── Write Bronze (raw, unchanged) ─────────────────────
movies_raw.write.mode("overwrite").parquet(
    os.path.join(BRONZE, "movies"))

ratings_raw.write.mode("overwrite").parquet(
    os.path.join(BRONZE, "ratings"))

keywords_raw.write.mode("overwrite").parquet(
    os.path.join(BRONZE, "keywords"))

credits_raw.write.mode("overwrite").parquet(
    os.path.join(BRONZE, "credits"))

print("✓ Bronze layer saved.")
spark.stop()