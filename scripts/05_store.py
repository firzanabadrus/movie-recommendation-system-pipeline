import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE   = r"C:\MoviePipeline"
SILVER = os.path.join(BASE, "pipeline", "silver")
GOLD   = os.path.join(BASE, "pipeline", "gold")

spark = (
    SparkSession.builder
    .appName("MoviePipeline_Store")
    .config("spark.jars.packages", "io.delta:delta-spark_2.13:4.3.0")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

movies_s  = spark.read.parquet(os.path.join(SILVER, "movies_enriched"))
ratings_s = spark.read.parquet(os.path.join(SILVER, "ratings"))

# ── Gold movies table ──────────────────────────────────
gold_movies = movies_s.select(
    "movieId", "title", "release_year", "genres_str",
    "weighted_rating", "avg_rating", "rating_count",
    "runtime", "popularity", "overview"
).filter(
    F.col("rating_count").isNotNull() &
    (F.col("rating_count") >= 5)
)

gold_movies.write.format("delta") \
    .mode("overwrite") \
    .save(os.path.join(GOLD, "movies"))

# ── Gold ratings table ─────────────────────────────────
ratings_s.write.format("delta") \
    .mode("overwrite") \
    .save(os.path.join(GOLD, "ratings"))

print(f"✓ Gold movies: {gold_movies.count():,}")
print(f"✓ Gold ratings: {ratings_s.count():,}")


