import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, IntegerType, StringType

BASE   = r"C:\MoviePipeline"
BRONZE = os.path.join(BASE, "pipeline", "bronze")
SILVER = os.path.join(BASE, "pipeline", "silver")

spark = SparkSession.builder \
    .appName("MoviePipeline_Clean") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
# No Delta JAR needed here — reading/writing plain Parquet

movies_b  = spark.read.parquet(os.path.join(BRONZE, "movies"))
ratings_b = spark.read.parquet(os.path.join(BRONZE, "ratings"))


# ── Check nulls in key columns ─────────────────────────
key_cols = ["id", "title", "genres",
            "vote_average", "vote_count",
            "release_date", "runtime"]

string_cols = {"title", "genres", "release_date"}  # id/vote_average/vote_count/runtime are numeric

null_counts = movies_b.select([
    F.count(
        F.when(
            F.col(c).isNull() | (F.col(c).cast("string") == "" if c in string_cols else F.lit(False)),
            c
        )
    ).alias(c)
    for c in key_cols
])
print("── Null audit ──")
null_counts.show()


# ── Select and clean movies ────────────────────────────
movies_clean = movies_b.select(
    F.col("id").cast(IntegerType()).alias("movieId"),
    F.col("title").cast(StringType()),
    F.col("genres").cast(StringType()),
    F.col("vote_average").cast(FloatType()),
    F.col("vote_count").cast(IntegerType()),
    F.col("release_date").cast(StringType()),
    F.col("runtime").cast(FloatType()),
    F.col("popularity").cast(FloatType()),
    F.col("overview").cast(StringType()),
    F.col("budget").cast(FloatType()),
    F.col("revenue").cast(FloatType())
) \
.filter(F.col("movieId").isNotNull()) \
.filter(F.col("title").isNotNull()) \
.filter(F.col("vote_count") > 10) \
.dropDuplicates(["movieId"])

print(f"✓ Movies after cleaning: {movies_clean.count():,}")

# Extract release year
movies_clean = movies_clean.withColumn(
    "release_year",
    F.substring(F.col("release_date"), 1, 4).cast(IntegerType())
).filter(F.col("release_year") >= 1900)


# ── Clean ratings ──────────────────────────────────────
ratings_clean = ratings_b.select(
    F.col("userId").cast(IntegerType()),
    F.col("movieId").cast(IntegerType()),
    F.col("rating").cast(FloatType()),
    F.col("timestamp").cast(IntegerType())
) \
.filter(F.col("rating").isNotNull()) \
.filter(F.col("rating").between(0.5, 5.0)) \
.filter(F.col("userId").isNotNull()) \
.filter(F.col("movieId").isNotNull()) \
.dropDuplicates(["userId", "movieId"])

print(f"✓ Ratings after cleaning: {ratings_clean.count():,}")
ratings_clean.describe("rating").show()

# ── Save to Silver ──────────────────────────────────────
movies_clean.write.mode("overwrite").parquet(
    os.path.join(SILVER, "movies"))
ratings_clean.write.mode("overwrite").parquet(
    os.path.join(SILVER, "ratings"))

print("✓ Silver layer (cleaned) saved.")
spark.stop()