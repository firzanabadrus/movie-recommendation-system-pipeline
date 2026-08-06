import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE   = r"C:\MoviePipeline"
SILVER = os.path.join(BASE, "pipeline", "silver")

spark = SparkSession.builder \
    .appName("MoviePipeline_Transform") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

movies  = spark.read.parquet(os.path.join(SILVER, "movies"))
ratings = spark.read.parquet(os.path.join(SILVER, "ratings"))

# ── Fix orphan ratings flagged by DQ check 3 ─────────────
# Inner join keeps only ratings with a matching movie row
valid_movie_ids = movies.select("movieId")
ratings = ratings.join(valid_movie_ids, "movieId", "inner")
print(f"Ratings after RI fix: {ratings.count():,}")

# ── Parse genre names from JSON-like string ─────────────
movies = movies.withColumn(
    "genre_list",
    F.regexp_extract_all(
        F.col("genres"),
        F.lit("'name':\\s*'([^']+)'")
    )
).withColumn(
    "genres_str",
    F.array_join(F.col("genre_list"), ", ")
)

movies.select("title", "genres_str").show(5, truncate=50)


# ── Weighted rating: WR = (v/v+m)*R + (m/v+m)*C ──────────
# C = mean rating across all movies
# m = minimum votes required (threshold = 50)
# v = number of votes for a movie
# R = average rating for a movie

C = ratings.agg(F.avg("rating")).collect()[0][0]
m = 50

movie_stats = ratings.groupBy("movieId").agg(
    F.avg("rating").alias("avg_rating"),
    F.count("rating").alias("rating_count")
)

movies_enriched = movies.join(movie_stats, "movieId", "left")

movies_enriched = movies_enriched.withColumn(
    "weighted_rating",
    F.round(
        (F.col("rating_count") / (F.col("rating_count") + m))
        * F.col("avg_rating")
        + (F.lit(m) / (F.col("rating_count") + m)) * F.lit(C),
        3
    )
)

print("── Top 10 movies by weighted rating ──")
movies_enriched \
    .filter(F.col("rating_count") >= 50) \
    .orderBy(F.col("weighted_rating").desc()) \
    .select("title", "avg_rating", "rating_count", "weighted_rating") \
    .show(10, truncate=40)



movies_enriched.write.mode("overwrite").parquet(
    os.path.join(SILVER, "movies_enriched"))

ratings.write.mode("overwrite") \
    .partitionBy("userId") \
    .parquet(os.path.join(SILVER, "ratings_partitioned"))

print("✓ Silver enriched layer saved.")
spark.stop()