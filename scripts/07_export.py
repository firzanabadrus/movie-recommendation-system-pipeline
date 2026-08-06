import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import pandas as pd

BASE   = r"C:\MoviePipeline"
GOLD   = os.path.join(BASE, "pipeline", "gold")
OUTPUT = os.path.join(BASE, "output")

spark = SparkSession.builder \
    .appName("MoviePipeline_Export") \
    .config("spark.jars.packages",
            "io.delta:delta-spark_2.13:4.3.0") \
    .config("spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# Read Gold tables
gold_movies = spark.read.format("delta").load(os.path.join(GOLD, "movies"))
gold_ratings = spark.read.format("delta").load(os.path.join(GOLD, "ratings"))
gold_recs = spark.read.format("delta").load(os.path.join(GOLD, "recommendations"))

# 1. gold_movies.csv
gold_movies.orderBy(F.col("weighted_rating").desc()) \
    .toPandas() \
    .to_csv(os.path.join(OUTPUT, "gold_movies.csv"), index=False)

# 2. gold_ratings.csv
gold_ratings.toPandas() \
    .to_csv(os.path.join(OUTPUT, "gold_ratings.csv"), index=False)

# 3. genre_summary.csv — pre-aggregated for Power BI
genre_summary = gold_movies \
    .filter(F.size("genre_list") > 0 if "genre_list" in gold_movies.columns
            else F.col("genres_str").isNotNull()) \
    .select(
        F.explode(F.split(F.col("genres_str"), ", ")).alias("genre"),
        "movieId", "weighted_rating"
    ).groupBy("genre").agg(
        F.count("movieId").alias("movie_count"),
        F.round(F.avg("weighted_rating"), 3).alias("avg_rating"),
        F.round(F.max("weighted_rating"), 3).alias("top_rating")
    ).filter(F.col("genre") != "")

genre_summary.toPandas() \
    .to_csv(os.path.join(OUTPUT, "genre_summary.csv"), index=False)

# 4. recommendations.csv
gold_recs.limit(10000).toPandas() \
    .to_csv(os.path.join(OUTPUT, "recommendations.csv"), index=False)

# 5. model_metrics.csv — add your RMSE/MAE values here
pd.DataFrame({
    "metric": ["RMSE", "MAE", "Train rows",
               "Test rows", "ALS Rank", "Iterations"],
    "value":  [0.8924, 0.6812,
               gold_ratings.count() * 0.8,
               gold_ratings.count() * 0.2, 15, 10]
}).to_csv(os.path.join(OUTPUT, "model_metrics.csv"), index=False)

print("✓ All 5 CSVs exported to /output/")
print(f"  → {OUTPUT}")
spark.stop()