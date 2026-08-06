import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

BASE = r"C:\MoviePipeline"
GOLD = os.path.join(BASE, "pipeline", "gold")

spark = (
    SparkSession.builder
    .appName("MoviePipeline_Model")
    # Note: Ensure these packages are compatible with your Spark 4.0.0 installation
    .config("spark.jars.packages", "io.delta:delta-spark_2.13:4.3.0")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


gold_ratings = spark.read.format("delta") \
    .load(os.path.join(GOLD, "ratings"))

gold_movies = spark.read.format("delta") \
    .load(os.path.join(GOLD, "movies"))

# Restrict ALS training data to only movies that exist in gold_movies,
# so the model can never recommend a movieId with no metadata row —
# this prevents the later inner join in recommendation export from
# silently dropping recommendations.
valid_movies = gold_movies.select("movieId")
gold_ratings = gold_ratings.join(valid_movies, "movieId", "inner")

train, test = gold_ratings.randomSplit([0.8, 0.2], seed=42)
print(f"Train: {train.count():,} | Test: {test.count():,}")



# ── ALS: Alternating Least Squares ─────────────────────
# Decomposes the user-movie rating matrix into
# latent factor matrices U (users) × V (movies)

als = ALS(
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    rank=15,            # number of latent factors
    maxIter=10,         # training iterations
    regParam=0.1,       
    nonnegative=True,
    coldStartStrategy="drop"  # ignore unknown users/movies
)

print("Training ALS model...")
model = als.fit(train)  # model being trained
print("✓ Model trained.")


# ── Evaluate ───────────────────────────────────────────
predictions = model.transform(test)

evaluator_rmse = RegressionEvaluator(
    metricName="rmse", labelCol="rating",
    predictionCol="prediction"
)
evaluator_mae = RegressionEvaluator(
    metricName="mae", labelCol="rating",
    predictionCol="prediction"
)

rmse = evaluator_rmse.evaluate(predictions)
mae  = evaluator_mae.evaluate(predictions)

print(f"── Model evaluation ──")
print(f"RMSE : {rmse:.4f}  (lower = better, aim < 1.0)")
print(f"MAE  : {mae:.4f}  (lower = better)")


# ── Generate recommendations ───────────────────────────
user_recs = model.recommendForAllUsers(10)

gold_movies = spark.read.format("delta") \
    .load(os.path.join(GOLD, "movies"))

user_recs_flat = user_recs.select(
    "userId",
    F.explode("recommendations").alias("rec")
).select(
    "userId",
    F.col("rec.movieId").alias("movieId"),
    F.round(F.col("rec.rating"), 2).alias("predicted_rating")
)

final_recs = user_recs_flat.join(
    gold_movies.select("movieId", "title", "genres_str",
                       "weighted_rating"),
    "movieId"
).orderBy("userId", F.col("predicted_rating").desc())

print("── Sample: top 5 recs for user 1 ──")
final_recs.filter(F.col("userId") == 1) \
    .select("title", "genres_str", "predicted_rating") \
    .show(5, truncate=40)

# ── Save to Gold layer ─────────────────────────────────
final_recs.write.format("delta") \
    .mode("overwrite") \
    .save(os.path.join(GOLD, "recommendations"))

model.save(os.path.join(GOLD, "als_model"))
print("✓ Recommendations and model saved.")
spark.stop()