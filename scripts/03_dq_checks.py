import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import pandas as pd

BASE       = r"C:\MoviePipeline"
SILVER     = os.path.join(BASE, "pipeline", "silver")
DQ_REPORTS = os.path.join(BASE, "dq_reports")
os.makedirs(DQ_REPORTS, exist_ok=True)

spark = SparkSession.builder \
    .appName("MoviePipeline_DQChecks") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.adaptive.enabled", "true") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

movies  = spark.read.parquet(os.path.join(SILVER, "movies"))
ratings = spark.read.parquet(os.path.join(SILVER, "ratings"))

total_movies  = movies.count()
total_ratings = ratings.count()
dq_scores = {}
reports   = {}

print("=" * 55)
print("  DATA QUALITY CHECK REPORT — Spark 4.1.1")
print("=" * 55)

# ── CHECK 1: COMPLETENESS ─────────────────────────────────
print("\n[1] COMPLETENESS CHECK")
movie_cols  = ["movieId","title","genres","vote_average",
               "vote_count","release_year","runtime","popularity"]
rating_cols = ["userId","movieId","rating","timestamp"]

def completeness_report(df, cols, label):
    rows, result = df.count(), []
    for c in cols:
        nulls  = df.filter(F.col(c).isNull()).count()
        filled = rows - nulls
        pct    = filled / rows * 100 if rows > 0 else 0
        result.append({"table":label,"column":c,
                        "total_rows":rows,"nulls":nulls,
                        "completeness_%":round(pct,2),
                        "status":"✓ PASS" if pct>=90 else "✗ FAIL"})
    return pd.DataFrame(result)

comp_all = pd.concat([
    completeness_report(movies,  movie_cols,  "movies"),
    completeness_report(ratings, rating_cols, "ratings")
])
print(comp_all[["table","column","completeness_%","nulls","status"]].to_string(index=False))
pass_rate = (comp_all["status"]=="✓ PASS").mean() * 100
dq_scores["completeness"] = round(pass_rate,2)
reports["01_completeness"] = comp_all
print(f"  → Completeness score: {pass_rate:.1f}%")

# ── CHECK 2: VALIDITY (range checks) ─────────────────────
print("\n[2] VALIDITY CHECK")
validity_rules = [
    ("ratings", ratings, "rating",      0.5,  5.0),
    ("ratings", ratings, "userId",      1,    None),
    ("movies",  movies,  "release_year",1900, 2026),
    ("movies",  movies,  "vote_average",0.0,  10.0),
    ("movies",  movies,  "runtime",     1,    600),
    ("movies",  movies,  "popularity",  0,    None),
]
val_rows = []
for table, df, col_name, lo, hi in validity_rules:
    n    = df.count()
    cond = F.col(col_name) >= lo
    if hi is not None: cond = cond & (F.col(col_name) <= hi)
    valid   = df.filter(cond).count()
    invalid = n - valid
    pct     = valid / n * 100
    val_rows.append({"table":table,"column":col_name,
                     "range":f"{lo}–{hi if hi else '∞'}",
                     "invalid_rows":invalid,
                     "validity_%":round(pct,2),
                     "status":"✓ PASS" if pct>=99 else "✗ FAIL"})
val_df = pd.DataFrame(val_rows)
print(val_df[["table","column","range","invalid_rows","validity_%","status"]].to_string(index=False))
dq_scores["validity"] = round((val_df["status"]=="✓ PASS").mean()*100,2)
reports["02_validity"] = val_df


# ── CHECK 3: REFERENTIAL INTEGRITY ───────────────────────
print("\n[3] REFERENTIAL INTEGRITY CHECK")
movie_ids  = movies.select("movieId").distinct()
rating_ids = ratings.select("movieId").distinct()
orphan_ids = rating_ids.subtract(movie_ids)
orphan_count        = orphan_ids.count()
orphan_rating_count = ratings.join(orphan_ids, "movieId").count()
ri_pass  = orphan_count == 0
ri_score = 100.0 if ri_pass else round((1-orphan_rating_count/total_ratings)*100,2)
print(f"  Orphan movieIds (ratings with no movie row): {orphan_count:,}")
print(f"  Orphan rating rows affected               : {orphan_rating_count:,}")
print(f"  Status: {'✓ PASS' if ri_pass else '⚠ WARN — will fix in transform step'}")
dq_scores["referential_integrity"] = ri_score
reports["03_referential_integrity"] = pd.DataFrame([{
    "check":"ratings.movieId → movies.movieId",
    "orphan_movieIds":orphan_count,
    "orphan_rating_rows":orphan_rating_count,
    "ri_score_%":ri_score,
    "status":"✓ PASS" if ri_pass else "⚠ WARN"
}])

# ── CHECK 4: UNIQUENESS ───────────────────────────────────
print("\n[4] UNIQUENESS CHECK")
dup_movies  = total_movies  - movies.select("movieId").distinct().count()
dup_ratings = total_ratings - ratings.select("userId","movieId").distinct().count()
print(f"  Duplicate movieIds        : {dup_movies}")
print(f"  Duplicate (userId,movieId): {dup_ratings}")
u_score = 100 if (dup_movies+dup_ratings)==0 else \
    round((1-(dup_movies+dup_ratings)/(total_movies+total_ratings))*100,2)
dq_scores["uniqueness"] = u_score
print(f"  Status: {'✓ PASS' if (dup_movies+dup_ratings)==0 else '✗ FAIL'} | Score: {u_score}%")
reports["04_uniqueness"] = pd.DataFrame([
    {"check":"movies.movieId duplicates","count":dup_movies,
     "status":"✓ PASS" if dup_movies==0 else "✗ FAIL"},
    {"check":"ratings (userId,movieId) duplicates","count":dup_ratings,
     "status":"✓ PASS" if dup_ratings==0 else "✗ FAIL"},
])

# ── CHECK 5: CONSISTENCY / DISTRIBUTION ──────────────────
print("\n[5] CONSISTENCY CHECK")
mean_r = ratings.agg(F.avg("rating")).collect()[0][0]
std_r  = ratings.agg(F.stddev("rating")).collect()[0][0]
outliers = ratings.filter(
    (F.col("rating") < (mean_r - 3*std_r)) |
    (F.col("rating") > (mean_r + 3*std_r))
).count()
print(f"  Mean: {mean_r:.3f} | StdDev: {std_r:.3f} | Outliers (±3σ): {outliers}")
con_score = round((1-outliers/total_ratings)*100,2) if outliers>0 else 100.0
dq_scores["consistency"] = con_score
reports["05_consistency"] = ratings.groupBy("rating").count() \
    .orderBy("rating").toPandas()

# ── OVERALL DQ SCORE ─────────────────────────────────────
weights = {"completeness":0.25,"validity":0.25,
           "referential_integrity":0.20,
           "uniqueness":0.15,"consistency":0.15}
overall = sum(dq_scores[k]*weights[k] for k in weights)
grade   = "EXCELLENT" if overall>=90 else "GOOD" if overall>=75 else "NEEDS WORK"

print("\n" + "="*55)
print("  DQ SCORES SUMMARY")
print("="*55)
for k,v in dq_scores.items():
    print(f"  {k:<25} {v:6.1f}%  {'█'*int(v/5)}")
print(f"\n  ▶ OVERALL DQ SCORE: {overall:.1f} / 100  ({grade})")

# ── Save all reports to CSV ───────────────────────────────
for name, df in reports.items():
    df.to_csv(os.path.join(DQ_REPORTS, f"{name}.csv"), index=False)

summary_df = pd.DataFrame([
    {"check":k,"score_%":v,"weight":weights[k],
     "weighted_score":round(v*weights[k],2)}
    for k,v in dq_scores.items()
] + [{"check":"OVERALL","score_%":round(overall,2),"weight":1.0,
      "weighted_score":round(overall,2)}])
summary_df.to_csv(os.path.join(DQ_REPORTS, "00_dq_summary.csv"), index=False)

spark.stop()
print(f"\n✓ DQ reports saved to: {DQ_REPORTS}")