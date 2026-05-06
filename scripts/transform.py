from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pathlib import Path

RAW_DIR = Path("data/raw")
STAGING_DIR = Path("data/staging")
CURATED_DIR = Path("data/curated")

STAGING_DIR.mkdir(parents=True, exist_ok=True)
CURATED_DIR.mkdir(parents=True, exist_ok=True)

def create_spark_session():
    spark = SparkSession.builder \
        .appName("SportsTransform") \
        .master("local[*]") \
        .config("spark.driver.memory", "2g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

def load_games(spark, raw_dir: Path):
    print("Loading games...")
    files = list(raw_dir.glob("games_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No games parquet files found in {raw_dir}")
    latest = max(files, key=lambda f: f.stat().st_mtime)
    print(f"Reading: {latest}")
    return spark.read.parquet(str(latest))

def select_and_clean(df):
    print("Selecting and cleaning columns...")
    df = df.select(
        "game_id", "season", "week",
        "home_team", "away_team",
        "home_score", "away_score",
        "home_qb_name", "away_qb_name",
        "home_coach", "away_coach",
        "div_game", "surface", "roof",
        "temp", "wind",
        "total_line", "home_moneyline",
        "away_moneyline", "home_spread_odds",
        "away_spread_odds"
    )

    df = df.withColumn("temp", F.coalesce(F.col("temp"), F.lit(65))) \
           .withColumn("wind", F.coalesce(F.col("wind"), F.lit(0))) \
           .withColumn("surface", F.coalesce(F.col("surface"), F.lit("unknown"))) \
           .withColumn("roof", F.coalesce(F.col("roof"), F.lit("unknown")))

    df = df.filter(
        F.col("home_score").isNotNull() &
        F.col("away_score").isNotNull()
    )

    return df

def add_target(df):
    print("Adding target variable...")
    df = df.withColumn(
        "home_win",
        F.when(F.col("home_score") > F.col("away_score"), 1).otherwise(0)
    )
    df = df.withColumn(
        "total_points",
        F.col("home_score") + F.col("away_score")
    )
    return df

def add_rolling_features(df):
    print("Engineering rolling features...")

    df = df.withColumn("game_date", F.col("week").cast("int"))

    home = df.select(
        F.col("game_id"),
        F.col("season"),
        F.col("week"),
        F.col("home_team").alias("team"),
        F.col("home_score").alias("pts_scored"),
        F.col("away_score").alias("pts_allowed"),
        F.col("home_win").alias("win")
    )

    away = df.select(
        F.col("game_id"),
        F.col("season"),
        F.col("week"),
        F.col("away_team").alias("team"),
        F.col("away_score").alias("pts_scored"),
        F.col("home_score").alias("pts_allowed"),
        (1 - F.col("home_win")).alias("win")
    )

    team_games = home.union(away)

    window = Window.partitionBy("team") \
                   .orderBy("season", "week") \
                   .rowsBetween(-5, -1)

    team_games = team_games \
        .withColumn("avg_pts_scored_last5",
                    F.avg("pts_scored").over(window)) \
        .withColumn("avg_pts_allowed_last5",
                    F.avg("pts_allowed").over(window)) \
        .withColumn("win_pct_last5",
                    F.avg("win").over(window))

    home_features = team_games.select(
        "game_id",
        F.col("team").alias("home_team"),
        F.col("avg_pts_scored_last5").alias("home_avg_pts_scored_last5"),
        F.col("avg_pts_allowed_last5").alias("home_avg_pts_allowed_last5"),
        F.col("win_pct_last5").alias("home_win_pct_last5")
    ).filter(F.col("home_team").isNotNull())

    away_features = team_games.select(
        "game_id",
        F.col("team").alias("away_team"),
        F.col("avg_pts_scored_last5").alias("away_avg_pts_scored_last5"),
        F.col("avg_pts_allowed_last5").alias("away_avg_pts_allowed_last5"),
        F.col("win_pct_last5").alias("away_win_pct_last5")
    ).filter(F.col("away_team").isNotNull())

    df = df.join(home_features, on=["game_id", "home_team"], how="left")
    df = df.join(away_features, on=["game_id", "away_team"], how="left")

    return df

def save(df, path: Path, name: str):
    print(f"Saving {name}...")
    pandas_df = df.toPandas()
    pandas_df.to_parquet(path / f"{name}.parquet", index=False)
    print(f"Saved {len(pandas_df)} rows to {path / name}.parquet")

def run():
    print("Starting transform...")
    spark = create_spark_session()

    df = load_games(spark, RAW_DIR)
    df = select_and_clean(df)
    df = add_target(df)

    save(df, STAGING_DIR, "games_clean")

    df = add_rolling_features(df)

    save(df, CURATED_DIR, "features")

    print("\nTransform complete.")
    print(f"Staging: {STAGING_DIR}/games_clean.parquet")
    print(f"Curated: {CURATED_DIR}/features.parquet")

    spark.stop()

if __name__ == "__main__":
    run()
