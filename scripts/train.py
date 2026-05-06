import os
import pandas as pd
from pathlib import Path
from datetime import datetime

import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sqlalchemy import create_engine, text

CURATED_DIR = Path("data/curated")
MLFLOW_URI = os.getenv("MLFLOW_URI", "http://localhost:5001")
DB_URI = os.getenv("DB_URI", "postgresql+psycopg2://admin:password@localhost:5432/sports_db")
EXPERIMENT = "nfl_game_prediction"

FEATURE_COLS = [
    "home_avg_pts_scored_last5",
    "home_avg_pts_allowed_last5",
    "home_win_pct_last5",
    "away_avg_pts_scored_last5",
    "away_avg_pts_allowed_last5",
    "away_win_pct_last5",
    "div_game",
    "temp",
    "wind",
    "total_line",
]
TARGET = "home_win"


def load_features():
    df = pd.read_parquet(CURATED_DIR / "features.parquet")
    df = df.dropna(subset=FEATURE_COLS + [TARGET])
    df["div_game"] = df["div_game"].astype(int)
    for col in FEATURE_COLS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    print(f"Loaded {len(df)} games with complete features")
    return df


def time_split(df):
    max_season = df["season"].max()
    max_week = df[df["season"] == max_season]["week"].max()
    train = df[~((df["season"] == max_season) & (df["week"] == max_week))]
    predict = df[(df["season"] == max_season) & (df["week"] == max_week)]
    print(f"Train: {len(train)} games | Predict: {len(predict)} games (season {max_season} week {max_week})")
    return train, predict


def train_model(train_df):
    params = {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "eval_metric": "logloss",
        "random_state": 42,
    }
    model = XGBClassifier(**params)
    model.fit(train_df[FEATURE_COLS], train_df[TARGET])
    return model, params


def evaluate(model, df):
    preds = model.predict(df[FEATURE_COLS])
    probs = model.predict_proba(df[FEATURE_COLS])[:, 1]
    metrics = {"accuracy": round(accuracy_score(df[TARGET], preds), 4)}
    if df[TARGET].nunique() > 1:
        metrics["auc"] = round(roc_auc_score(df[TARGET], probs), 4)
    return metrics


def write_predictions(predict_df, model, engine):
    probs = model.predict_proba(predict_df[FEATURE_COLS])[:, 1]

    out = predict_df[["game_id", "season", "week", "home_team", "away_team", "home_win"]].copy()
    out["predicted_home_win_prob"] = probs.round(4)
    out["predicted_winner"] = out.apply(
        lambda r: r["home_team"] if r["predicted_home_win_prob"] >= 0.5 else r["away_team"], axis=1
    )
    out["actual_home_win"] = out["home_win"].astype(int)
    out["created_at"] = datetime.utcnow()
    out = out.drop(columns=["home_win"])

    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS predictions (
                game_id                 TEXT PRIMARY KEY,
                season                  INTEGER,
                week                    INTEGER,
                home_team               TEXT,
                away_team               TEXT,
                predicted_home_win_prob FLOAT,
                predicted_winner        TEXT,
                actual_home_win         INTEGER,
                created_at              TIMESTAMP
            )
        """))
        for _, row in out.iterrows():
            conn.execute(text("""
                INSERT INTO predictions
                    (game_id, season, week, home_team, away_team,
                     predicted_home_win_prob, predicted_winner, actual_home_win, created_at)
                VALUES
                    (:game_id, :season, :week, :home_team, :away_team,
                     :predicted_home_win_prob, :predicted_winner, :actual_home_win, :created_at)
                ON CONFLICT (game_id) DO UPDATE SET
                    predicted_home_win_prob = EXCLUDED.predicted_home_win_prob,
                    predicted_winner        = EXCLUDED.predicted_winner,
                    actual_home_win         = EXCLUDED.actual_home_win,
                    created_at              = EXCLUDED.created_at
            """), row.to_dict())

    print(f"Wrote {len(out)} predictions to Postgres")
    return out


def run():
    print("Starting training...")

    df = load_features()
    train_df, predict_df = time_split(df)

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run():
        model, params = train_model(train_df)

        train_metrics = evaluate(model, train_df)
        predict_metrics = evaluate(model, predict_df)

        mlflow.log_params(params)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"predict_{k}": v for k, v in predict_metrics.items()})
        mlflow.xgboost.log_model(model, "model")

        print(f"Train:   {train_metrics}")
        print(f"Predict: {predict_metrics}")

        engine = create_engine(DB_URI)
        predictions = write_predictions(predict_df, model, engine)

        print("\nPredictions:")
        print(predictions[["home_team", "away_team", "predicted_winner", "predicted_home_win_prob"]].to_string(index=False))

    print("\nTraining complete.")


if __name__ == "__main__":
    run()
