import os
import mlflow
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine

DB_URI = os.getenv("DB_URI", "postgresql+psycopg2://admin:password@localhost:5432/sports_db")
MLFLOW_URI = os.getenv("MLFLOW_URI", "http://localhost:5001")
EXPERIMENT = "nfl_game_prediction"

st.set_page_config(page_title="NFL Predictions", layout="wide")
st.title("NFL Game Predictions")


@st.cache_data(ttl=60)
def load_predictions():
    engine = create_engine(DB_URI)
    return pd.read_sql("SELECT * FROM predictions ORDER BY season, week", engine)


@st.cache_data(ttl=60)
def load_metrics():
    mlflow.set_tracking_uri(MLFLOW_URI)
    client = mlflow.MlflowClient()
    try:
        experiment = client.get_experiment_by_name(EXPERIMENT)
        runs = client.search_runs(experiment.experiment_id, order_by=["start_time DESC"], max_results=1)
        if runs:
            return runs[0].data.metrics
    except Exception:
        pass
    return {}


df = load_predictions()
metrics = load_metrics()

# --- Metrics row ---
col1, col2, col3 = st.columns(3)
col1.metric("Total Predictions", len(df))
col2.metric("Train Accuracy", f"{metrics.get('train_accuracy', 0):.1%}" if metrics else "N/A")
col3.metric("Train AUC", f"{metrics.get('train_auc', 0):.3f}" if metrics else "N/A")

st.divider()

# --- Predictions table ---
st.subheader("Predictions")
display = df[["season", "week", "home_team", "away_team", "predicted_winner", "predicted_home_win_prob", "actual_home_win"]].copy()
display.columns = ["Season", "Week", "Home", "Away", "Predicted Winner", "Home Win Prob", "Actual Home Win"]
display["Home Win Prob"] = display["Home Win Prob"].apply(lambda x: f"{x:.1%}")
display["Actual Home Win"] = display["Actual Home Win"].map({1: "Yes", 0: "No"})
st.dataframe(display, use_container_width=True, hide_index=True)

st.divider()

# --- Win probability chart ---
st.subheader("Predicted Home Win Probability by Game")
chart_df = df[["home_team", "away_team", "predicted_home_win_prob"]].copy()
chart_df["Game"] = chart_df["home_team"] + " vs " + chart_df["away_team"]
chart_df = chart_df.set_index("Game")[["predicted_home_win_prob"]]
chart_df.columns = ["Home Win Probability"]
st.bar_chart(chart_df)
