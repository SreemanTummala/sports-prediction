# Sports Prediction Pipeline

An end-to-end NFL game outcome prediction pipeline built with Python, PySpark, Airflow, MLflow, and Postgres — all running locally via Docker Compose.

## Architecture

```
nfl_data_py → ingest.py → data/raw/ (Parquet)
                        → transform.py → data/curated/ (Parquet)
                        → train.py → MLflow + Postgres predictions
                        → Airflow DAG (weekly automation)
                        → Streamlit dashboard
```

**Data zones:** raw → staging → curated (medallion architecture)

## Stack

- **Airflow** — weekly pipeline orchestration
- **PySpark** — data transformation and feature engineering
- **XGBoost** — game outcome classifier
- **MLflow** — experiment tracking and model registry
- **Postgres** — stores predictions
- **Streamlit** — predictions dashboard
- **Docker Compose** — local orchestration

## Setup

### Prerequisites

- Docker Desktop
- Python 3.11+

### 1. Clone the repo

```bash
git clone https://github.com/your-username/sports-pipeline.git
cd sports-pipeline
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` with your preferred credentials.

### 3. Start Docker services

```bash
docker compose up --build
```

This starts Postgres, Airflow, and MLflow.

| Service  | URL                   |
|----------|-----------------------|
| Airflow  | http://localhost:8080 |
| MLflow   | http://localhost:5001 |
| Postgres | localhost:5432        |

### 4. Set up Python environment

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 5. Run the pipeline manually

```bash
python scripts/ingest.py
python scripts/transform.py
python scripts/train.py
```

Or trigger it from the Airflow UI at `localhost:8080`.

### 6. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Open http://localhost:8501 to view predictions.

## Airflow

The `sports_pipeline` DAG runs every Monday at 6am and executes:

```
ingest → transform → train
```

To trigger manually: unpause the DAG in the UI and click the play button.

## Project Structure

```
sports-pipeline/
├── dags/               # Airflow DAGs
├── scripts/            # ingest, transform, train
├── dashboard/          # Streamlit app
├── data/               # Local data (gitignored)
├── mlruns/             # MLflow runs (gitignored)
├── docker-compose.yml
├── Dockerfile.airflow
└── requirements.txt
```
