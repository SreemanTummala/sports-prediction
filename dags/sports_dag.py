from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime, timedelta

default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="sports_pipeline",
    default_args=default_args,
    description="Weekly NFL prediction pipeline",
    schedule_interval="0 6 * * 1",  # Every Monday at 6am
    start_date=datetime(2024, 1, 1),
    catchup=False,
) as dag:

    ingest = BashOperator(
        task_id="ingest",
        bash_command="cd /opt/airflow && python scripts/ingest.py",
    )

    transform = BashOperator(
        task_id="transform",
        bash_command="cd /opt/airflow && python scripts/transform.py",
    )

    train = BashOperator(
        task_id="train",
        bash_command="cd /opt/airflow && python scripts/train.py",
    )

    ingest >> transform >> train
