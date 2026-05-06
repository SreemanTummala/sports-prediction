import nfl_data_py as nfl
import pandas as pd
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

def fetch_games(seasons: list[int]) -> pd.DataFrame:
    print(f"Fetching games for seasons: {seasons}")
    df = nfl.import_schedules(seasons)
    print(f"Fetched {len(df)} games")
    return df

def fetch_player_stats(seasons: list[int]) -> pd.DataFrame:
    print(f"Fetching player stats for seasons: {seasons}")
    frames = []
    for season in seasons:
        try:
            df = nfl.import_weekly_data([season])
            frames.append(df)
            print(f"Fetched {len(df)} rows for {season}")
        except Exception as e:
            print(f"WARNING: Skipping player stats for {season} — {e}")
    result = pd.concat(frames) if frames else pd.DataFrame()
    print(f"Fetched {len(result)} player stat rows total")
    return result

def validate(df: pd.DataFrame, name: str) -> bool:
    print(f"Validating {name}...")
    if df.empty:
        print(f"ERROR: {name} is empty")
        return False
    if df.isnull().sum().sum() > len(df) * 0.5:
        print(f"WARNING: {name} has more than 50% null values")
    print(f"{name} looks good — {len(df)} rows, {len(df.columns)} columns")
    return True

def save(df: pd.DataFrame, name: str) -> None:
    timestamp = datetime.now().strftime("%Y%m%d")
    path = RAW_DIR / f"{name}_{timestamp}.parquet"
    df.to_parquet(path, index=False)
    print(f"Saved {name} to {path}")

def run(seasons: list[int]) -> None:
    print("Starting ingestion...")

    games = fetch_games(seasons)
    if validate(games, "games"):
        save(games, "games")

    stats = fetch_player_stats(seasons)
    if validate(stats, "player_stats"):
        save(stats, "player_stats")

    print("Ingestion complete.")

if __name__ == "__main__":
    run(seasons=[2022, 2023, 2024, 2025])
