import os

import numpy as np
import pandas as pd
from sqlalchemy import create_engine


def generate_sample_data(n_rows=1000):
    """Generate sample telecom data."""
    print(f"Generating {n_rows} rows of sample data...")

    np.random.seed(42)

    msisdns = [f"25191{np.random.randint(1000000, 9999999)}" for _ in range(n_rows // 2)]

    data = {
        "msisdn": [np.random.choice(msisdns) for _ in range(n_rows)],
        "bearer_id": np.random.randint(1, 100, n_rows),
        "dur": np.random.uniform(10, 3600, n_rows),
        "total_data": np.random.uniform(1e6, 1e9, n_rows),
        "tcp_retransmission": np.random.uniform(0, 1e6, n_rows),
        "rtt": np.random.uniform(20, 500, n_rows),
        "throughput": np.random.uniform(0.1, 50, n_rows),
        "handset_type": np.random.choice(
            ["Huawei P20", "Samsung Galaxy S20", "iPhone 12", "Unknown"], n_rows
        ),
        "handset_manufacturer": np.random.choice(["Huawei", "Samsung", "Apple", "Unknown"], n_rows),
        "social_media_data": np.random.uniform(0, 1e8, n_rows),
        "google_data": np.random.uniform(0, 2e8, n_rows),
        "email_data": np.random.uniform(0, 5e7, n_rows),
        "youtube_data": np.random.uniform(0, 5e8, n_rows),
        "netflix_data": np.random.uniform(0, 5e8, n_rows),
        "gaming_data": np.random.uniform(0, 8e8, n_rows),
        "other_data": np.random.uniform(0, 1e8, n_rows),
    }

    df = pd.DataFrame(data)
    return df


def main():
    df = generate_sample_data()

    # Use SQLite for local testing if Postgres is not available
    db_path = "tellco_test.db"
    engine = create_engine(f"sqlite:///{db_path}")

    print(f"Saving data to {db_path}...")
    df.to_sql("xdr_data", engine, if_exists="replace", index=False)
    print("Sample data generation complete!")
    print(f"To use this data, set DB_CONNECTION_STRING=sqlite:///{os.path.abspath(db_path)}")


if __name__ == "__main__":
    main()
