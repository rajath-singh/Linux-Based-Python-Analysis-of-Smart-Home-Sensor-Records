import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ================= CONFIGURATION =================
CONFIG = {
    "input_file": "data/input/smart_home_sensors_raw.csv",
    "processed_file": "data/processed/smart_home_sensors_cleaned.csv",
    "output_dir": "results/output",
    "reports_dir": "results/reports",
    "log_file": "logs/execution.log",
    "thresholds": {
        "max_temp_c": 40.0,
        "min_temp_c": 5.0,
        "max_humidity_pct": 85.0,
        "max_power_watts": 3500.0,
    },
}


# ================= LOGGING SETUP =================
def setup_logging(log_file: str) -> None:
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )


# ================= SAMPLE DATA GENERATOR =================
def generate_sample_data_if_missing(filepath: str) -> None:
    if os.path.exists(filepath):
        return

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    np.random.seed(42)
    timestamps = pd.date_range(start="2026-01-01 00:00:00", periods=72, freq="h")

    df = pd.DataFrame({
        "timestamp": timestamps,
        "sensor_id": np.random.choice(["S1", "S2", "S3"], size=len(timestamps)),
        "room": np.random.choice(["Living Room", "Kitchen", "Bedroom"], size=len(timestamps)),
        "temperature_c": np.round(np.random.normal(24.0, 3.0, size=len(timestamps)), 2),
        "humidity_pct": np.round(np.random.normal(55.0, 8.0, size=len(timestamps)), 2),
        "power_watts": np.round(np.random.normal(1200.0, 400.0, size=len(timestamps)), 2),
    })

    # Inject a few anomalies and missing values for testing
    df.loc[10, "temperature_c"] = 44.5
    df.loc[25, "power_watts"] = 4100.0
    df.loc[40, "humidity_pct"] = 91.0
    df.loc[15, "temperature_c"] = np.nan

    df.to_csv(filepath, index=False)
    logging.info(f"Generated sample sensor dataset at {filepath}")


# ================= PIPELINE STEPS =================
def clean_data(df: pd.DataFrame, save_path: str) -> pd.DataFrame:
    initial_count = len(df)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).drop_duplicates().sort_values("timestamp")

    for col in ["temperature_c", "humidity_pct", "power_watts"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").ffill().bfill()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    logging.info(f"Cleaned data: {initial_count} -> {len(df)} records saved to {save_path}")
    return df


def analyze_data(df: pd.DataFrame, thresholds: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    anomalies = df[
        (df["temperature_c"] > thresholds["max_temp_c"])
        | (df["temperature_c"] < thresholds["min_temp_c"])
        | (df["humidity_pct"] > thresholds["max_humidity_pct"])
        | (df["power_watts"] > thresholds["max_power_watts"])
    ]
    anomaly_path = os.path.join(output_dir, "anomaly_records.csv")
    anomalies.to_csv(anomaly_path, index=False)
    logging.info(f"Detected {len(anomalies)} anomalies -> {anomaly_path}")

    df_copy = df.copy()
    df_copy["date"] = df_copy["timestamp"].dt.date
    daily_summary = (
        df_copy.groupby("date")
        .agg(
            avg_temp_c=("temperature_c", "mean"),
            avg_humidity_pct=("humidity_pct", "mean"),
            peak_power_watts=("power_watts", "max"),
            total_power_watts=("power_watts", "sum"),
        )
        .reset_index()
    )
    summary_path = os.path.join(output_dir, "daily_energy_summary.csv")
    daily_summary.to_csv(summary_path, index=False)
    logging.info(f"Saved daily energy summary -> {summary_path}")


def generate_plots(df: pd.DataFrame, reports_dir: str) -> None:
    os.makedirs(reports_dir, exist_ok=True)

    # Plot 1: Temperature & Humidity
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(df["timestamp"], df["temperature_c"], color="tab:red", label="Temp (°C)")
    ax1.set_xlabel("Timestamp")
    ax1.set_ylabel("Temperature (°C)", color="tab:red")

    ax2 = ax1.twinx()
    ax2.plot(df["timestamp"], df["humidity_pct"], color="tab:blue", label="Humidity (%)")
    ax2.set_ylabel("Humidity (%)", color="tab:blue")

    plt.title("Smart Home Temperature & Humidity Trends")
    fig.tight_layout()
    plt.savefig(os.path.join(reports_dir, "temp_humidity_trends.png"))
    plt.close()

    # Plot 2: Power Usage
    plt.figure(figsize=(10, 5))
    plt.plot(df["timestamp"], df["power_watts"], color="tab:green")
    plt.title("Smart Home Power Consumption (Watts)")
    plt.xlabel("Timestamp")
    plt.ylabel("Power (Watts)")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "power_usage.png"))
    plt.close()

    logging.info(f"Saved plots to {reports_dir}/")


# ================= MAIN EXECUTION =================
def main() -> None:
    setup_logging(CONFIG["log_file"])
    logging.info("=== Starting Smart Home Sensor Analysis ===")

    generate_sample_data_if_missing(CONFIG["input_file"])
    raw_df = pd.read_csv(CONFIG["input_file"])
    cleaned_df = clean_data(raw_df, CONFIG["processed_file"])
    analyze_data(cleaned_df, CONFIG["thresholds"], CONFIG["output_dir"])
    generate_plots(cleaned_df, CONFIG["reports_dir"])

    logging.info("=== Pipeline Finished Successfully ===")


if __name__ == "__main__":
    main()
