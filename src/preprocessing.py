"""
preprocessing.py
-----------------
Cleaning and feature engineering for the jam-prediction task
(Use case 1: predict jams and collisions at the transfer points).

Design notes
------------
The dataset contains columns that describe the *state of the system
before/at* the moment a bag is handled (bag properties, sensor readings,
belt operating conditions) and columns that describe the *outcome* of
handling that bag (delay_s, quality_score, efficiency_pct, cycle_time_s,
throughput_bph, energy_kwh, RUL_cycles, event_failure, is_censored).

Because a jam (jam_event) is itself part of what determines those
outcome columns, using them as model inputs would leak information
about the label directly (target leakage) and would make the model
useless in a real, forward-looking deployment (you would not know the
"delay this bag caused" before it happens).

We therefore only use columns that are genuinely available *before* we
would want to predict a jam:
    - bag properties (weight, dimensions, rigidity, type, counter)
    - arrival timing (inter_arrival_s, peak_period, cycle, timestamp-derived)
    - ambient conditions (temperature, humidity)
    - belt / motor operating parameters (speed, currents, power)
    - sensor readings (load cell, presence confidence, vibration, motor temp)
    - spacing precursor (gap_to_prev_bag_mm) - the assignment brief
      explicitly says "small gaps ... cause more jams", so this is a
      genuine precursor/cause, not a consequence, of a jam.
    - lane health indicators (health_index, fault_active, fault_type)
"""

import pandas as pd
import numpy as np

# Columns that are consequences of a jam (or belong to a different
# prediction task - remaining useful life) and must be excluded to avoid
# target leakage.
LEAKAGE_COLUMNS = [
    "delay_s",
    "quality_score",
    "efficiency_pct",
    "cycle_time_s",
    "throughput_bph",
    "energy_kwh",
    "RUL_cycles",
    "event_failure",
    "is_censored",
    "fault_progress",
]

# Columns that are identifiers / constants, not predictive features.
ID_COLUMNS = ["domain", "unit_id", "timestamp"]

TARGET_COLUMN = "jam_event"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning: drop fully-duplicate rows and impute missing sensor
    readings with the median of that column (sensor dropouts are rare,
    ~1% of rows, so median imputation is a safe, simple choice for a
    lab-scale project).
    """
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    if before != after:
        print(f"[preprocessing] Dropped {before - after} duplicate rows")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    missing_before = df[numeric_cols].isna().sum().sum()
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    if missing_before:
        print(f"[preprocessing] Imputed {missing_before} missing numeric values with column medians")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a small number of derived features that help a tree-based model
    capture bag geometry and timing effects.
    """
    df = df.copy()

    # Bag volume and a simple "footprint" measure - large/irregular bags
    # are more likely to jam.
    df["bag_volume_mm3"] = df["bag_length_mm"] * df["bag_width_mm"] * df["bag_height_mm"]
    df["bag_footprint_mm2"] = df["bag_length_mm"] * df["bag_width_mm"]

    # Hour of day - captures shift/peak effects beyond the peak_period flag.
    if "timestamp" in df.columns:
        df["hour_of_day"] = df["timestamp"].dt.hour

    return df


def get_feature_target(df: pd.DataFrame):
    """
    Split the cleaned/engineered dataframe into the feature matrix X and
    target vector y, dropping leakage and ID columns.

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    drop_cols = LEAKAGE_COLUMNS + ID_COLUMNS + [TARGET_COLUMN]
    drop_cols = [c for c in drop_cols if c in df.columns]

    X = df.drop(columns=drop_cols)
    y = df[TARGET_COLUMN]

    return X, y


def get_categorical_numeric_columns(X: pd.DataFrame):
    """Split feature columns into categorical vs numeric for the ColumnTransformer."""
    categorical_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    return categorical_cols, numeric_cols
