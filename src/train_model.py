"""
train_model.py
--------------
Builds and trains the classification pipeline for jam prediction.

Algorithm choice: Random Forest Classifier
-------------------------------------------
We chose a Random Forest as the primary algorithm because:
  1. The features are a mix of scales and units (kg, mm, °C, amps, %,
     probabilities) with likely non-linear and non-monotonic relationships
     to jam risk (e.g. jam risk rises sharply only below a gap threshold).
     Tree ensembles model this without manual feature scaling or
     hand-crafted interaction terms.
  2. The target is extremely imbalanced (~0.6% positive). Random Forest
     with class_weight="balanced" re-weights the minority class during
     training without needing external resampling libraries.
  3. It is robust to outliers and irrelevant features, which matters
     here given many raw sensor columns of uncertain relevance.
  4. It provides feature importances, letting us relate results back to
     the assignment's stated causes of jams (small gaps, heavy bags,
     soft/irregular bags).

A Logistic Regression model (also class-weighted) is trained alongside
it purely as an interpretable baseline for comparison.
"""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def build_preprocessor(categorical_cols, numeric_cols):
    """Build the ColumnTransformer shared by both models."""
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("cat", categorical_pipe, categorical_cols),
        ("num", numeric_pipe, numeric_cols),
    ])
    return preprocessor


def build_random_forest_pipeline(categorical_cols, numeric_cols, random_state=42):
    preprocessor = build_preprocessor(categorical_cols, numeric_cols)
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    return pipe


def build_logistic_regression_pipeline(categorical_cols, numeric_cols, random_state=42):
    preprocessor = build_preprocessor(categorical_cols, numeric_cols)
    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
    )
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    return pipe


def split_data(X, y, test_size=0.25, random_state=42):
    """Stratified train/test split so the (rare) jam class is present in both sets."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
