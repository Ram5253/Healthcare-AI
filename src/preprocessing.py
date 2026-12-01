# preprocessing.py - Stage 3: Data Preprocessing and Feature Engineering
#
# Dataset: BRFSS 2015 Diabetes Binary Health Indicators
# Actual findings from CSV inspection (253,680 rows x 22 columns):
#   - All columns are float64, zero missing values.
#   - 24,206 exact duplicate rows (~9.5%). No respondent ID exists,
#     so identical answers may belong to different survey respondents.
#     Decision: RETAIN duplicates to avoid silently discarding valid
#     responses. This is documented and revisited during modeling.
#   - Class imbalance: 86.1% class 0, 13.9% class 1.
#     No balancing applied here — deferred to Stage 4.

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Path constants — resolved relative to this file so they work on any machine.
# ---------------------------------------------------------------------------
_PROJECT_ROOT     = Path(__file__).resolve().parent.parent
DATA_RAW_PATH     = _PROJECT_ROOT / "data" / "raw" / "diabetes_binary_health_indicators_BRFSS2015.csv"
DATA_PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"
MODELS_DIR        = _PROJECT_ROOT / "models"

# ---------------------------------------------------------------------------
# Column definitions — verified against the actual CSV.
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Diabetes_binary"

# Continuous numeric features — StandardScaler will be applied.
NUMERIC_FEATURES = ["BMI", "MentHlth", "PhysHlth"]

# Binary survey features (0/1) — no scaling needed; values are already on
# the same scale and carry categorical meaning.
BINARY_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
]

# Ordinal-coded features — ordered survey codes; preserved as-is.
# One-hot encoding would destroy the ordering information.
ORDINAL_FEATURES = ["GenHlth", "Age", "Education", "Income"]

# All input features in a fixed order.
FEATURE_COLUMNS = NUMERIC_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------

def load_data(path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Load the raw CSV and return a DataFrame.

    Parameters
    ----------
    path : Path
        Location of the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataset with all original columns.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at: {path}\n"
            "Ensure the CSV is placed in data/raw/ and run from the project root."
        )
    df = pd.read_csv(path)
    print(f"Loaded: {path.name}  |  shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# 2. Validate
# ---------------------------------------------------------------------------

def validate_dataset(df: pd.DataFrame) -> None:
    """Validate that required columns exist and target values are 0 or 1.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset to validate.

    Raises
    ------
    ValueError
        If the target column is missing, required feature columns are absent,
        or unexpected target labels are found.
    """
    # Check target column.
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    # Check all expected feature columns.
    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Expected feature columns not found: {missing_cols}")

    # Validate target labels are strictly 0 or 1.
    unique_labels = set(df[TARGET_COLUMN].dropna().unique())
    if not unique_labels.issubset({0.0, 1.0}):
        raise ValueError(
            f"Unexpected target values found: {unique_labels}. Expected {{0, 1}}."
        )

    print("Validation passed: all required columns present, target labels are 0/1.")


# ---------------------------------------------------------------------------
# 3. Inspect and report
# ---------------------------------------------------------------------------

def report_data_quality(df: pd.DataFrame) -> None:
    """Print a data quality summary: shape, missing values, duplicates, target split.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.
    """
    print("\n--- Data Quality Report ---")
    print(f"Shape                : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Input features       : {len(FEATURE_COLUMNS)}")

    # Missing values.
    missing = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum()
    cols_with_missing = missing[missing > 0]
    if cols_with_missing.empty:
        print("Missing values       : None")
    else:
        print("Missing values:")
        print(cols_with_missing.to_string())

    # Duplicate rows.
    dupe_count = df.duplicated().sum()
    dupe_pct = dupe_count / len(df) * 100
    print(f"Exact duplicate rows : {dupe_count:,}  ({dupe_pct:.1f}%)")
    print(
        "Duplicate decision   : RETAINED — no respondent ID exists; identical "
        "answers may belong to different survey participants."
    )

    # Target distribution.
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    pcts = df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100
    print("\nTarget distribution:")
    for label in counts.index:
        print(f"  Class {int(label)} : {int(counts[label]):>7,}  ({pcts[label]:.1f}%)")
    print("Class imbalance note : Balancing deferred to Stage 4.")
    print("---------------------------\n")


# ---------------------------------------------------------------------------
# 4. Separate features and target
# ---------------------------------------------------------------------------

def split_features_target(df: pd.DataFrame):
    """Separate input features (X) from the target column (y).

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix containing only FEATURE_COLUMNS.
    y : pd.Series
        Target series (integer dtype).
    """
    X = df[FEATURE_COLUMNS].copy()
    # Cast target to int so downstream code receives clean 0/1 labels.
    y = df[TARGET_COLUMN].astype(int).copy()
    print(f"Features shape: {X.shape}  |  Target shape: {y.shape}")
    return X, y


# ---------------------------------------------------------------------------
# 5. Train / test split
# ---------------------------------------------------------------------------

def split_train_test(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Split data into training and test sets.

    Stratification preserves the class ratio in both splits, which matters
    because the dataset is imbalanced (~86/14).

    The test set is returned but must NOT be used for any fitting step.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
    test_size : float
        Proportion of data reserved for testing (default 0.20).
    random_state : int
        Seed for reproducibility (default 42).

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,          # preserve class proportions in both splits
        random_state=random_state,
    )

    print(f"Train set : {X_train.shape[0]:,} rows  |  Test set: {X_test.shape[0]:,} rows")

    # Confirm stratification held.
    for split_name, split_y in [("Train", y_train), ("Test", y_test)]:
        pcts = split_y.value_counts(normalize=True).sort_index() * 100
        print(f"  {split_name} target — class 0: {pcts[0]:.1f}%  class 1: {pcts[1]:.1f}%")

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 6. Build preprocessing transformer
# ---------------------------------------------------------------------------

def build_preprocessor() -> ColumnTransformer:
    """Build a ColumnTransformer that scales numeric features only.

    Design decisions:
    - NUMERIC_FEATURES (BMI, MentHlth, PhysHlth): StandardScaler applied
      because these have different ranges and many ML algorithms are
      sensitive to feature magnitude.
    - BINARY_FEATURES: passed through unchanged — already on a 0/1 scale.
    - ORDINAL_FEATURES: passed through unchanged — ordered codes whose
      relative distances carry meaning; scaling would not add value here
      and one-hot encoding would destroy the ordering.
    - No imputer is added because the actual dataset has zero missing values.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer ready to be fitted on training data.
    """
    numeric_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
            ("ordinal", "passthrough", ORDINAL_FEATURES),
        ],
        remainder="drop",   # drop any column not explicitly listed
    )
    return preprocessor


# ---------------------------------------------------------------------------
# 7. Fit and transform
# ---------------------------------------------------------------------------

def fit_transform_train(preprocessor: ColumnTransformer, X_train: pd.DataFrame) -> np.ndarray:
    """Fit the preprocessor on training data and return transformed training array.

    IMPORTANT: The preprocessor is fitted ONLY on X_train to prevent data
    leakage. Test-set statistics must never influence the scaler parameters.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Unfitted transformer from build_preprocessor().
    X_train : pd.DataFrame
        Training feature matrix.

    Returns
    -------
    np.ndarray
        Transformed training data.
    """
    X_train_processed = preprocessor.fit_transform(X_train)
    print(f"Preprocessor fitted on training data only.")
    print(f"Transformed train shape: {X_train_processed.shape}")
    return X_train_processed


def transform_test(preprocessor: ColumnTransformer, X_test: pd.DataFrame) -> np.ndarray:
    """Apply the already-fitted preprocessor to the test set.

    Uses transform() — NOT fit_transform() — so test data is scaled with
    the mean and std computed from training data only.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Fitted transformer (after fit_transform_train has been called).
    X_test : pd.DataFrame
        Test feature matrix.

    Returns
    -------
    np.ndarray
        Transformed test data.
    """
    X_test_processed = preprocessor.transform(X_test)
    print(f"Transformed test shape : {X_test_processed.shape}")
    return X_test_processed


# ---------------------------------------------------------------------------
# 8. Save artifacts
# ---------------------------------------------------------------------------

def save_preprocessor(preprocessor: ColumnTransformer) -> Path:
    """Save the fitted preprocessor to models/ using joblib.

    Saving the fitted preprocessor ensures that the exact same scaler
    parameters (mean, std from training data) are reused at inference time,
    preventing any recalculation on unseen data.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Fitted transformer.

    Returns
    -------
    Path
        Path where the artifact was saved.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "preprocessor.pkl"
    joblib.dump(preprocessor, out_path)
    print(f"Preprocessor saved to: {out_path}")
    return out_path


def save_processed_splits(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Save processed train/test arrays to data/processed/ as CSV files.

    Columns are named to match the transformation order:
    numeric features first, then binary, then ordinal.

    Parameters
    ----------
    X_train, X_test : np.ndarray
        Transformed feature arrays.
    y_train, y_test : pd.Series
        Target label series.
    """
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Reconstruct column names in the same order ColumnTransformer outputs them.
    output_columns = NUMERIC_FEATURES + BINARY_FEATURES + ORDINAL_FEATURES

    train_df = pd.DataFrame(X_train, columns=output_columns)
    train_df[TARGET_COLUMN] = y_train.values
    train_path = DATA_PROCESSED_DIR / "train.csv"
    train_df.to_csv(train_path, index=False)

    test_df = pd.DataFrame(X_test, columns=output_columns)
    test_df[TARGET_COLUMN] = y_test.values
    test_path = DATA_PROCESSED_DIR / "test.csv"
    test_df.to_csv(test_path, index=False)

    print(f"Saved: {train_path}  ({train_df.shape})")
    print(f"Saved: {test_path}   ({test_df.shape})")


# ---------------------------------------------------------------------------
# 9. Full pipeline runner
# ---------------------------------------------------------------------------

def run_preprocessing() -> dict:
    """Execute the complete Stage 3 preprocessing pipeline end-to-end.

    Steps:
        1. Load raw CSV.
        2. Validate columns and target labels.
        3. Report data quality.
        4. Separate features and target.
        5. Split into train/test (80/20, stratified).
        6. Build preprocessor.
        7. Fit on train, transform both splits.
        8. Save preprocessor artifact and processed CSVs.

    Returns
    -------
    dict
        Keys: X_train, X_test, y_train, y_test,
              X_train_processed, X_test_processed, preprocessor.
    """
    df = load_data()
    validate_dataset(df)
    report_data_quality(df)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    preprocessor = build_preprocessor()
    X_train_processed = fit_transform_train(preprocessor, X_train)
    X_test_processed = transform_test(preprocessor, X_test)

    save_preprocessor(preprocessor)
    save_processed_splits(X_train_processed, X_test_processed, y_train, y_test)

    print("\nStage 3 complete. Preprocessing fitted on training data only.")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "preprocessor": preprocessor,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_preprocessing()
