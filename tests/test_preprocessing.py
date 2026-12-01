# test_preprocessing.py - Stage 3 tests for preprocessing pipeline
#
# Run from the project root:
#   pytest tests/test_preprocessing.py -v

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure src/ is importable when running pytest from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    BINARY_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    fit_transform_train,
    load_data,
    split_features_target,
    split_train_test,
    transform_test,
    validate_dataset,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw_df():
    """Load the real dataset once for the entire test module."""
    return load_data()


@pytest.fixture(scope="module")
def X_y(raw_df):
    """Return feature matrix and target from the real dataset."""
    return split_features_target(raw_df)


@pytest.fixture(scope="module")
def splits(X_y):
    """Return train/test splits from the real dataset."""
    X, y = X_y
    return split_train_test(X, y)


@pytest.fixture(scope="module")
def processed(splits):
    """Return fitted preprocessor and transformed arrays."""
    X_train, X_test, y_train, y_test = splits
    preprocessor = build_preprocessor()
    X_train_proc = fit_transform_train(preprocessor, X_train)
    X_test_proc = transform_test(preprocessor, X_test)
    return preprocessor, X_train_proc, X_test_proc


# ---------------------------------------------------------------------------
# 1. Dataset loading
# ---------------------------------------------------------------------------

def test_load_data_returns_dataframe(raw_df):
    """load_data() must return a non-empty DataFrame."""
    assert isinstance(raw_df, pd.DataFrame)
    assert len(raw_df) > 0


def test_load_data_shape(raw_df):
    """Dataset must have 253,680 rows and 22 columns."""
    assert raw_df.shape == (253680, 22)


# ---------------------------------------------------------------------------
# 2. Target column validation
# ---------------------------------------------------------------------------

def test_validate_passes_on_real_data(raw_df):
    """validate_dataset() must not raise on the real CSV."""
    validate_dataset(raw_df)  # should not raise


def test_validate_raises_on_missing_target(raw_df):
    """validate_dataset() must raise ValueError when target column is absent."""
    df_no_target = raw_df.drop(columns=[TARGET_COLUMN])
    with pytest.raises(ValueError, match=TARGET_COLUMN):
        validate_dataset(df_no_target)


def test_validate_raises_on_bad_target_values(raw_df):
    """validate_dataset() must raise ValueError for unexpected target labels."""
    df_bad = raw_df.copy()
    df_bad[TARGET_COLUMN] = 99.0
    with pytest.raises(ValueError, match="Unexpected target values"):
        validate_dataset(df_bad)


# ---------------------------------------------------------------------------
# 3. Feature / target separation
# ---------------------------------------------------------------------------

def test_split_features_target_columns(X_y):
    """X must contain exactly FEATURE_COLUMNS; target must not be in X."""
    X, y = X_y
    assert list(X.columns) == FEATURE_COLUMNS
    assert TARGET_COLUMN not in X.columns


def test_target_is_integer(X_y):
    """y must be integer dtype (0 or 1)."""
    _, y = X_y
    assert y.dtype in (np.int32, np.int64, int)


def test_no_target_leakage(X_y):
    """Target column must never appear in the feature matrix."""
    X, _ = X_y
    assert TARGET_COLUMN not in X.columns


# ---------------------------------------------------------------------------
# 4. Train / test split dimensions
# ---------------------------------------------------------------------------

def test_split_row_counts(splits, raw_df):
    """Train + test rows must equal total dataset rows."""
    X_train, X_test, y_train, y_test = splits
    assert X_train.shape[0] + X_test.shape[0] == len(raw_df)


def test_split_80_20_ratio(splits, raw_df):
    """Test set must be approximately 20% of the full dataset."""
    X_train, X_test, _, _ = splits
    test_ratio = X_test.shape[0] / len(raw_df)
    assert abs(test_ratio - 0.20) < 0.01


def test_split_column_count(splits):
    """Train and test must have the same number of feature columns."""
    X_train, X_test, _, _ = splits
    assert X_train.shape[1] == X_test.shape[1] == len(FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# 5. Target class preservation (stratification)
# ---------------------------------------------------------------------------

def test_stratification_train(splits):
    """Class 1 proportion in train must be within 1% of the full dataset (~13.9%)."""
    _, _, y_train, _ = splits
    class1_pct = y_train.mean() * 100
    assert abs(class1_pct - 13.9) < 1.0


def test_stratification_test(splits):
    """Class 1 proportion in test must be within 1% of the full dataset (~13.9%)."""
    _, _, _, y_test = splits
    class1_pct = y_test.mean() * 100
    assert abs(class1_pct - 13.9) < 1.0


# ---------------------------------------------------------------------------
# 6. Preprocessing output shape
# ---------------------------------------------------------------------------

def test_preprocessed_train_shape(splits, processed):
    """Transformed train array must have same rows as X_train and correct columns."""
    X_train, _, _, _ = splits
    _, X_train_proc, _ = processed
    assert X_train_proc.shape[0] == X_train.shape[0]
    assert X_train_proc.shape[1] == len(FEATURE_COLUMNS)


def test_preprocessed_test_shape(splits, processed):
    """Transformed test array must have same rows as X_test and correct columns."""
    _, X_test, _, _ = splits
    _, _, X_test_proc = processed
    assert X_test_proc.shape[0] == X_test.shape[0]
    assert X_test_proc.shape[1] == len(FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# 7. No data leakage — scaler fitted on train only
# ---------------------------------------------------------------------------

def test_scaler_mean_matches_train(splits, processed):
    """StandardScaler mean must match training data mean, not full dataset mean."""
    X_train, _, _, _ = splits
    preprocessor, _, _ = processed

    # Extract the fitted scaler from the ColumnTransformer.
    scaler = preprocessor.named_transformers_["numeric"].named_steps["scaler"]

    # Compare scaler mean_ against training set mean for each numeric feature.
    for i, col in enumerate(NUMERIC_FEATURES):
        expected_mean = X_train[col].mean()
        assert abs(scaler.mean_[i] - expected_mean) < 1e-3, (
            f"Scaler mean for '{col}' does not match training mean. "
            "Possible data leakage: scaler may have been fitted on full dataset."
        )


def test_numeric_features_are_scaled(splits, processed):
    """Scaled numeric columns must have mean ≈ 0 and std ≈ 1 on training data."""
    _, _, X_train_proc, _ = splits  # unused here; use processed
    preprocessor, X_train_proc, _ = processed

    # Numeric features occupy the first len(NUMERIC_FEATURES) columns.
    for i in range(len(NUMERIC_FEATURES)):
        col_values = X_train_proc[:, i]
        assert abs(col_values.mean()) < 0.01, f"Numeric column {i} mean not near 0."
        assert abs(col_values.std() - 1.0) < 0.01, f"Numeric column {i} std not near 1."
