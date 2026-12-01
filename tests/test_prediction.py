# test_prediction.py - Model training and evaluation tests
#
# Run from the project root:
#   pytest tests/test_prediction.py -v

import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import (
    build_preprocessor,
    fit_transform_train,
    load_data,
    split_features_target,
    split_train_test,
    transform_test,
    validate_dataset,
)
from src.train import MODELS_DIR, evaluate_model, train_model


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def data_splits():
    df = load_data()
    validate_dataset(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    preprocessor  = build_preprocessor()
    X_train_proc  = fit_transform_train(preprocessor, X_train)
    X_test_proc   = transform_test(preprocessor, X_test)
    return X_train_proc, X_test_proc, y_train, y_test


@pytest.fixture(scope="module")
def trained_rf(data_splits):
    X_train, _, y_train, _ = data_splits
    return train_model(X_train, y_train)


# ---------------------------------------------------------------------------
# 1. Model trains successfully
# ---------------------------------------------------------------------------

def test_rf_is_fitted(trained_rf):
    assert hasattr(trained_rf, "estimators_")
    assert len(trained_rf.estimators_) == 200


# ---------------------------------------------------------------------------
# 2. Predictions have correct dimensions
# ---------------------------------------------------------------------------

def test_rf_predict_shape(trained_rf, data_splits):
    _, X_test, _, y_test = data_splits
    assert trained_rf.predict(X_test).shape == (len(y_test),)


# ---------------------------------------------------------------------------
# 3. Predicted labels are valid (0 or 1 only)
# ---------------------------------------------------------------------------

def test_rf_valid_labels(trained_rf, data_splits):
    _, X_test, _, _ = data_splits
    assert set(trained_rf.predict(X_test)).issubset({0, 1})


# ---------------------------------------------------------------------------
# 4. predict_proba shape and validity
# ---------------------------------------------------------------------------

def test_rf_predict_proba_shape(trained_rf, data_splits):
    _, X_test, _, _ = data_splits
    assert trained_rf.predict_proba(X_test).shape == (X_test.shape[0], 2)


def test_rf_proba_sums_to_one(trained_rf, data_splits):
    _, X_test, _, _ = data_splits
    assert np.allclose(trained_rf.predict_proba(X_test).sum(axis=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Evaluation metrics are in valid ranges and above baseline
# ---------------------------------------------------------------------------

def test_rf_metrics_range(trained_rf, data_splits):
    _, X_test, _, y_test = data_splits
    metrics = evaluate_model(trained_rf, X_test, y_test)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0.0 <= metrics[key] <= 1.0, f"{key} out of range: {metrics[key]}"


def test_rf_roc_auc_above_random(trained_rf, data_splits):
    _, X_test, _, y_test = data_splits
    metrics = evaluate_model(trained_rf, X_test, y_test)
    assert metrics["roc_auc"] > 0.70, f"ROC-AUC too low: {metrics['roc_auc']}"


# ---------------------------------------------------------------------------
# 6. Saved model can be reloaded and used
# ---------------------------------------------------------------------------

def test_rf_model_saved(trained_rf):
    assert (MODELS_DIR / "random_forest.joblib").exists()


def test_rf_reload_and_predict(data_splits):
    _, X_test, _, _ = data_splits
    model = joblib.load(MODELS_DIR / "random_forest.joblib")
    assert model.predict(X_test).shape[0] == X_test.shape[0]
