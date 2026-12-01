import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import cache_service

PATIENT_A = {"BMI": 27.5, "Age": 5, "HighBP": 1}
PATIENT_B = {"BMI": 22.0, "Age": 3, "HighBP": 0}
RESULT_A  = {"prob": 0.72, "pred": 1, "recommendations": ["Lose weight"]}


def setup_function():
    cache_service.clear()


def test_cache_miss_returns_none():
    assert cache_service.get(PATIENT_A) is None


def test_cache_hit_returns_result():
    cache_service.set(PATIENT_A, RESULT_A)
    assert cache_service.get(PATIENT_A) == RESULT_A


def test_different_patients_dont_collide():
    cache_service.set(PATIENT_A, RESULT_A)
    assert cache_service.get(PATIENT_B) is None


def test_size_increments():
    assert cache_service.size() == 0
    cache_service.set(PATIENT_A, RESULT_A)
    assert cache_service.size() == 1
    cache_service.set(PATIENT_B, {"prob": 0.2, "pred": 0, "recommendations": []})
    assert cache_service.size() == 2


def test_clear_empties_cache():
    cache_service.set(PATIENT_A, RESULT_A)
    cache_service.clear()
    assert cache_service.size() == 0
    assert cache_service.get(PATIENT_A) is None


def test_same_data_same_key():
    cache_service.set(PATIENT_A, RESULT_A)
    # Slightly reordered dict — should still hit the same cache entry
    reordered = {"Age": 5, "BMI": 27.5, "HighBP": 1}
    assert cache_service.get(reordered) == RESULT_A


def test_ttl_expiry(monkeypatch):
    cache_service.set(PATIENT_A, RESULT_A)
    # Fake time to be past TTL
    monkeypatch.setattr(cache_service, "TTL_SECONDS", -1)
    assert cache_service.get(PATIENT_A) is None
