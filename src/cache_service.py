import hashlib
import json
import time

_cache: dict = {}
TTL_SECONDS = 3600  # 1 hour


def _make_key(patient_data: dict) -> str:
    serialized = json.dumps(patient_data, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


def get(patient_data: dict):
    key = _make_key(patient_data)
    entry = _cache.get(key)
    if entry and (time.time() - entry["ts"]) < TTL_SECONDS:
        return entry["value"]
    return None


def set(patient_data: dict, result: dict) -> None:
    key = _make_key(patient_data)
    _cache[key] = {"value": result, "ts": time.time()}


def size() -> int:
    return len(_cache)


def clear() -> None:
    _cache.clear()
