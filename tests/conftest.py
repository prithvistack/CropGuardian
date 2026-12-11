"""Every test gets its own empty sensor-history store in a temp folder, so no
test reads or writes data/sensor_history.db (or a demo DB) on this machine."""

from __future__ import annotations

import pytest

from pipeline import sensor_history


@pytest.fixture(autouse=True)
def isolated_sensor_history(tmp_path, monkeypatch):
    for var in (sensor_history.ENV_DB_PATH, sensor_history.ENV_DEMO, sensor_history.ENV_MODE):
        monkeypatch.delenv(var, raising=False)
    store = sensor_history.SensorHistoryStore(tmp_path / "sensor_history.db", demo=False)
    sensor_history.set_store(store)
    yield store
    store.stop(timeout=1)
    sensor_history.set_store(None)
