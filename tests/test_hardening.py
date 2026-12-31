from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread, Event
from types import SimpleNamespace
from unittest.mock import patch
import time
import pytest
from fastapi.testclient import TestClient
from modelops.main import create_app
from modelops.security import local_tokens, RuntimeLock
from modelops.launch import open_when_started
from modelops.store import Store


def test_runtime_lock_serializes_api_owners(tmp_path):
    s = Store(tmp_path)
    one = RuntimeLock(s.root)
    try:
        with pytest.raises(RuntimeError, match="Another ModelOps"):
            RuntimeLock(s.root)
    finally:
        one.close()
    two = RuntimeLock(s.root)
    two.close()


def test_browser_only_after_actual_bind():
    opened = []
    not_bound = SimpleNamespace(should_exit=True, started=False)
    assert not open_when_started(not_bound, "http://127.0.0.1:12345", "testing-only", timeout=0.1, opener=opened.append)
    assert opened == []
    bound = SimpleNamespace(should_exit=False, started=True)
    assert open_when_started(bound, "http://[::1]:8009", "testing-only", opener=opened.append)
    assert opened == ["http://[::1]:8009/#token=testing-only"]


def test_schedule_disable_race(tmp_path):
    app = create_app(tmp_path, run_worker=False)
    store = app.state.store
    store.put(
        "datasets",
        "data",
        {
            "id": "data",
            "target": "target",
            "problem": "classification",
            "columns": ["feature", "target"],
            "schema": {"feature": "numeric", "target": "numeric"},
        },
    )
    store.put("jobs", "job", {"id": "job", "config": {"dataset_id": "data", "features": ["feature"]}})
    store.put(
        "models",
        "model",
        {
            "id": "model",
            "dataset_id": "data",
            "job_id": "job",
            "name": "model",
            "problem": "classification",
            "target": "target",
        },
    )
    store.put(
        "schedules",
        "schedule",
        {
            "id": "schedule",
            "model_id": "model",
            "dataset_id": "data",
            "reason": "test",
            "interval_minutes": 15,
            "enabled": True,
            "next_at": time.time() - 1,
        },
    )
    started = Event()
    unblock = Event()

    def submit(*args, **kwargs):
        started.set()
        assert unblock.wait(5)
        return {"id": "new-job"}

    headers = {"Authorization": "Bearer " + local_tokens(tmp_path)["admin"]}
    with TestClient(app) as c:
        with patch.object(app.state.training, "submit", side_effect=submit):
            t = Thread(target=app.state.schedule_tick)
            t.start()
            try:
                assert started.wait(5)
                r = c.delete("/v1/retraining/schedules/schedule", headers=headers)
                assert r.status_code == 200 and not r.json()["enabled"]
            finally:
                unblock.set()
                t.join(5)
        assert not store.get("schedules", "schedule")["enabled"]
        assert store.get("schedules", "schedule")["last_result"] == "queued"


def test_forged_host_and_oversized_request(tmp_path):
    app = create_app(tmp_path, run_worker=False)
    headers = {"Authorization": "Bearer " + local_tokens(tmp_path)["admin"]}
    with TestClient(app) as c:
        assert c.get("/v1/state", headers={**headers, "Host": "unknown.example"}).status_code == 400
        r = c.post("/v1/datasets/synthetic", headers={**headers, "Content-Length": "999999999"}, json={})
        assert r.status_code == 413
