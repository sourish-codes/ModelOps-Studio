"""Training lifecycle unit and MLflow-backed integration tests."""

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from modelops.datasets import synthetic
from modelops.store import Store
from modelops.training import (
    MAX_QUEUE,
    TERMINAL,
    TrainingService,
    checksum,
    evaluate_gate,
    normalize_config,
    split_indices,
)


def wait_job(store, job_id, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = store.get("jobs", job_id)
        if job["status"] in TERMINAL:
            return job
        time.sleep(0.15)
    pytest.fail(f"Job did not finish: {store.get('jobs', job_id)}")


@pytest.fixture
def setup(tmp_path):
    store = Store(tmp_path)
    ds = synthetic(store, "classification", "test", seed=42, rows=400)
    return store, ds


def test_config_rejects_algorithm_leakage_unbounded_params(setup):
    store, ds = setup
    base = {"dataset_id": ds["id"]}
    config = normalize_config(store, base)
    assert config["target"] not in config["features"]
    assert config["split"] == "stratified"
    for invalid in (
        {"algorithm": "import_anything"},
        {"algorithm": "ridge"},
        {"features": [ds["target"]]},
        {"hyperparameters": {"n_estimators": 10000}},
        {"hyperparameters": {"n_jobs": 99}},
        {"hyperparameters": {"n_estimators": True}},
        {"seed": True},
        {"validation_fraction": 0.5},
        {"test_fraction": 0.4, "validation_fraction": 0.4},
        {"timeout_seconds": 100000},
    ):
        with pytest.raises(ValueError):
            normalize_config(store, {**base, **invalid})
    with pytest.raises(KeyError):
        normalize_config(store, {"dataset_id": "no-such-dataset"})


def test_splits_are_reproducible_disjoint_and_stratified(setup):
    store, ds = setup
    y = pd.Series([0] * 300 + [1] * 100)
    config = normalize_config(store, {"dataset_id": ds["id"], "seed": 123})
    first = split_indices(y, config)
    second = split_indices(y, config)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert len(set(first[0]) & set(first[1])) == 0
    assert len(set(first[0]) & set(first[2])) == 0
    assert len(set(first[1]) & set(first[2])) == 0
    assert sum(map(len, first)) == len(y)
    assert all(abs(float(y.iloc[part].mean()) - 0.25) < 0.03 for part in first)
    chronological = split_indices(y, {**config, "problem": "regression", "split": "chronological"})
    assert max(chronological[0]) < min(chronological[1]) < max(chronological[1]) < min(chronological[2])


def test_queue_bound_and_cancel_without_start(setup):
    store, ds = setup
    service = TrainingService(store)
    jobs = [service.submit({"dataset_id": ds["id"]}, "engineer") for _ in range(MAX_QUEUE)]
    with pytest.raises(ValueError, match="queue"):
        service.submit({"dataset_id": ds["id"]}, "engineer")
    cancelled = service.cancel(jobs[0]["id"], "engineer")
    assert cancelled["status"] == "cancelled"
    assert service.submit({"dataset_id": ds["id"]}, "engineer")["status"] == "queued"
    with pytest.raises(ValueError):
        service.cancel(jobs[0]["id"], "engineer")


def test_worker_recovery_marks_interrupted_before_new_work(setup):
    store, ds = setup
    service = TrainingService(store)
    job = service.submit({"dataset_id": ds["id"]}, "engineer")
    job["status"] = "training"
    store.put("jobs", job["id"], job)
    service.start()
    try:
        assert store.get("jobs", job["id"])["status"] == "interrupted"
    finally:
        service.stop()


def test_quality_gate_fails_closed_for_corruption_and_policy(setup):
    store, ds = setup
    path = store.root / "models" / "fake.joblib"
    path.parent.mkdir()
    path.write_bytes(b"example internal record")
    model = {
        "id": "fake",
        "name": "Risk",
        "version": 1,
        "problem": "classification",
        "dataset_id": ds["id"],
        "artifact": "models/fake.joblib",
        "checksum": checksum(path),
        "features": ["amount"],
        "schema": {"amount": "numeric"},
        "metrics": {"f1": 0.7, "samples": 50, "artifact_bytes": path.stat().st_size, "latency_p95_ms": 5.0},
        "evaluation": {"release_evidence_split": "heldout", "baseline": {"f1": 0.4}},
        "status": "candidate",
    }
    store.put("models", "fake", model)
    failed = evaluate_gate(store, "fake", {"min_f1": 0.9}, "reviewer")
    assert not failed["passed"]
    assert store.get("models", "fake")["status"] == "rejected"
    passed = evaluate_gate(store, "fake", {"min_f1": 0.6, "baseline_tolerance": 0.0}, "reviewer")
    assert passed["passed"]
    assert store.get("models", "fake")["status"] == "evaluated"
    path.write_bytes(b"tampered")
    corrupt = evaluate_gate(store, "fake", {"min_f1": 0.6}, "reviewer")
    assert not corrupt["passed"]
    assert any(not c["passed"] and c["name"] == "artifact_integrity" for c in corrupt["checks"])
    with pytest.raises(ValueError):
        evaluate_gate(store, "fake", {"unknown": 1}, "reviewer")
    current = store.get("models", "fake")
    current.update(status="superseded", approved_at="2026-01-01T00:00:00Z")
    store.put("models", "fake", current)
    with pytest.raises(ValueError):
        evaluate_gate(store, "fake", {"min_f1": 0.6}, "reviewer")
    current.update(status="candidate")
    store.put("models", "fake", current)
    with pytest.raises(ValueError):
        evaluate_gate(store, "fake", {"min_f1": 0.6}, "reviewer")


def test_active_worker_cancel_never_publishes_candidate(setup):
    store, ds = setup
    service = TrainingService(store)
    job = service.submit({"dataset_id": ds["id"], "algorithm": "random_forest"}, "engineer")
    service.start()
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            current = store.get("jobs", job["id"])
            if current["status"] != "queued":
                break
            time.sleep(0.02)
        assert current["status"] in {"validating", "preprocessing", "training", "evaluating", "saving"}
        service.cancel(job["id"], "engineer")
        result = wait_job(store, job["id"], timeout=30)
        assert result["status"] == "cancelled"
        assert result["model_id"] is None
        assert not store.list("models")
    finally:
        service.stop()


@pytest.mark.parametrize(
    "problem,algorithm,expected", [("classification", "logistic_regression", "f1"), ("regression", "ridge", "rmse")]
)
def test_real_mlflow_training_and_immutable_candidate(tmp_path, problem, algorithm, expected):
    mlflow = pytest.importorskip("mlflow")
    store = Store(tmp_path)
    dataset = synthetic(store, problem, "test", seed=42, rows=400)
    service = TrainingService(store)
    service.start()
    try:
        job = service.submit(
            {
                "dataset_id": dataset["id"],
                "algorithm": algorithm,
                "seed": 21,
                "model_name": problem,
                "timeout_seconds": 120,
            },
            "engineer",
        )
        final = wait_job(store, job["id"])
        assert final["status"] == "completed", final.get("error")
        assert final["progress"] == 100
        assert len(final["events"]) >= 6
        assert final["mlflow_run_id"]
        model = store.get("models", final["model_id"])
        assert model["status"] == "candidate"
        assert model["version"] == 1
        assert model["dataset_id"] == dataset["id"]
        assert model["checksum"] == checksum(store.root / model["artifact"])
        assert expected in model["metrics"]
        assert model["evaluation"]["release_evidence_split"] == "heldout"
        assert sum(model["evaluation"]["splits"][k] for k in ("train", "validation", "test")) == dataset["rows"]
        loaded = joblib.load(store.root / model["artifact"])
        assert loaded["features"] == model["features"]
        assert len(loaded["pipeline"].predict(pd.DataFrame([model["warmup_input"]]))) == 1
        mlflow.set_tracking_uri("sqlite:///" + (store.root / "mlflow" / "tracking.sqlite3").as_posix())
        run = mlflow.tracking.MlflowClient().get_run(final["mlflow_run_id"])
        assert run.info.status == "FINISHED"
        assert "test_" + expected in run.data.metrics
    finally:
        service.stop()


def test_supervisor_read_failure_reaps_owned_process_before_next_job(setup, monkeypatch):
    import threading
    import modelops.training as training_module

    store, ds = setup
    service = TrainingService(store)
    jobs = [service.submit({"dataset_id": ds["id"]}, "engineer") for _ in range(2)]
    processes = []
    original_get = store.get
    injected = False

    class FakeProcess:
        def __init__(self):
            self.exited = False
            self.terminated = False
            self.waited = False

        def poll(self):
            return 0 if self.exited else None

        def terminate(self):
            self.terminated = True
            self.exited = True

        def wait(self, timeout=None):
            self.waited = True
            assert self.exited
            return 0

    def fake_popen(*args, **kwargs):
        if processes:
            # The supervisor must terminate AND wait for #1 before starting #2.
            assert processes[0].terminated and processes[0].waited
        proc = FakeProcess()
        processes.append(proc)
        if len(processes) == 2:
            proc.exited = True
        return proc

    def transient_store_get(collection, record_id):
        nonlocal injected
        if (
            collection == "jobs"
            and threading.current_thread().name == "modelops-dispatcher"
            and processes
            and not injected
        ):
            injected = True
            raise OSError("simulated transient supervision read error")
        return original_get(collection, record_id)

    monkeypatch.setattr(store, "get", transient_store_get)
    monkeypatch.setattr(training_module.subprocess, "Popen", fake_popen)
    service.start()
    try:
        for job in jobs:
            assert wait_job(store, job["id"], timeout=15)["status"] == "failed"
        assert injected and len(processes) == 2
        assert processes[0].terminated and processes[0].waited
    finally:
        service.stop()
    assert service._proc is None


def test_stop_reaps_process_even_when_dispatcher_does_not_join(setup):
    import subprocess

    store, _ = setup
    service = TrainingService(store)

    class StubbornProcess:
        exited = False
        terminate_called = False
        kill_called = False
        waited = False

        def poll(self):
            return 0 if self.exited else None

        def terminate(self):
            self.terminate_called = True

        def kill(self):
            self.kill_called = True
            self.exited = True

        def wait(self, timeout=None):
            if not self.exited:
                raise subprocess.TimeoutExpired("owned worker", timeout)
            self.waited = True
            return 0

    class BlockedDispatcher:
        def join(self, timeout=None):
            assert timeout == 8

        def is_alive(self):
            return True

    proc = StubbornProcess()
    service._proc = proc
    service._thread = BlockedDispatcher()
    with pytest.raises(RuntimeError, match="dispatcher did not stop"):
        service.stop()
    assert proc.terminate_called and proc.kill_called and proc.waited
    assert service._proc is None
    assert service._stop.is_set()


def test_orphan_artifact_recovery_quarantines_generated_names_not_registered_or_unrelated(setup):
    store, _ = setup
    model_dir = store.root / "models"
    model_dir.mkdir()
    registered = model_dir / ("a" * 32 + ".joblib")
    orphan = model_dir / ("b" * 32 + ".joblib")
    unrelated = model_dir / "manual.joblib"
    for file in (registered, orphan, unrelated):
        file.write_bytes(file.name.encode())
    store.put("models", "a" * 32, {"id": "a" * 32, "artifact": registered.relative_to(store.root).as_posix()})
    service = TrainingService(store)
    service.start()
    try:
        assert registered.is_file() and unrelated.is_file()
        assert not orphan.exists()
        recovered = store.root / "quarantine" / orphan.name
        assert recovered.read_bytes() == orphan.name.encode()
        events = store.list("audit")
        assert any(e["event"] == "training.artifact_quarantined" and e["resource"] == "b" * 32 for e in events)
    finally:
        service.stop()
