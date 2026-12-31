"""Release, rollback, telemetry, drift and concurrency verification."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import tempfile
import threading
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from modelops.release import ReleaseService
from modelops.store import Store


def fixture_model(store, model_id, version, label=0, state="approved", problem="classification"):
    root = store.root / "models"
    root.mkdir(exist_ok=True)
    features = ["amount", "region"]
    schema = {"amount": "numeric", "region": "categorical"}
    prep = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), ["amount"]),
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                ["region"],
            ),
        ]
    )
    estimator = (
        DummyClassifier(strategy="constant", constant=label)
        if problem == "classification"
        else DummyRegressor(strategy="constant", constant=label)
    )
    pipeline = Pipeline([("preprocess", prep), ("estimator", estimator)])
    x = pd.DataFrame(
        {
            "amount": list(range(100)),
            "region": ["north", "south"] * 50,
        }
    )
    y = [0, 1] * 50 if problem == "classification" else list(range(100))
    pipeline.fit(x, y)
    path = root / f"{model_id}.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "features": features,
            "schema": schema,
            "problem": problem,
            "model_id": model_id,
            "target": "risk",
        },
        path,
    )
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {
        "id": model_id,
        "name": "Risk",
        "version": version,
        "algorithm": "dummy_fixture",
        "problem": problem,
        "dataset_id": "fixture-dataset",
        "job_id": "fixture-job",
        "artifact": path.relative_to(store.root).as_posix(),
        "checksum": checksum,
        "metrics": {"f1": 0.9},
        "evaluation": {},
        "reference": {
            "amount": {"kind": "numeric", "values": list(range(100)), "missing": 0, "count": 100},
            "region": {"kind": "categorical", "counts": {"north": 50, "south": 50}, "missing": 0, "count": 100},
        },
        "features": features,
        "schema": schema,
        "warmup_input": {"amount": 5.0, "region": None},
        "status": state,
        "gate": {"passed": True},
    }
    store.put("models", model_id, record)
    return record


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name))
        self.first = fixture_model(self.store, "one", 1, 0)
        self.second = fixture_model(self.store, "two", 2, 1)
        self.service = ReleaseService(self.store)

    def tearDown(self):
        self.temp.cleanup()

    def test_gate_authorization_and_failed_release_preserve_active(self):
        self.service.deploy("one", "operator", "first")
        self.second["status"] = "candidate"
        self.store.put("models", "two", self.second)
        with self.assertRaisesRegex(ValueError, "approved"):
            self.service.deploy("two", "operator", "unapproved")
        self.second["status"] = "approved"
        self.second["gate"] = {"passed": False}
        self.store.put("models", "two", self.second)
        with self.assertRaisesRegex(ValueError, "gate"):
            self.service.deploy("two", "operator", "failed gate")
        self.assertEqual(self.service.active["model_id"], "one")
        self.assertEqual(self.service.predict({"amount": 10, "region": "north"})["prediction"], 0)
        self.assertEqual(sum(d["status"] == "failed" for d in self.store.list("deployments")), 2)

    def test_artifact_integrity_and_path_guard(self):
        self.service.deploy("one", "operator", "first")
        path = self.store.root / self.second["artifact"]
        path.write_bytes(path.read_bytes() + b"tampered")
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.service.deploy("two", "operator", "corrupt")
        self.assertEqual(self.service.active["model_id"], "one")
        self.second["artifact"] = "../escape.joblib"
        self.store.put("models", "two", self.second)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.service.deploy("two", "operator", "unsafe")
        self.assertEqual(self.service.predict({"amount": 5, "region": "south"})["model_id"], "one")

    def test_release_switch_rollback_restart_and_audit(self):
        a = self.service.deploy("one", "operator", "release 1")
        self.assertEqual(a["status"], "active")
        with self.assertRaisesRegex(ValueError, "previous"):
            self.service.rollback("operator", "none")
        self.service.deploy("two", "operator", "release 2")
        result = self.service.predict({"amount": 4, "region": None})
        self.assertEqual(result["prediction"], 1)
        self.assertEqual(result["model_version"], 2)
        restarted = ReleaseService(self.store)
        self.assertEqual(restarted.active["model_id"], "two")
        self.assertEqual(restarted.predict({"amount": None, "region": "north"})["prediction"], 1)
        back = restarted.rollback("operator", "restore known model")
        self.assertEqual(back["action"], "rollback")
        self.assertEqual(back["model_id"], "one")
        self.assertEqual(restarted.predict({"amount": 4, "region": "north"})["prediction"], 0)
        self.assertEqual(self.store.get("models", "one")["status"], "deployed")
        self.assertTrue(any(e["event"] == "release.rollback" for e in self.store.list("audit")))

    def test_input_validation_feedback_and_measured_monitoring(self):
        self.service.deploy("one", "operator")
        record = self.service.predict({"amount": 13.456789, "region": "sensitive-raw-input"})
        stored = self.store.get("prediction_events", record["id"])
        self.assertNotIn("sensitive-raw-input", str(stored))
        self.assertNotIn("13.456789", str(stored))
        self.assertIsInstance(stored["feature_bins"]["amount"], int)
        self.assertEqual(stored["feature_bins"]["region"], -1)
        self.assertGreaterEqual(record["latency_ms"], 0)
        with self.assertRaises(ValueError):
            self.service.predict({"amount": float("inf"), "region": "north"})
        with self.assertRaises(ValueError):
            self.service.predict({"amount": 3, "wrong": "north"})
        fb = self.service.feedback(record["id"], "0", "reviewer")
        self.assertEqual(fb["outcome"], 0)
        with self.assertRaisesRegex(ValueError, "already"):
            self.service.feedback(record["id"], 1, "reviewer")
        overview = self.service.overview()
        self.assertEqual(overview["requests"], 3)
        self.assertEqual(overview["successes"], 1)
        self.assertEqual(overview["errors"], 2)
        self.assertEqual(overview["performance"]["accuracy"], 1.0)
        self.assertEqual(overview["performance"]["feedback_count"], 1)
        self.assertIsNotNone(overview["p95_ms"])
        self.assertEqual(self.service.drift_check()["status"], "insufficient_data")

    def test_drift_controlled_stable_shifted_and_alert_deduplication(self):
        self.service.deploy("one", "operator")
        for i in range(100):
            self.service.predict({"amount": i, "region": "north" if i % 2 == 0 else "south"})
        stable = self.service.drift_check()
        self.assertEqual(stable["status"], "stable")
        self.assertLess(stable["features"][0]["psi"], 0.01)
        self.service.deploy("two", "operator")
        for i in range(40):
            self.service.predict({"amount": 1000 + i, "region": "new"})
        report = self.service.drift_check()
        self.assertEqual(report["status"], "drift_detected")
        numeric, category = report["features"]
        self.assertGreater(numeric["ks_statistic"], 0.9)
        self.assertGreater(numeric["psi"], 0.25)
        self.assertGreater(category["js_divergence"], 0.5)
        self.assertEqual(category["new_category_rate"], 1.0)
        self.service.drift_check()
        alerts = [a for a in self.store.list("alerts") if a["category"] == "feature_drift"]
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["count"], 2)
        self.assertEqual(self.service.acknowledge(alerts[0]["id"], "reviewer")["status"], "acknowledged")

    def test_concurrent_prediction_keeps_captured_model(self):
        self.service.deploy("one", "operator")
        entered = threading.Event()
        release = threading.Event()
        real_infer = self.service._infer

        def paused(runtime, features):
            if threading.current_thread().name.startswith("inflight"):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("in-flight test timed out")
            return real_infer(runtime, features)

        self.service._infer = paused
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="inflight") as pool:
            future = pool.submit(self.service.predict, {"amount": 5, "region": "north"})
            self.assertTrue(entered.wait(3))
            try:
                self.service.deploy("two", "operator")
                self.assertEqual(self.service.active["model_id"], "two")
            finally:
                release.set()
            self.assertEqual(future.result(timeout=5)["model_id"], "one")
        self.assertEqual(self.service.predict({"amount": 5, "region": "north"})["model_id"], "two")

    def test_concurrent_release_only_one_promotion(self):
        self.service.deploy("one", "operator")

        def deploy():
            try:
                return self.service.deploy("two", "operator")["status"]
            except ValueError:
                return "blocked"

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: deploy(), range(2)))
        self.assertCountEqual(results, ["active", "blocked"])
        self.assertEqual(self.service.active["model_id"], "two")

    def test_interrupted_release_recovery_and_corruption_after_restart(self):
        self.service.deploy("one", "operator")
        self.store.put(
            "deployments",
            "interrupted",
            {
                "id": "interrupted",
                "model_id": "two",
                "status": "preparing",
            },
        )
        restored = ReleaseService(self.store)
        self.assertEqual(restored.active["model_id"], "one")
        self.assertEqual(self.store.get("deployments", "interrupted")["status"], "failed")
        (self.store.root / self.first["artifact"]).write_bytes(b"tampered")
        corrupted = ReleaseService(self.store)
        self.assertFalse(corrupted.active["healthy"])
        with self.assertRaisesRegex(ValueError, "healthy"):
            corrupted.predict({"amount": 2, "region": "north"})

    def test_regression_feedback_and_schema_compatibility(self):
        third = fixture_model(self.store, "three", 3, 10.0, problem="regression")
        self.service.deploy("three", "operator")
        result = self.service.predict({"amount": 8, "region": "south"})
        self.assertEqual(result["prediction"], 10.0)
        self.service.feedback(result["id"], 7.0, "reviewer")
        self.assertEqual(self.service.overview()["performance"]["mae"], 3.0)
        self.assertEqual(self.service.overview()["performance"]["rmse"], 3.0)
        with self.assertRaisesRegex(ValueError, "schema"):
            self.service.deploy("one", "operator", "different endpoint contract")
        self.assertEqual(self.service.active["model_id"], third["id"])


if __name__ == "__main__":
    unittest.main()
