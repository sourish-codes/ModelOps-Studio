import time
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from modelops.main import create_app
from modelops.security import local_tokens


def wait_job(client, token, id):
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        r = client.get(f"/v1/training/jobs/{id}", headers=token)
        assert r.status_code == 200, r.text
        job = r.json()
        if job["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            assert job["status"] == "completed", job
            return job
        time.sleep(0.2)
    raise AssertionError("Training job timed out")


def test_auth_and_validation(tmp_path):
    app = create_app(tmp_path, run_worker=False)
    tokens = local_tokens(tmp_path)
    h = lambda role: {"Authorization": "Bearer " + tokens[role]}
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/v1/state").status_code == 401
        assert c.get("/v1/state", headers=h("viewer")).status_code == 200
        assert c.get("/v1/state", headers=h("predictor")).status_code == 403
        assert c.post("/v1/datasets/synthetic", headers=h("viewer"), json={"rows": 400}).status_code == 403
        assert (
            c.post(
                "/v1/datasets/synthetic", headers={**h("admin"), "Origin": "https://evil.example"}, json={"rows": 400}
            ).status_code
            == 403
        )
        assert c.post("/v1/datasets/synthetic", headers=h("engineer"), json={"rows": -1}).status_code == 422
        invalid = c.post(
            "/v1/datasets",
            headers=h("admin"),
            data={"name": "bad", "target": "risk", "problem": "classification"},
            files={"file": ("bad.py", b"print(1)")},
        )
        assert invalid.status_code == 400
        assert tokens["admin"] not in c.get("/v1/state", headers=h("admin")).text
        assert c.post("/v1/predict", headers=h("viewer"), json={"features": {}}).status_code == 403
        assert (
            c.post("/v1/deployments", headers=h("engineer"), json={"model_id": "fake", "reason": "test"}).status_code
            == 403
        )


@pytest.mark.integration
def test_real_lifecycle(tmp_path):
    app = create_app(tmp_path)
    tokens = local_tokens(tmp_path)
    h = lambda role: {"Authorization": "Bearer " + tokens[role]}
    with TestClient(app) as c:
        r = c.post("/v1/datasets/synthetic", headers=h("engineer"), json={"rows": 600, "seed": 42})
        assert r.status_code == 201, r.text
        data = r.json()
        r = c.post(
            "/v1/training/jobs",
            headers=h("engineer"),
            json={"dataset_id": data["id"], "algorithm": "logistic_regression", "name": "Risk"},
        )
        assert r.status_code == 202, r.text
        job = wait_job(c, h("engineer"), r.json()["id"])
        mid = job["model_id"]
        assert job.get("mlflow_run_id")
        r = c.post(f"/v1/models/{mid}/approve", headers=h("reviewer"), json={"reason": "Before gate"})
        assert r.status_code == 400, r.text
        r = c.post(f"/v1/models/{mid}/evaluate", headers=h("engineer"), json={"policy": {"min_f1": 1}})
        assert r.status_code == 200 and not r.json()["passed"], r.text
        r = c.post(
            f"/v1/models/{mid}/evaluate", headers=h("engineer"), json={"policy": {"min_f1": 0, "min_samples": 20}}
        )
        assert r.status_code == 200 and r.json()["passed"], r.text
        assert (
            c.post(f"/v1/models/{mid}/approve", headers=h("engineer"), json={"reason": "self review"}).status_code
            == 403
        )
        r = c.post(f"/v1/models/{mid}/approve", headers=h("reviewer"), json={"reason": "Verified gate evidence"})
        assert r.status_code == 200, r.text
        r = c.post("/v1/deployments", headers=h("admin"), json={"model_id": mid, "reason": "First release"})
        assert r.status_code == 201, r.text
        sample = {"amount": 200.0, "frequency": 4, "region": "north", "merchant_risk": 0.3, "device_age_days": 120}
        # Pull actual valid category from the versioned dataset rather than assume fixture labels.
        inspect = c.get(f"/v1/datasets/{data['id']}", headers=h("viewer")).json()
        sample = {k: v for k, v in inspect["preview"][0].items() if k != "risk"}
        r = c.post("/v1/predict", headers=h("predictor"), json={"features": sample})
        assert r.status_code == 200, r.text
        pred = r.json()
        assert pred["model_id"] == mid
        r = c.post(
            "/v1/feedback",
            headers=h("predictor"),
            json={"prediction_id": pred["id"], "outcome": int(inspect["preview"][0]["risk"])},
        )
        assert r.status_code == 200, r.text
        r = c.post("/v1/feedback", headers=h("predictor"), json={"prediction_id": pred["id"], "outcome": 1})
        assert r.status_code >= 400, r.text
        r = c.post("/v1/drift/check", headers=h("engineer"), json={"model_id": mid})
        assert r.status_code == 200, r.text
        assert c.get("/v1/state", headers=h("viewer")).json()["monitoring"]["requests"] >= 1
        r = c.post(
            "/v1/retraining/jobs",
            headers=h("engineer"),
            json={"dataset_id": data["id"], "model_id": mid, "reason": "Manual supervised retraining"},
        )
        assert r.status_code == 202, r.text
        next_id = wait_job(c, h("engineer"), r.json()["job_id"])["model_id"]
        assert next_id != mid
        assert c.post(f"/v1/models/{next_id}/evaluate", headers=h("engineer"), json={"policy": {"min_f1": 0}}).json()[
            "passed"
        ]
        assert (
            c.post(
                f"/v1/models/{next_id}/approve", headers=h("reviewer"), json={"reason": "Reviewed second candidate"}
            ).status_code
            == 200
        )
        r = c.post("/v1/deployments", headers=h("admin"), json={"model_id": next_id, "reason": "Second release"})
        assert r.status_code == 201, r.text
        assert c.post("/v1/predict", headers=h("predictor"), json={"features": sample}).json()["model_id"] == next_id
        r = c.post("/v1/deployments/rollback", headers=h("admin"), json={"reason": "Restore prior healthy model"})
        assert r.status_code == 200, r.text
        assert c.post("/v1/predict", headers=h("predictor"), json={"features": sample}).json()["model_id"] == mid
        assert c.get("/v1/audit", headers=h("viewer")).json()
    with TestClient(create_app(tmp_path)) as c:
        assert c.post("/v1/predict", headers=h("predictor"), json={"features": sample}).json()["model_id"] == mid
