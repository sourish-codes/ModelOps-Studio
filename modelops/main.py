"""ModelOps Studio local-first FastAPI control plane."""

from __future__ import annotations
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
import os
import platform
import threading
import time
import logging
from datetime import datetime, timezone
from urllib.parse import urlparse
from fastapi import FastAPI, Depends, HTTPException, Request, UploadFile, File, Form, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field
import psutil
from .store import Store, now, uid
from .security import Auth, RuntimeLock
from . import datasets
from .training import TrainingService, evaluate_gate
from .release import ReleaseService

log = logging.getLogger("modelops")
READ_ROLES = {"admin", "engineer", "reviewer", "viewer"}
BUILD_ROLES = {"admin", "engineer"}
REVIEW_ROLES = {"admin", "reviewer"}
SERVE_ROLES = {"admin", "engineer", "predictor"}
UPLOAD_MAX = int(os.getenv("MODELOPS_UPLOAD_BYTES", 10485760))
MAX_BODY = UPLOAD_MAX + 65536
APP_ROOT = Path(__file__).resolve().parent.parent


class BodyLimit:
    def __init__(self, app, maximum: int):
        self.app = app
        self.maximum = maximum

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        # Read bounded body then replay. Never buffer beyond the cap.
        headers = dict(scope.get("headers", []))
        if scope.get("method") in {"POST", "PUT", "PATCH"}:
            try:
                n = int(headers.get(b"content-length", b"0"))
            except ValueError:
                n = self.maximum + 1
            chunks = []
            total = 0
            if n <= self.maximum:
                while True:
                    msg = await receive()
                    if msg["type"] != "http.request":
                        return
                    chunk = msg.get("body", b"")
                    total += len(chunk)
                    if total > self.maximum:
                        break
                    chunks.append(chunk)
                    if not msg.get("more_body"):
                        break
            if n > self.maximum or total > self.maximum:
                response = JSONResponse({"detail": "Request exceeds the configured size limit"}, status_code=413)
                await response(scope, receive, send)
                return
            body = b"".join(chunks)
            done = False

            async def replay():
                nonlocal done
                if done:
                    return await receive()
                done = True
                return {"type": "http.request", "body": body, "more_body": False}

            await self.app(scope, replay, send)
        else:
            await self.app(scope, receive, send)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Synthetic(Strict):
    problem: Literal["classification", "regression"] = "classification"
    seed: int = Field(42, ge=0, le=2**31 - 1)
    rows: int = Field(1500, ge=100, le=20000)


class Train(Strict):
    dataset_id: str = Field(min_length=1, max_length=100)
    algorithm: str = Field(min_length=1, max_length=70)
    name: str | None = Field(None, max_length=120)
    model_name: str | None = Field(None, max_length=120)
    features: list[str] | None = Field(None, max_length=100)
    target: str | None = None
    problem: Literal["classification", "regression"] | None = None
    seed: int = Field(42, ge=0, le=2**31 - 1)
    validation_fraction: float = Field(0.2, ge=0.1, le=0.4)
    test_fraction: float = Field(0.2, ge=0.1, le=0.4)
    split: Literal["stratified", "random", "chronological"] | None = None
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    timeout: int | None = Field(None, ge=10, le=900)
    timeout_seconds: int | None = Field(None, ge=10, le=900)


class Gate(Strict):
    policy: dict[str, Any] = Field(default_factory=dict)


class Decision(Strict):
    reason: str = Field(min_length=1, max_length=500)


class Deploy(Decision):
    model_id: str = Field(min_length=1, max_length=100)


class Rollback(Decision):
    model_id: str | None = Field(None, max_length=100)


class Predict(Strict):
    features: dict[str, Any] = Field(max_length=100)


class Feedback(Strict):
    prediction_id: str = Field(min_length=1, max_length=100)
    outcome: str | float | int | bool


class Drift(Strict):
    model_id: str | None = Field(None, max_length=100)
    window_minutes: int = Field(60, ge=1, le=10080)
    thresholds: dict[str, Any] | None = None


class Compare(Strict):
    model_ids: list[str] = Field(min_length=2, max_length=10)


class Retrain(Decision):
    dataset_id: str = Field(min_length=1, max_length=100)
    model_id: str = Field(min_length=1, max_length=100)


class Schedule(Strict):
    model_id: str = Field(min_length=1, max_length=100)
    dataset_id: str = Field(min_length=1, max_length=100)
    interval_minutes: int = Field(60, ge=15, le=43200)
    reason: str = Field(min_length=1, max_length=500)
    enabled: bool = True


def create_app(data_dir: Path | str | None = None, run_worker=True) -> FastAPI:
    store = Store(data_dir or os.getenv("MODELOPS_DATA_DIR", str(APP_ROOT / "data")))
    runtime_lock = RuntimeLock(store.root)
    try:
        auth = Auth(store.root)
        training = TrainingService(store)
        release = ReleaseService(store)
    except BaseException:
        runtime_lock.close()
        raise
    stop_sched = threading.Event()
    config_lock = threading.Lock()

    def require_record(collection, id):
        item = store.get(collection, id)
        if item is None:
            raise KeyError(f"{collection.rstrip('s')} not found")
        return item

    def retrain_impl(payload: dict, actor: str):
        with config_lock:
            base = require_record("models", payload["model_id"])
            data = require_record("datasets", payload["dataset_id"])
            job = require_record("jobs", base["job_id"])
            if (
                data["problem"] != base["problem"]
                or data.get("target") != base.get("target")
                or data.get("target") not in data.get("columns", [])
            ):
                raise ValueError("Select a labeled dataset version with a compatible problem and target")
            for existing in store.list("retraining"):
                if existing["model_id"] == base["id"] and existing["dataset_id"] == data["id"]:
                    stamp = datetime.fromisoformat(existing["created_at"])
                    if (datetime.now(timezone.utc) - stamp).total_seconds() < 300:
                        raise ValueError("A retraining request for this model and dataset was recently created")
            config = dict(job["config"])
            config["dataset_id"] = data["id"]
            config["target"] = data["target"]
            config["model_name"] = base["name"]
            config["problem"] = data["problem"]
            config.pop("id", None)
            if any(f not in data["columns"] for f in config.get("features", [])):
                raise ValueError("Retraining dataset schema is not compatible")
            old_data = require_record("datasets", base["dataset_id"])
            if any(
                old_data["schema"].get(f) != data["schema"].get(f)
                for f in [*config.get("features", []), data["target"]]
            ):
                raise ValueError("Retraining feature or target kinds must match the original dataset")
            submitted = training.submit(config, actor)
            record = {
                "id": uid(),
                "model_id": base["id"],
                "dataset_id": data["id"],
                "job_id": submitted["id"],
                "reason": payload["reason"],
                "created_at": now(),
                "trigger": payload.get("trigger", "manual"),
                "actor": actor,
            }
            with store.transaction() as tx:
                tx.put("retraining", record["id"], record)
                tx.audit(
                    actor,
                    "retraining.requested",
                    record["id"],
                    {k: record[k] for k in ("model_id", "dataset_id", "job_id", "trigger")},
                )
            return record

    def schedule_tick():
        for snapshot in store.list("schedules"):
            # Transactionally claim a due interval. A concurrent disable can stop
            # future intervals but does not undo a submission already claimed.
            with store.transaction() as tx:
                schedule = tx.get("schedules", snapshot["id"])
                if not schedule or not schedule.get("enabled") or schedule["next_at"] > time.time():
                    continue
                schedule["next_at"] = time.time() + schedule["interval_minutes"] * 60
                tx.put("schedules", schedule["id"], schedule)
            try:
                retrain_impl({**schedule, "trigger": "scheduled"}, "system")
                result = "queued"
            except (ValueError, KeyError, RuntimeError) as e:
                result = str(e)[:150]
                store.audit("system", "retraining.schedule_skipped", schedule["id"], {"reason": result})
            with store.transaction() as tx:
                current = tx.get("schedules", schedule["id"])
                if current:
                    current["last_result"] = result
                    tx.put("schedules", current["id"], current)

    def scheduler():
        while not stop_sched.wait(10):
            try:
                schedule_tick()
            except Exception as exc:
                # Keep scheduler live if a transient store failure occurs.
                log.warning("Scheduled retraining tick failed: %s", type(exc).__name__)

    @asynccontextmanager
    async def lifespan(app):
        t = None
        stop_sched.clear()
        try:
            if run_worker:
                training.start()
                t = threading.Thread(target=scheduler, daemon=True, name="modelops-scheduler")
                t.start()
            yield
        finally:
            try:
                stop_sched.set()
                if t:
                    t.join(timeout=11)
                if run_worker:
                    training.stop()
            finally:
                runtime_lock.close()

    app = FastAPI(
        title="ModelOps Studio",
        version="0.1.0",
        description="Local-first versioned ML lifecycle control plane",
        lifespan=lifespan,
    )
    app.state.store = store
    app.state.training = training
    app.state.release = release
    app.state.schedule_tick = schedule_tick
    app.add_middleware(BodyLimit, maximum=MAX_BODY)

    @app.middleware("http")
    async def boundaries(request: Request, call_next):
        origin = request.headers.get("origin")
        raw_host = request.headers.get("host", "")
        host_name = urlparse("//" + raw_host).hostname
        if host_name not in {"localhost", "127.0.0.1", "::1", "testserver"}:
            return JSONResponse({"detail": "Invalid host for local ModelOps Studio"}, 400)
        # No unrestricted cross-origin operations. The Vite dev proxy uses same-origin browser requests.
        if origin and request.url.path.startswith("/v1/"):
            o = urlparse(origin)
            host = request.headers.get("host", "")
            dev_origins = (
                {"http://localhost:5173", "http://127.0.0.1:5173"} if os.getenv("MODELOPS_DEV_ORIGIN") == "1" else set()
            )
            if o.scheme not in {"http", "https"} or (o.netloc != host and origin not in dev_origins):
                return JSONResponse({"detail": "Cross-origin request denied"}, 403)
        if request.url.path.startswith("/v1/"):
            ip = request.client.host if request.client else "local"
            if not auth.permit(ip, 600):
                return JSONResponse({"detail": "Rate limit reached"}, 429)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        if request.url.path.startswith("/v1/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(ValueError)
    async def value_error(request, e):
        return JSONResponse({"detail": str(e)[:400]}, 400)

    @app.exception_handler(KeyError)
    async def key_error(request, e):
        return JSONResponse({"detail": "Requested record not found"}, 404)

    @app.exception_handler(RuntimeError)
    async def runtime_error(request, e):
        log.warning("Operation failed: %s", type(e).__name__)
        return JSONResponse({"detail": "Operation failed safely; inspect local job or release evidence"}, 409)

    def actor(request: Request):
        h = request.headers.get("authorization", "")
        role = auth.authenticate(h[7:]) if h.startswith("Bearer ") else None
        if not role:
            raise HTTPException(401, "Valid local access token required", headers={"WWW-Authenticate": "Bearer"})
        return role

    def roles(allowed):
        def check(role=Depends(actor)):
            if role not in allowed:
                raise HTTPException(403, "Role is not authorized for this action")
            return role

        return check

    reader = roles(READ_ROLES)
    builder = roles(BUILD_ROLES)
    reviewer = roles(REVIEW_ROLES)
    admin = roles({"admin"})
    predictor = roles(SERVE_ROLES)

    def system():
        return {
            "version": "0.1.0",
            "mode": "local",
            "python": platform.python_version(),
            "os": platform.system(),
            "cpu_count": os.cpu_count(),
            "memory_total_bytes": psutil.virtual_memory().total,
            "memory_available_bytes": psutil.virtual_memory().available,
            "cpu_percent": psutil.cpu_percent(),
            "process_memory_bytes": psutil.Process().memory_info().rss,
            "worker_enabled": run_worker,
            "worker": training.status(),
            "upload_limit_bytes": UPLOAD_MAX,
            "gpu": "Not required",
            "tracking": "MLflow local SQLite",
        }

    def public_model(m):
        return {k: v for k, v in m.items() if k not in {"reference", "warmup", "warmup_input"}}

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "ModelOps Studio"}

    @app.get("/ready")
    def ready():
        store.list("active")
        active = release.active
        if active is not None and not active.get("healthy", True):
            return JSONResponse({"status": "not_ready", "reason": "Active artifact unavailable"}, 503)
        return {"status": "ready", "worker_enabled": run_worker}

    @app.get("/metrics")
    def metrics(role=Depends(reader)):
        from fastapi.responses import PlainTextResponse

        m = release.overview()
        total = len(store.list("prediction_events"))
        return PlainTextResponse(
            f"# HELP modelops_prediction_events_retained Number of retained prediction events\n# TYPE modelops_prediction_events_retained gauge\nmodelops_prediction_events_retained {total}\n"
        )

    @app.get("/v1/system/info")
    def info(role=Depends(reader)):
        return {**system(), "actor": role}

    @app.get("/v1/system/resources")
    def resources(role=Depends(reader)):
        return system()

    @app.get("/v1/state")
    def state(role=Depends(reader)):
        return {
            "actor": role,
            "datasets": store.list("datasets"),
            "jobs": store.list("jobs"),
            "models": [public_model(m) for m in store.list("models")],
            "deployments": store.list("deployments"),
            "drift_reports": store.list("drift_reports"),
            "alerts": store.list("alerts"),
            "audit": store.list("audit")[:200],
            "retraining": store.list("retraining"),
            "schedules": store.list("schedules"),
            "monitoring": release.overview(),
            "active": release.active,
            "system": system(),
        }

    @app.get("/v1/datasets")
    def list_datasets(role=Depends(reader)):
        return store.list("datasets")

    @app.get("/v1/datasets/{version_id}")
    def inspect_dataset(version_id: str, role=Depends(reader)):
        return datasets.inspect(store, version_id)

    @app.get("/v1/datasets/{dataset_id}/versions")
    def dataset_versions(dataset_id: str, role=Depends(reader)):
        return [d for d in store.list("datasets") if d["dataset_id"] == dataset_id or d["id"] == dataset_id]

    @app.post("/v1/datasets/{version_id}/validate")
    def validate_dataset(version_id: str, role=Depends(builder)):
        return datasets.inspect(store, version_id)

    @app.post("/v1/datasets", status_code=201)
    async def upload_dataset(
        file: UploadFile = File(...),
        name: str = Form(...),
        target: str = Form(...),
        problem: Literal["classification", "regression"] = Form(...),
        dataset_id: str | None = Form(None),
        source: str = Form("upload"),
        license: str = Form("user provided"),
        role=Depends(builder),
    ):
        content = await file.read(UPLOAD_MAX + 1)
        if len(content) > UPLOAD_MAX:
            raise HTTPException(413, "Dataset exceeds configured limit")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".csv", ".parquet"}:
            raise ValueError("Only CSV or Parquet are allowed")
        return await run_in_threadpool(
            datasets.ingest, store, content, name, target, problem, role, dataset_id, source, license, suffix[1:]
        )

    @app.post("/v1/datasets/synthetic", status_code=201)
    def generate(payload: Synthetic, role=Depends(builder)):
        return datasets.synthetic(store, payload.problem, role, payload.seed, payload.rows)

    @app.get("/v1/training/jobs")
    def jobs(role=Depends(reader)):
        return store.list("jobs")

    @app.get("/v1/training/jobs/{job_id}")
    def job(job_id: str, role=Depends(reader)):
        return require_record("jobs", job_id)

    @app.get("/v1/training/jobs/{job_id}/logs")
    def job_logs(job_id: str, role=Depends(reader)):
        return require_record("jobs", job_id).get("logs", [])

    @app.post("/v1/training/jobs", status_code=202)
    def submit(payload: Train, role=Depends(builder)):
        cfg = payload.model_dump(exclude_none=True)
        cfg["model_name"] = cfg.pop("name", None) or cfg.get("model_name") or "ModelOps candidate"
        if "timeout" in cfg:
            cfg["timeout_seconds"] = cfg.pop("timeout")
        return training.submit(cfg, role)

    @app.post("/v1/training/jobs/{job_id}/cancel")
    def cancel(job_id: str, role=Depends(builder)):
        return training.cancel(job_id, role)

    @app.get("/v1/experiments")
    def experiments(role=Depends(reader)):
        return [
            {
                "job": j,
                "model": public_model(m) if (m := store.get("models", j.get("model_id") or "")) else None,
                "run_id": j.get("mlflow_run_id"),
                "experiment_id": j.get("mlflow_experiment_id"),
            }
            for j in store.list("jobs")
        ]

    @app.post("/v1/experiments/compare")
    def compare(payload: Compare, role=Depends(reader)):
        return [public_model(require_record("models", i)) for i in dict.fromkeys(payload.model_ids)]

    @app.get("/v1/models")
    def models(role=Depends(reader)):
        return [public_model(m) for m in store.list("models")]

    @app.get("/v1/models/{model_id}")
    def model(model_id: str, role=Depends(reader)):
        return public_model(require_record("models", model_id))

    @app.get("/v1/models/{model_id}/versions")
    def versions(model_id: str, role=Depends(reader)):
        m = require_record("models", model_id)
        return [public_model(x) for x in store.list("models") if x["name"] == m["name"]]

    @app.post("/v1/models/{model_id}/evaluate")
    def evaluate(model_id: str, payload: Gate, role=Depends(builder)):
        aliases = {
            "minimum_f1": "min_f1",
            "minimum_accuracy": "min_accuracy",
            "minimum_precision": "min_precision",
            "minimum_recall": "min_recall",
            "maximum_rmse": "max_rmse",
            "maximum_mae": "max_mae",
            "maximum_latency_ms": "max_latency_ms",
            "maximum_artifact_bytes": "max_artifact_bytes",
        }
        policy = {aliases.get(k, k): v for k, v in payload.policy.items() if v is not None}
        return evaluate_gate(store, model_id, policy, role)

    @app.post("/v1/models/{model_id}/approve")
    def approve(model_id: str, payload: Decision, role=Depends(reviewer)):
        with store.transaction() as tx:
            m = tx.get("models", model_id)
            if not m:
                raise KeyError(model_id)
            if m.get("status") not in {"evaluated", "candidate"} or not m.get("gate", {}).get("passed"):
                raise ValueError("Candidate must pass the current quality gate before approval")
            if role != "admin" and (tx.get("jobs", m["job_id"]) or {}).get("actor") == role:
                raise ValueError("Review must be independent")
            m.update(status="approved", approved_at=now(), approved_by=role, approval_reason=payload.reason)
            tx.put("models", model_id, m)
            tx.audit(role, "model.approved", model_id, {"reason": payload.reason, "gate": m["gate"].get("id")})
            return public_model(m)

    @app.post("/v1/models/{model_id}/reject")
    def reject(model_id: str, payload: Decision, role=Depends(reviewer)):
        with store.transaction() as tx:
            m = tx.get("models", model_id)
            if not m:
                raise KeyError(model_id)
            if m.get("status") not in {"candidate", "evaluated", "rejected"}:
                raise ValueError("Cannot reject an approved or deployed version")
            m.update(status="rejected", rejected_at=now(), rejected_by=role, rejection_reason=payload.reason)
            tx.put("models", model_id, m)
            tx.audit(role, "model.rejected", model_id, {"reason": payload.reason})
            return public_model(m)

    @app.get("/v1/deployments")
    def deployments(role=Depends(reader)):
        return store.list("deployments")

    @app.post("/v1/deployments", status_code=201)
    def deploy(payload: Deploy, role=Depends(admin)):
        return release.deploy(payload.model_id, role, payload.reason)

    @app.post("/v1/deployments/rollback")
    def rollback(payload: Rollback, role=Depends(admin)):
        return release.rollback(role, payload.reason, payload.model_id)

    @app.get("/v1/deployments/{id}")
    def deployment(id: str, role=Depends(reader)):
        return require_record("deployments", id)

    @app.post("/v1/predict")
    def predict(payload: Predict, role=Depends(predictor)):
        return release.predict(payload.features, role)

    @app.post("/v1/feedback")
    def feedback(payload: Feedback, role=Depends(predictor)):
        return release.feedback(payload.prediction_id, payload.outcome, role)

    @app.get("/v1/monitoring/overview")
    def monitor(window_minutes: int = Query(60, ge=1, le=10080), role=Depends(reader)):
        return release.overview(window_minutes)

    @app.get("/v1/monitoring/performance")
    def performance(window_minutes: int = Query(60, ge=1, le=10080), role=Depends(reader)):
        return release.overview(window_minutes)

    @app.get("/v1/monitoring/resources")
    def monitor_resources(role=Depends(reader)):
        return system()

    @app.get("/v1/drift/reports")
    def drift_reports(role=Depends(reader)):
        return store.list("drift_reports")

    @app.get("/v1/drift/reports/{id}")
    def report(id: str, role=Depends(reader)):
        return require_record("drift_reports", id)

    @app.post("/v1/drift/check")
    def drift(payload: Drift, role=Depends(builder)):
        return release.drift_check(payload.model_id, payload.window_minutes, role, payload.thresholds)

    @app.get("/v1/alerts")
    def alerts(role=Depends(reader)):
        return store.list("alerts")

    @app.post("/v1/alerts/{id}/acknowledge")
    def acknowledge(id: str, role=Depends(builder)):
        return release.acknowledge(id, role)

    @app.post("/v1/alerts/{id}/resolve")
    def resolve_alert(id: str, payload: Decision, role=Depends(admin)):
        return release.resolve_alert(id, role, payload.reason)

    @app.get("/v1/retraining/jobs")
    def retraining(role=Depends(reader)):
        return store.list("retraining")

    @app.post("/v1/retraining/jobs", status_code=202)
    def retrain(payload: Retrain, role=Depends(builder)):
        return retrain_impl(payload.model_dump(), role)

    @app.post("/v1/retraining/schedules", status_code=201)
    def schedule(payload: Schedule, role=Depends(admin)):
        require_record("models", payload.model_id)
        require_record("datasets", payload.dataset_id)
        item = {
            **payload.model_dump(),
            "id": uid(),
            "created_at": now(),
            "next_at": time.time() + payload.interval_minutes * 60,
        }
        store.put("schedules", item["id"], item)
        store.audit(role, "schedule.created", item["id"], {"interval": payload.interval_minutes})
        return item

    @app.get("/v1/retraining/schedules")
    def schedules(role=Depends(reader)):
        return store.list("schedules")

    @app.delete("/v1/retraining/schedules/{id}")
    def stop_schedule(id: str, role=Depends(admin)):
        with store.transaction() as tx:
            item = tx.get("schedules", id)
            if not item:
                raise KeyError(id)
            item["enabled"] = False
            tx.put("schedules", id, item)
            tx.audit(role, "schedule.disabled", id, {})
            return item

    @app.get("/v1/audit")
    def audit(role=Depends(reader)):
        return store.list("audit")[:1000]

    @app.get("/v1/approvals")
    def approvals(role=Depends(reader)):
        return [public_model(m) for m in store.list("models") if m.get("approved_at") or m.get("rejected_at")]

    dist = APP_ROOT / "frontend" / "dist"
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def root():
        if (dist / "index.html").is_file():
            return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
        return {
            "service": "ModelOps Studio",
            "status": "API ready",
            "frontend": "Run npm ci and npm run build in frontend",
        }

    return app
