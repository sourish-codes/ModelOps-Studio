"""Version-aware releases and bounded, privacy-conscious model monitoring.

All joblib deserialization is restricted to internally registered, checksummed
artifacts under the local model storage root. No public artifact upload exists.
The router owns a single active endpoint; model preparation occurs before the
short active-pointer commit. Each prediction captures an immutable runtime.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import math
from pathlib import Path
import threading
import time
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp


MAX_ARTIFACT_BYTES = 128 * 1024 * 1024
MAX_EVENTS = 10_000
RETENTION_SECONDS = 7 * 24 * 60 * 60
MIN_SAMPLES = 30
DEFAULT_DRIFT_THRESHOLDS = {
    "minimum_samples": MIN_SAMPLES,
    "alpha": 0.05,
    "minimum_ks_effect": 0.15,
    "psi": 0.25,
    "js_divergence": 0.10,
    "new_category_rate": 0.05,
    "missing_rate_change": 0.20,
}
ELIGIBLE_MODEL_STATES = {"approved", "deployed", "superseded"}
_SUCCESS_STATES = {"active", "superseded"}


def _id() -> str:
    return uuid4().hex


def _stamp(epoch: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if epoch is None else epoch, tz=timezone.utc).isoformat()


def _epoch(record: dict) -> float:
    try:
        if "ts" in record:
            return float(record["ts"])
        return datetime.fromisoformat(record["created_at"].replace("Z", "+00:00")).timestamp()
    except (ValueError, KeyError, TypeError):
        return 0.0


def _scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, str):
        if len(value) > 512:
            raise ValueError("Output label exceeds the supported limit")
        return value
    if isinstance(value, (int, float)) and math.isfinite(float(value)) and abs(float(value)) <= 1e100:
        return value
    raise ValueError("Model produced an unsupported or non-finite scalar")


def _window(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10080:
        raise ValueError("Monitoring window must be an integer from 1 to 10080 minutes")
    return value


def _text(value: str, name: str, max_len: int = 500) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > max_len:
        raise ValueError(f"{name} must be nonempty and at most {max_len} characters")
    return value.strip()


def _feature_schema(model: dict) -> tuple[list[str], dict[str, str]]:
    features = model.get("features")
    schema = model.get("schema")
    if (
        not isinstance(features, list)
        or not features
        or len(features) > 512
        or not isinstance(schema, dict)
        or any(not isinstance(f, str) or not f for f in features)
        or len(set(features)) != len(features)
        or any(schema.get(f) not in {"numeric", "categorical"} for f in features)
    ):
        raise ValueError("Model has an invalid feature schema")
    return list(features), {f: schema[f] for f in features}


def _normalize(features: dict, names: list[str], schema: dict) -> dict:
    if not isinstance(features, dict) or set(features) != set(names):
        raise ValueError("Prediction must contain exactly the model input features")
    normalized = {}
    for name in names:
        value = features[name]
        if value is None:
            normalized[name] = None
        elif schema[name] == "numeric":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or abs(float(value)) > 1e15
            ):
                raise ValueError(f"Feature {name!r} must be a finite number or null")
            normalized[name] = float(value)
        elif isinstance(value, (str, int, float, bool)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Feature {name!r} must be a finite category or null")
            label = str(value)
            if len(label) > 512:
                raise ValueError(f"Feature {name!r} category is too long")
            normalized[name] = label
        else:
            raise ValueError(f"Feature {name!r} must be a scalar category or null")
    return normalized


def _frame(values: dict, features: list[str], schema: dict) -> pd.DataFrame:
    # Preserve estimator-side dtypes even for a fully missing one-row category.
    data = {
        name: pd.Series(
            [np.nan if values[name] is None else values[name]],
            dtype=float if schema[name] == "numeric" else object,
        )
        for name in features
    }
    return pd.DataFrame(data, columns=features)


@dataclass(frozen=True)
class FeatureReference:
    kind: str
    edges: tuple = ()
    category_codes: dict | None = None
    sample_bins: tuple = ()
    counts: dict | None = None
    reference_count: int = 0
    missing_count: int = 0
    other_code: int | None = None

    def encode(self, value: Any) -> int | None:
        if value is None:
            return None
        if self.kind == "numeric":
            # We persist an ordinal bucket, never the raw numeric input.
            return int(np.searchsorted(self.edges, float(value), side="right"))
        return (self.category_codes or {}).get(str(value), self.other_code if self.other_code is not None else -1)


def _build_references(model: dict, features: list[str], schema: dict) -> dict[str, FeatureReference]:
    references = {}
    raw = model.get("reference") or {}
    for name in features:
        entry = raw.get(name, {})
        kind = schema[name]
        try:
            missing = max(0, int(entry.get("missing", 0)))
            if kind == "numeric":
                values = np.asarray(entry.get("values", []), dtype=float)
                values = values[np.isfinite(values)]
                if len(values):
                    lo, hi = float(values.min()), float(values.max())
                    epslo = max(1e-12, abs(lo) * 1e-12)
                    epshi = max(1e-12, abs(hi) * 1e-12)
                    edges = np.unique([lo - epslo, *np.quantile(values, np.arange(1, 10) / 10), hi + epshi])
                    bins = tuple(int(v) for v in np.searchsorted(edges, values, side="right"))
                else:
                    edges, bins = (), ()
                count = max(missing + len(bins), int(entry.get("count", 0)))
                references[name] = FeatureReference(
                    kind=kind,
                    edges=tuple(float(v) for v in edges),
                    sample_bins=bins,
                    counts=dict(Counter(bins)),
                    reference_count=count,
                    missing_count=missing,
                )
            else:
                raw_counts = {str(k): max(0, int(v)) for k, v in entry.get("counts", {}).items()}
                category_codes = {key: i for i, key in enumerate(sorted(raw_counts))}
                counts = {category_codes[key]: count for key, count in raw_counts.items()}
                count = max(missing + sum(counts.values()), int(entry.get("count", 0)))
                references[name] = FeatureReference(
                    kind=kind,
                    category_codes=category_codes,
                    counts=counts,
                    reference_count=count,
                    missing_count=missing,
                    other_code=category_codes.get(entry.get("other_key", "__other__"))
                    if entry.get("truncated_categories")
                    else None,
                )
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Invalid stored drift reference") from None
    return references


def _proportions(ref: dict, observed: dict) -> tuple[np.ndarray, np.ndarray]:
    items = sorted(set(ref) | set(observed))
    if not items:
        return np.array([]), np.array([])
    # Additive smoothing avoids log(0) in sparse PSI cells.
    a = np.asarray([ref.get(k, 0) + 0.5 for k in items], dtype=float)
    b = np.asarray([observed.get(k, 0) + 0.5 for k in items], dtype=float)
    return a / a.sum(), b / b.sum()


def _psi(ref: dict, observed: dict) -> float:
    a, b = _proportions(ref, observed)
    return float(np.sum((b - a) * np.log(b / a))) if len(a) else 0.0


def _js(ref: dict, observed: dict) -> float:
    keys = sorted(set(ref) | set(observed))
    if not keys or not sum(ref.values()) or not sum(observed.values()):
        return 0.0
    a = np.asarray([ref.get(k, 0) for k in keys], dtype=float)
    b = np.asarray([observed.get(k, 0) for k in keys], dtype=float)
    return float(jensenshannon(a, b, base=2) ** 2)


@dataclass(frozen=True)
class Runtime:
    model: dict
    pipeline: Any
    features: list[str]
    schema: dict[str, str]
    references: dict[str, FeatureReference]
    classes: tuple


class ReleaseService:
    """Local, thread-safe serving controller with persistent release metadata."""

    def __init__(self, store):
        self.store = store
        self._release_lock = threading.RLock()
        self._active_lock = threading.RLock()
        self._telemetry_lock = threading.Lock()
        self._runtime: Runtime | None = None
        self._active: dict | None = None
        self._restore_error: str | None = None
        self._event_ticks = 0
        self._process = psutil.Process()
        self._process.cpu_percent(interval=None)
        self._recover_interrupted_releases()
        self._restore()

    def _recover_interrupted_releases(self) -> None:
        with self.store.transaction() as tx:
            for record in tx.list("deployments"):
                if record.get("status") in {"preparing", "validating", "warming_up", "rolling_back"}:
                    result = {
                        **record,
                        "status": "failed",
                        "error": "Interrupted before activation",
                        "finished_at": _stamp(),
                    }
                    tx.put("deployments", record["id"], result)
                    tx.audit("system", "release.interrupted", record["id"], {"model_id": record.get("model_id")})

    @property
    def active(self) -> dict | None:
        with self._active_lock:
            return (
                None
                if self._active is None
                else {
                    **self._active,
                    "healthy": self._runtime is not None,
                    "restore_error": self._restore_error,
                }
            )

    def _model(self, model_id: str) -> dict:
        result = self.store.get("models", model_id)
        if result is None:
            raise KeyError("Model version not found")
        return result

    @staticmethod
    def _eligible(model: dict) -> None:
        if model.get("status") not in ELIGIBLE_MODEL_STATES:
            raise ValueError("Only reviewed, approved model versions may be deployed")
        if not isinstance(model.get("gate"), dict) or model["gate"].get("passed") is not True:
            raise ValueError("Candidate quality gate has not passed")

    def _prepare(self, model: dict, timings: dict | None = None) -> Runtime:
        started = time.perf_counter()
        self._eligible(model)
        features, schema = _feature_schema(model)
        root = Path(self.store.root).resolve()
        artifact_root = (root / "models").resolve()
        try:
            artifact_root.relative_to(root)
        except ValueError:
            raise ValueError("Trusted model storage root resolves outside the data directory") from None
        supplied = model.get("artifact")
        if not isinstance(supplied, str) or not supplied:
            raise ValueError("Registered model artifact is missing")
        raw = Path(supplied)
        if raw.is_absolute() or ".." in raw.parts:
            raise ValueError("Model artifact path is outside the trusted storage root")
        target = (root / raw).resolve()
        try:
            target.relative_to(artifact_root)
        except ValueError:
            raise ValueError("Model artifact path is outside the trusted storage root") from None
        if target.suffix != ".joblib" or not target.is_file():
            raise ValueError("Registered joblib artifact is missing or unsupported")
        try:
            with target.open("rb") as reader:
                blob = reader.read(MAX_ARTIFACT_BYTES + 1)
        except OSError:
            raise ValueError("Model artifact cannot be read") from None
        if len(blob) > MAX_ARTIFACT_BYTES:
            raise ValueError("Model artifact exceeds the permitted size")
        if hashlib.sha256(blob).hexdigest() != model.get("checksum"):
            raise ValueError("Model artifact integrity verification failed")
        if timings is not None:
            timings["integrity_ms"] = (time.perf_counter() - started) * 1000
        load_started = time.perf_counter()
        # Load the exact verified bytes, not the filesystem path a second time.
        # Only internally generated artifacts may receive registry metadata.
        try:
            payload = joblib.load(io.BytesIO(blob))
        except Exception:
            raise ValueError("Trusted model artifact cannot be initialized") from None
        if not isinstance(payload, dict) or payload.get("features") != features:
            raise ValueError("Artifact input feature order is incompatible")
        if (
            payload.get("schema") != schema
            or payload.get("problem") != model.get("problem")
            or payload.get("model_id") != model.get("id")
        ):
            raise ValueError("Artifact schema is incompatible with registered metadata")
        pipeline = payload.get("pipeline")
        if pipeline is None or not callable(getattr(pipeline, "predict", None)):
            raise ValueError("Artifact lacks a usable prediction pipeline")
        classes = tuple(_scalar(v) for v in getattr(pipeline, "classes_", []))
        runtime = Runtime(
            model=dict(model),
            pipeline=pipeline,
            features=features,
            schema=schema,
            references=_build_references(model, features, schema),
            classes=classes,
        )
        if timings is not None:
            timings["initialization_ms"] = (time.perf_counter() - load_started) * 1000
        warm_started = time.perf_counter()
        try:
            warm = _normalize(model.get("warmup_input"), features, schema)
            self._infer(runtime, warm)
        except (ValueError, KeyError):
            raise ValueError("Representative warm-up prediction failed") from None
        except Exception:
            raise ValueError("Candidate runtime failed its warm-up check") from None
        if timings is not None:
            timings["warmup_ms"] = (time.perf_counter() - warm_started) * 1000
        return runtime

    def _restore(self) -> None:
        record = self.store.get("active", "current")
        if record is None:
            return
        with self._active_lock:
            self._active = record
            try:
                self._runtime = self._prepare(self._model(record["model_id"]))
            except (ValueError, KeyError) as exc:
                self._restore_error = str(exc)
        if self._restore_error:
            self._alert(
                "artifact_integrity",
                "critical",
                "Committed model could not be restored; prediction endpoint is unavailable.",
                record.get("model_id"),
            )

    def _audit(self, actor, event, resource, details) -> None:
        self.store.audit(actor, event, resource, details)

    def _alert(self, category: str, severity: str, description: str, model_id: str | None) -> dict:
        now = time.time()
        with self.store.transaction() as tx:
            for item in tx.list("alerts"):
                if item.get("category") != category or item.get("model_id") != model_id:
                    continue
                if item.get("status") == "open" or (
                    item.get("status") == "acknowledged" and now - float(item.get("last_seen_ts", 0)) < 900
                ):
                    item = {
                        **item,
                        "last_seen": _stamp(now),
                        "last_seen_ts": now,
                        "count": int(item.get("count", 1)) + 1,
                        "description": description,
                        "severity": severity,
                    }
                    tx.put("alerts", item["id"], item)
                    return item
            record = {
                "id": _id(),
                "category": category,
                "severity": severity,
                "status": "open",
                "description": description,
                "model_id": model_id,
                "created_at": _stamp(now),
                "ts": now,
                "last_seen": _stamp(now),
                "last_seen_ts": now,
                "count": 1,
                "history": [],
            }
            tx.put("alerts", record["id"], record)
            return record

    def acknowledge(self, alert_id: str, actor: str) -> dict:
        with self.store.transaction() as tx:
            record = tx.get("alerts", alert_id)
            if record is None:
                raise KeyError("Alert not found")
            if record.get("status") in {"acknowledged", "resolved"}:
                return record
            record = {
                **record,
                "status": "acknowledged",
                "acknowledged_at": _stamp(),
                "acknowledged_by": actor,
                "history": list(record.get("history", []))
                + [
                    {
                        "event": "acknowledged",
                        "actor": actor,
                        "timestamp": _stamp(),
                    }
                ],
            }
            tx.put("alerts", alert_id, record)
            tx.audit(actor, "alert.acknowledged", alert_id, {"category": record["category"]})
        return record

    def resolve_alert(self, alert_id: str, actor: str, reason: str) -> dict:
        reason = _text(reason, "Resolution reason")
        with self.store.transaction() as tx:
            record = tx.get("alerts", alert_id)
            if record is None:
                raise KeyError("Alert not found")
            if record.get("status") == "resolved":
                return record
            record = {
                **record,
                "status": "resolved",
                "resolved_by": actor,
                "resolved_at": _stamp(),
                "resolution_reason": reason,
                "history": list(record.get("history", []))
                + [
                    {
                        "event": "resolved",
                        "actor": actor,
                        "timestamp": _stamp(),
                        "reason": reason,
                    }
                ],
            }
            tx.put("alerts", alert_id, record)
            tx.audit(actor, "alert.resolved", alert_id, {"category": record["category"], "reason": reason})
            return record

    def _promote(self, model_id: str, actor: str, reason: str, action: str) -> dict:
        reason = _text(reason, "Release reason")
        started, begin_epoch = time.perf_counter(), time.time()
        record = {
            "id": _id(),
            "model_id": model_id,
            "action": action,
            "status": "preparing",
            "reason": reason,
            "actor": actor,
            "created_at": _stamp(begin_epoch),
            "ts": begin_epoch,
            "previous_model_id": None,
        }
        with self._release_lock:
            previous = self.active
            record["previous_model_id"] = previous["model_id"] if previous else None
            if previous and previous["model_id"] == model_id and previous["healthy"]:
                raise ValueError("Model is already active")
            self.store.put("deployments", record["id"], record)
            try:
                model = self._model(model_id)
                record.update(
                    model_name=model.get("name"),
                    model_version=model.get("version"),
                    status="validating",
                )
                self.store.put("deployments", record["id"], record)
                t = time.perf_counter()
                if previous and previous["model_id"] != model_id:
                    # Single stable endpoint contract; no silent schema substitutions.
                    names, schema = _feature_schema(model)
                    if (
                        names != previous.get("features")
                        or schema != previous.get("schema")
                        or model.get("problem") != previous.get("problem")
                    ):
                        raise ValueError("Candidate input or output schema differs from the active endpoint")
                timings = {}
                runtime = self._prepare(model, timings)
                record.update(timings)
                if previous and previous["model_id"] != model_id and model.get("problem") == "classification":
                    old_classes = previous.get("classes")
                    if old_classes is None:
                        with self._active_lock:
                            old_classes = list(self._runtime.classes) if self._runtime else None
                    if old_classes is not None and list(runtime.classes) != old_classes:
                        raise ValueError("Candidate output classes differ from the active endpoint")
                record["prepare_ms"] = (time.perf_counter() - t) * 1000
                # Keep this lock short: pointer update and DB transaction only.
                switch_started = time.perf_counter()
                with self._active_lock:
                    with self.store.transaction() as tx:
                        exact = tx.get("models", model_id)
                        if exact is None:
                            raise KeyError("Model version disappeared")
                        self._eligible(exact)
                        if exact.get("checksum") != model.get("checksum"):
                            raise ValueError("Model changed during release preparation")
                        prior = tx.get("active", "current")
                        if (prior or {}).get("deployment_id") != (previous or {}).get("deployment_id"):
                            raise ValueError("Active version changed during candidate preparation")
                        if prior:
                            old_deployment = tx.get("deployments", prior["deployment_id"])
                            if old_deployment:
                                tx.put(
                                    "deployments",
                                    old_deployment["id"],
                                    {
                                        **old_deployment,
                                        "status": "superseded",
                                        "superseded_at": _stamp(),
                                    },
                                )
                            if prior["model_id"] != model_id:
                                old_model = tx.get("models", prior["model_id"])
                                if old_model and old_model.get("status") == "deployed":
                                    tx.put(
                                        "models",
                                        old_model["id"],
                                        {
                                            **old_model,
                                            "status": "superseded",
                                        },
                                    )
                        record.update(
                            status="active",
                            activated_at=_stamp(),
                            precommit_ms=(time.perf_counter() - started) * 1000,
                            duration_ms=None,
                            switch_ms=None,
                        )
                        new_active = {
                            "id": "current",
                            "deployment_id": record["id"],
                            "model_id": model_id,
                            "model_name": model.get("name"),
                            "model_version": model.get("version"),
                            "activated_at": _stamp(),
                            "features": runtime.features,
                            "schema": runtime.schema,
                            "problem": model["problem"],
                            "healthy": True,
                            "classes": list(runtime.classes),
                            "startup_time_ms": record["prepare_ms"],
                        }
                        tx.put(
                            "models",
                            model_id,
                            {
                                **exact,
                                "status": "deployed",
                                "approved_at": exact.get("approved_at") or _stamp(),
                            },
                        )
                        tx.put("deployments", record["id"], record)
                        tx.put("active", "current", new_active)
                        tx.audit(
                            actor,
                            f"release.{action}",
                            record["id"],
                            {
                                "model_id": model_id,
                                "previous_model_id": record["previous_model_id"],
                                "reason": reason,
                                "prepare_ms": record["prepare_ms"],
                            },
                        )
                    self._runtime, self._active = runtime, new_active
                    self._restore_error = None
                    # Measure through commit and in-memory pointer promotion.
                    record["switch_ms"] = (time.perf_counter() - switch_started) * 1000
                    record["duration_ms"] = (time.perf_counter() - started) * 1000
            except (ValueError, KeyError) as exc:
                record.update(
                    status="failed",
                    error=str(exc),
                    duration_ms=(time.perf_counter() - started) * 1000,
                )
                self.store.put("deployments", record["id"], record)
                self._alert(
                    "deployment_failed",
                    "critical" if not previous else "warning",
                    f"Model release rejected: {str(exc)[:300]}",
                    model_id,
                )
                self._audit(
                    actor,
                    f"release.{action}.failed",
                    record["id"],
                    {
                        "model_id": model_id,
                        "error": str(exc),
                        "previous_model_id": record["previous_model_id"],
                    },
                )
                raise
            # Final timing metadata is supplementary: release is already committed.
            # A logging failure must never change a successful release to failed.
            try:
                self.store.put("deployments", record["id"], record)
            except Exception:
                record["timing_persistence_warning"] = (
                    "Release committed successfully; final timing metadata could not be persisted."
                )
            return dict(record)

    def deploy(self, model_id: str, actor: str, reason: str = "Approved model release") -> dict:
        return self._promote(model_id, actor, reason, "deploy")

    def rollback(self, actor: str, reason: str, model_id: str | None = None) -> dict:
        with self._release_lock:
            active = self.active
            if not active:
                raise ValueError("No active deployment to roll back")
            eligible = sorted(
                [
                    item
                    for item in self.store.list("deployments")
                    if item.get("status") in _SUCCESS_STATES and item.get("model_id") != active["model_id"]
                ],
                key=_epoch,
                reverse=True,
            )
            if not eligible:
                raise ValueError("No previous successful release exists")
            selected = model_id or eligible[0]["model_id"]
            if selected not in {item["model_id"] for item in eligible}:
                raise ValueError("Rollback target was not a previous successful release")
            return self._promote(selected, actor, reason, "rollback")

    @staticmethod
    def _infer(runtime: Runtime, values: dict) -> tuple[Any, float | None]:
        frame = _frame(values, runtime.features, runtime.schema)
        prediction = _scalar(runtime.pipeline.predict(frame)[0])
        confidence = None
        if runtime.model["problem"] == "classification" and callable(getattr(runtime.pipeline, "predict_proba", None)):
            probabilities = np.asarray(runtime.pipeline.predict_proba(frame)[0], dtype=float)
            if (
                not len(probabilities)
                or not np.isfinite(probabilities).all()
                or (probabilities < 0).any()
                or (probabilities > 1).any()
            ):
                raise ValueError("Model produced invalid confidence values")
            if runtime.classes and len(runtime.classes) == len(probabilities):
                matches = [i for i, label in enumerate(runtime.classes) if label == prediction]
                if len(matches) != 1:
                    raise ValueError("Predicted class is not part of the artifact output schema")
                confidence = float(probabilities[matches[0]])
            else:
                confidence = float(probabilities.max())
        return prediction, confidence

    def _record_prediction(self, event: dict) -> None:
        with self._telemetry_lock:
            self._event_ticks += 1
            # Prune periodically; rows are bounded by MAX_EVENTS + 127.
            if self._event_ticks == 1 or self._event_ticks % 128 == 0:
                with self.store.transaction() as tx:
                    tx.put("prediction_events", event["id"], event)
                    records = sorted(tx.list("prediction_events"), key=_epoch, reverse=True)
                    cutoff = time.time() - RETENTION_SECONDS
                    for i, old in enumerate(records):
                        if i >= MAX_EVENTS or _epoch(old) < cutoff:
                            tx.delete("prediction_events", old["id"])
                            tx.delete("feedback", old["id"])
            else:
                self.store.put("prediction_events", event["id"], event)
        # A periodic bounded check, not a telemetry write for every alert.
        if self._event_ticks % 25 == 0:
            self._check_operational_alerts()

    def predict(self, features: dict, actor: str = "prediction-client") -> dict:
        started = time.perf_counter()
        now = time.time()
        request_id = _id()
        with self._active_lock:
            runtime, active = self._runtime, self._active
        event = {
            "id": request_id,
            "prediction_id": request_id,
            "request_id": request_id,
            "model_id": active["model_id"] if active else None,
            "model_name": active.get("model_name") if active else None,
            "model_version": active.get("model_version") if active else None,
            "problem": runtime.model["problem"] if runtime else None,
            "created_at": _stamp(now),
            "ts": now,
            "success": False,
        }
        try:
            if runtime is None:
                raise ValueError("No healthy deployed model is available")
            values = _normalize(features, runtime.features, runtime.schema)
            try:
                output, confidence = self._infer(runtime, values)
            except Exception:
                raise ValueError("Model prediction failed") from None
            event.update(
                prediction=output,
                confidence=confidence,
                success=True,
                # Quantized features and category indices only; never persist raw inputs.
                feature_bins={name: reference.encode(values[name]) for name, reference in runtime.references.items()},
                classes=list(runtime.classes),
            )
        except ValueError:
            event["error"] = "Invalid request or unavailable model"
            event["latency_ms"] = (time.perf_counter() - started) * 1000
            self._record_prediction(event)
            raise
        except Exception:
            event["error"] = "Model prediction failed"
            event["latency_ms"] = (time.perf_counter() - started) * 1000
            self._record_prediction(event)
            raise ValueError("Model prediction failed") from None
        event["latency_ms"] = (time.perf_counter() - started) * 1000
        self._record_prediction(event)
        return {
            k: event[k]
            for k in (
                "id",
                "prediction_id",
                "request_id",
                "model_id",
                "model_name",
                "model_version",
                "prediction",
                "confidence",
                "created_at",
                "latency_ms",
            )
        }

    def feedback(self, prediction_id: str, outcome: Any, actor: str) -> dict:
        with self.store.transaction() as tx:
            prediction = tx.get("prediction_events", prediction_id)
            if prediction is None or not prediction.get("success"):
                raise KeyError("Successful prediction not found")
            if tx.get("feedback", prediction_id):
                raise ValueError("Outcome has already been recorded for this prediction")
            if prediction.get("problem") == "regression":
                if (
                    isinstance(outcome, bool)
                    or not isinstance(outcome, (int, float))
                    or not math.isfinite(float(outcome))
                    or abs(float(outcome)) > 1e15
                ):
                    raise ValueError("Regression outcome must be a finite bounded number")
                value = _scalar(outcome)
            else:
                classes = prediction.get("classes", [])
                matches = [c for c in classes if type(c) is type(outcome) and c == outcome]
                if not matches:
                    matches = [c for c in classes if str(c) == str(outcome)]
                if len(matches) != 1:
                    raise ValueError("Outcome must be an exact known target class")
                value = matches[0]
            now = time.time()
            result = {
                "id": prediction_id,
                "prediction_id": prediction_id,
                "model_id": prediction["model_id"],
                "model_version": prediction.get("model_version"),
                "outcome": value,
                "created_at": _stamp(now),
                "ts": now,
            }
            tx.put("feedback", prediction_id, result)
            tx.audit(actor, "prediction.feedback", prediction_id, {"model_id": result["model_id"]})
        self._check_feedback_quality(result["model_id"])
        return result

    def _check_feedback_quality(self, model_id: str) -> None:
        # Feedback arrives asynchronously. Compare measured labeled outcomes with
        # recorded held-out performance, explicitly not with unlabeled drift.
        recent = self._events(60, model_id)
        performance = self._performance(recent)
        if performance["feedback_count"] < MIN_SAMPLES:
            return
        model = self._model(model_id)
        metrics = model.get("metrics") or {}
        if model.get("problem") == "classification":
            baseline = metrics.get("accuracy")
            measured = performance.get("accuracy")
            if baseline is not None and measured is not None and float(baseline) - measured >= 0.15:
                self._alert(
                    "performance_degradation",
                    "warning",
                    (
                        f"Labeled-feedback accuracy {measured:.3f} vs. held-out {float(baseline):.3f} "
                        f"on {performance['feedback_count']} linked outcomes in the last hour; review sample bias."
                    ),
                    model_id,
                )
        else:
            baseline = metrics.get("mae")
            measured = performance.get("mae")
            if baseline is not None and measured is not None and measured > max(1e-9, float(baseline) * 1.5):
                self._alert(
                    "performance_degradation",
                    "warning",
                    (
                        f"Labeled-feedback MAE {measured:.6g} vs. held-out {float(baseline):.6g} "
                        f"on {performance['feedback_count']} linked outcomes in the last hour; review sample bias."
                    ),
                    model_id,
                )

    def _events(self, minutes: int, model_id: str | None = None, before: float | None = None) -> list[dict]:
        end = time.time() if before is None else before
        cutoff = end - minutes * 60
        return [
            item
            for item in self.store.list("prediction_events")
            if cutoff <= _epoch(item) <= end and (model_id is None or item.get("model_id") == model_id)
        ]

    def _performance(self, events: list[dict]) -> dict:
        feedback = {item["prediction_id"]: item for item in self.store.list("feedback")}
        matched = [(item, feedback[item["id"]]) for item in events if item.get("success") and item["id"] in feedback]
        result: dict[str, Any] = {"feedback_count": len(matched)}
        if not matched:
            return {**result, "status": "insufficient_labels"}
        problems = {item["problem"] for item, _ in matched}
        if len(problems) != 1:
            return {**result, "status": "mixed_problem_types"}
        if problems == {"classification"}:
            result["accuracy"] = sum(item["prediction"] == fb["outcome"] for item, fb in matched) / len(matched)
        else:
            errors = np.asarray([float(item["prediction"]) - float(fb["outcome"]) for item, fb in matched])
            result.update(mae=float(np.abs(errors).mean()), rmse=float(np.sqrt(np.mean(errors**2))))
        result["status"] = "measured" if len(matched) >= MIN_SAMPLES else "limited_labels"
        return result

    def _check_operational_alerts(self) -> None:
        active = self.active
        if not active:
            return
        recent = self._events(5, active["model_id"])
        if len(recent) < 20:
            return
        error_rate = sum(not item.get("success") for item in recent) / len(recent)
        if error_rate > 0.05:
            self._alert(
                "prediction_error_rate", "warning", f"Five-minute error rate is {error_rate:.1%}.", active["model_id"]
            )
        timings = [item["latency_ms"] for item in recent if item.get("success")]
        if timings and float(np.percentile(timings, 95)) > 1000:
            self._alert(
                "high_latency", "warning", "Five-minute successful prediction P95 exceeds 1000 ms.", active["model_id"]
            )

    def overview(self, window_minutes: int = 60) -> dict:
        window_minutes = _window(window_minutes)
        events = self._events(window_minutes)
        successes = [item for item in events if item.get("success")]
        errors = len(events) - len(successes)
        timings = [float(item["latency_ms"]) for item in events]
        pct = lambda p: float(np.percentile(timings, p)) if timings else None
        buckets = defaultdict(lambda: {"requests": 0, "errors": 0})
        for item in events:
            key = int(_epoch(item) // 60 * 60)
            buckets[key]["requests"] += 1
            buckets[key]["errors"] += int(not item.get("success"))
        models = defaultdict(list)
        for item in events:
            if item.get("model_id"):
                models[item["model_id"]].append(item)
        active = self.active
        active_events = models.get(active["model_id"], []) if active else []
        confidences = [float(item["confidence"]) for item in active_events if item.get("confidence") is not None]
        try:
            mem = self._process.memory_info().rss
            cpu = self._process.cpu_percent(interval=None)
        except (psutil.Error, OSError):
            mem = cpu = None
        active_successes = [item for item in active_events if item.get("success")]
        if active and active.get("problem") == "regression" and active_successes:
            vals = [float(item["prediction"]) for item in active_successes]
            hist, edges = np.histogram(vals, bins=10)
            distributions = {f"{edges[i]:.5g} to {edges[i + 1]:.5g} (bin {i + 1})": int(v) for i, v in enumerate(hist)}
        else:
            distributions = dict(Counter(str(item["prediction"]) for item in active_successes))
        feature_distributions = {}
        model_age_seconds = None
        if active:
            model = self.store.get("models", active["model_id"])
            if model:
                created = _epoch(model)
                model_age_seconds = max(0.0, time.time() - created) if created else None
                names, schema = _feature_schema(model)
                refs = _build_references(model, names, schema)
                feature_distributions = {
                    name: {
                        "kind": ref.kind,
                        "reference_bins": {str(k): v for k, v in (ref.counts or {}).items()},
                        "incoming_bins": dict(
                            Counter(str(item.get("feature_bins", {}).get(name)) for item in active_successes)
                        ),
                        "reference_missing_count": ref.missing_count,
                        "bucket_labels": "ordinal numeric bins or categorical indices; None = missing",
                    }
                    for name, ref in refs.items()
                }
        return {
            "window_minutes": window_minutes,
            "window_start": _stamp(time.time() - window_minutes * 60),
            "window_end": _stamp(),
            "requests": len(events),
            "successes": len(successes),
            "errors": errors,
            "success_rate": len(successes) / len(events) if events else None,
            "throughput_rps": len(events) / (window_minutes * 60),
            "p50_ms": pct(50),
            "p95_ms": pct(95),
            "p99_ms": pct(99),
            "active": active,
            "prediction_distribution": distributions,
            "feature_distributions": feature_distributions,
            "model_age_seconds": model_age_seconds,
            "mean_confidence": float(np.mean(confidences)) if confidences else None,
            "performance": self._performance(active_events),
            "performance_by_version": {
                model_id: self._performance(model_events) for model_id, model_events in models.items()
            },
            "alerts": sorted(self.store.list("alerts"), key=_epoch, reverse=True),
            "traffic": [{"timestamp": _stamp(key), **value} for key, value in sorted(buckets.items())],
            "resources": {"cpu_percent": cpu, "rss_bytes": mem},
            "telemetry": {
                "retention_days": 7,
                "maximum_events": MAX_EVENTS + 127,
                "numeric_samples": "quantized reference bins; no raw prediction features",
            },
        }

    def drift_check(
        self,
        model_id: str | None = None,
        window_minutes: int = 60,
        actor: str = "system",
        thresholds: dict | None = None,
    ) -> dict:
        window_minutes = _window(window_minutes)
        active = self.active
        model_id = model_id or (active or {}).get("model_id")
        if not model_id:
            raise ValueError("Select a registered model version")
        model = self._model(model_id)
        cfg = dict(DEFAULT_DRIFT_THRESHOLDS)
        if thresholds is not None:
            if not isinstance(thresholds, dict) or not set(thresholds) <= set(cfg):
                raise ValueError("Unknown drift policy threshold")
            cfg.update(thresholds)
            for key, value in cfg.items():
                if key == "minimum_samples":
                    if isinstance(value, bool) or not isinstance(value, int) or not 10 <= value <= MAX_EVENTS:
                        raise ValueError("Minimum sample size must be an integer from 10 to 10000")
                elif (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or not 0 < value <= (10 if key == "psi" else 1)
                ):
                    raise ValueError("Drift threshold is out of range")
        minimum = cfg["minimum_samples"]
        names, schema = _feature_schema(model)
        refs = _build_references(model, names, schema)
        events = [item for item in self._events(window_minutes, model_id) if item.get("success")]
        reports = []
        numeric_tests = max(1, sum(ref.kind == "numeric" for ref in refs.values()))
        for name, reference in refs.items():
            incoming = [event.get("feature_bins", {}).get(name) for event in events]
            observed = [v for v in incoming if v is not None]
            observed_counts = dict(Counter(observed))
            ref_sample_count = (
                len(reference.sample_bins) if reference.kind == "numeric" else sum((reference.counts or {}).values())
            )
            missing_delta = (
                (len(incoming) - len(observed)) / len(incoming)
                - reference.missing_count / max(1, reference.reference_count)
                if incoming
                else None
            )
            report = {
                "feature": name,
                "kind": reference.kind,
                "status": "insufficient_data",
                "reference_count": ref_sample_count,
                "window_count": len(observed),
                "missing_rate_change": missing_delta,
                "ks_statistic": None,
                "p_value": None,
                "adjusted_p_value": None,
                "psi": None,
                "js_divergence": None,
                "new_category_rate": None,
            }
            strong_missing = (
                missing_delta is not None
                and reference.reference_count >= minimum
                and len(incoming) >= minimum
                and abs(missing_delta) >= cfg["missing_rate_change"]
            )
            if ref_sample_count < minimum or len(observed) < minimum:
                if strong_missing:
                    report.update(status="drift_detected", evidence="missingness shift")
                reports.append(report)
                continue
            changed = strong_missing
            if reference.kind == "numeric":
                # Ordinal reference bins are analyzed with a two-sample KS statistic.
                # P-values are approximate on tied/discretized values and are
                # conservatively Bonferroni-corrected. PSI adds practical effect size.
                statistic = ks_2samp(reference.sample_bins, observed, method="asymp")
                p = float(statistic.pvalue)
                adjusted = min(1.0, p * numeric_tests)
                psi = _psi(reference.counts or {}, observed_counts)
                report.update(
                    ks_statistic=float(statistic.statistic),
                    p_value=p,
                    adjusted_p_value=adjusted,
                    psi=psi,
                )
                changed |= (adjusted < cfg["alpha"] and statistic.statistic >= cfg["minimum_ks_effect"]) or psi >= cfg[
                    "psi"
                ]
            else:
                js = _js(reference.counts or {}, observed_counts)
                new_rate = observed_counts.get(-1, 0) / len(observed) if reference.other_code is None else None
                report.update(
                    js_divergence=js,
                    new_category_rate=new_rate,
                    other_bucket_rate=(
                        observed_counts.get(reference.other_code, 0) / len(observed)
                        if reference.other_code is not None
                        else None
                    ),
                    missing_categories=sum(
                        value > 0 and observed_counts.get(key, 0) == 0
                        for key, value in (reference.counts or {}).items()
                    ),
                )
                changed |= js >= cfg["js_divergence"] or (new_rate is not None and new_rate >= cfg["new_category_rate"])
            report["status"] = "drift_detected" if changed else "stable"
            reports.append(report)
        now = time.time()
        previous = [
            item
            for item in self._events(window_minutes, model_id, before=now - window_minutes * 60)
            if item.get("success")
        ]
        prediction_shift = {
            "status": "insufficient_data",
            "reference_count": len(previous),
            "window_count": len(events),
            "js_divergence": None,
            "ks_statistic": None,
            "p_value": None,
        }
        if len(previous) >= minimum and len(events) >= minimum:
            if model.get("problem") == "classification":
                js = _js(
                    Counter(str(item["prediction"]) for item in previous),
                    Counter(str(item["prediction"]) for item in events),
                )
                prediction_shift.update(
                    js_divergence=js,
                    status="drift_detected" if js >= cfg["js_divergence"] else "stable",
                )
            else:
                stat = ks_2samp(
                    [float(item["prediction"]) for item in previous],
                    [float(item["prediction"]) for item in events],
                )
                prediction_shift.update(
                    ks_statistic=float(stat.statistic),
                    p_value=float(stat.pvalue),
                    status="drift_detected"
                    if (stat.pvalue < cfg["alpha"] and stat.statistic >= cfg["minimum_ks_effect"])
                    else "stable",
                )
        previous_conf = [float(item["confidence"]) for item in previous if item.get("confidence") is not None]
        incoming_conf = [float(item["confidence"]) for item in events if item.get("confidence") is not None]
        confidence_shift = {
            "status": "insufficient_data",
            "reference_count": len(previous_conf),
            "window_count": len(incoming_conf),
            "ks_statistic": None,
            "p_value": None,
        }
        if len(previous_conf) >= minimum and len(incoming_conf) >= minimum:
            confidence_test = ks_2samp(previous_conf, incoming_conf)
            confidence_shift.update(
                ks_statistic=float(confidence_test.statistic),
                p_value=float(confidence_test.pvalue),
                status="drift_detected"
                if (confidence_test.pvalue < cfg["alpha"] and confidence_test.statistic >= cfg["minimum_ks_effect"])
                else "stable",
            )
        statuses = [report["status"] for report in reports]
        status = (
            "drift_detected"
            if (
                "drift_detected" in statuses
                or prediction_shift["status"] == "drift_detected"
                or confidence_shift["status"] == "drift_detected"
            )
            else "stable"
            if statuses and all(s == "stable" for s in statuses)
            else "insufficient_data"
        )
        result = {
            "id": _id(),
            "model_id": model_id,
            "dataset_id": model.get("dataset_id"),
            "window_minutes": window_minutes,
            "window_start": _stamp(now - window_minutes * 60),
            "window_end": _stamp(now),
            "sample_count": len(events),
            "minimum_samples": minimum,
            "status": status,
            "features": reports,
            "thresholds": cfg,
            "prediction_shift": prediction_shift,
            "confidence_shift": confidence_shift,
            "created_at": _stamp(now),
            "ts": now,
            "method_notes": (
                "Numerical KS/PSI use quantized reference bins, with approximate p-values "
                "on ties and Bonferroni correction. Category JSD uses indexed labels and "
                "a combined unseen category. No raw input features are retained. "
                "Data or prediction drift is not proof of degradation; only labeled feedback measures quality."
            ),
        }
        self.store.put("drift_reports", result["id"], result)
        if status == "drift_detected":
            changed = [r["feature"] for r in reports if r["status"] == "drift_detected"]
            self._alert(
                "feature_drift" if changed else "prediction_drift",
                "warning",
                (
                    f"Distribution shift in {len(changed)} feature(s); review labeled evidence before retraining."
                    if changed
                    else "Prediction or confidence distribution shifted; review labeled evidence before retraining."
                ),
                model_id,
            )
        self._audit(
            actor,
            "drift.checked",
            result["id"],
            {
                "model_id": model_id,
                "status": status,
                "sample_count": len(events),
            },
        )
        return result
