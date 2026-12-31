"""Durable bounded training worker, reproducible sklearn pipeline, MLflow and quality gates."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import logging
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .datasets import read_frame
from .store import Store

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
ACTIVE = {"validating", "preprocessing", "training", "evaluating", "saving", "cancelling"}
MAX_QUEUE = 12
MAX_ARTIFACT = 64 * 1024 * 1024
LOG = logging.getLogger(__name__)

ALGORITHMS = {
    "logistic_regression": (
        "classification",
        LogisticRegression,
        {"C": (float, 0.0001, 10000), "max_iter": (int, 50, 2000), "class_weight": (str, {"balanced", "none"})},
    ),
    "decision_tree": (
        "classification",
        DecisionTreeClassifier,
        {
            "max_depth": (int, 1, 25),
            "min_samples_split": (int, 2, 500),
            "min_samples_leaf": (int, 1, 250),
            "class_weight": (str, {"balanced", "none"}),
        },
    ),
    "random_forest": (
        "classification",
        RandomForestClassifier,
        {
            "n_estimators": (int, 5, 250),
            "max_depth": (int, 1, 25),
            "min_samples_leaf": (int, 1, 250),
            "class_weight": (str, {"balanced", "none"}),
        },
    ),
    "gradient_boosting": (
        "classification",
        GradientBoostingClassifier,
        {"n_estimators": (int, 5, 250), "max_depth": (int, 1, 10), "learning_rate": (float, 0.001, 1.0)},
    ),
    "linear_regression": ("regression", LinearRegression, {}),
    "ridge": ("regression", Ridge, {"alpha": (float, 0.0001, 10000)}),
    "random_forest_regressor": (
        "regression",
        RandomForestRegressor,
        {"n_estimators": (int, 5, 250), "max_depth": (int, 1, 25), "min_samples_leaf": (int, 1, 250)},
    ),
    "gradient_boosting_regressor": (
        "regression",
        GradientBoostingRegressor,
        {"n_estimators": (int, 5, 250), "max_depth": (int, 1, 10), "learning_rate": (float, 0.001, 1.0)},
    ),
}


class Cancelled(Exception):
    """Worker must not publish if cancellation or restart changed the durable job state."""


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def native(value: Any) -> Any:
    if isinstance(value, np.generic):
        return native(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [native(v) for v in value]
    if value is pd.NA:
        return None
    return value


def checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_artifact(store: Store, relative: str) -> Path:
    result = (store.root / relative).resolve()
    allowed = (store.root / "models").resolve()
    if allowed not in result.parents or not result.is_file():
        raise ValueError("Model artifact missing or outside trusted model store")
    return result


def _finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _bounded_int(value: Any, name: str, lo: int, hi: int) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return value


def _fraction(value: Any, name: str) -> float:
    if not _finite_number(value) or not 0.1 <= value <= 0.4:
        raise ValueError(f"{name} must be between 0.1 and 0.4")
    return float(value)


def normalize_config(store: Store, config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be an object")
    dataset_id = config.get("dataset_id") or config.get("dataset_version_id") or config.get("version_id")
    if not isinstance(dataset_id, str):
        raise ValueError("dataset_id must identify an immutable dataset version")
    dataset = store.get("datasets", dataset_id)
    if not dataset:
        raise KeyError("Dataset version not found")
    problem = dataset["problem"]
    requested_problem = config.get("problem", problem)
    if requested_problem != problem or problem not in ("classification", "regression"):
        raise ValueError("Requested problem does not match dataset")
    algorithm = (
        str(config.get("algorithm", "random_forest" if problem == "classification" else "random_forest_regressor"))
        .strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )
    aliases = {
        "ridge_regression": "ridge",
        "random_forest_classifier": "random_forest",
        "gradient_boosting_classifier": "gradient_boosting",
    }
    algorithm = aliases.get(algorithm, algorithm)
    if problem == "regression" and algorithm in ("random_forest", "gradient_boosting"):
        algorithm += "_regressor"
    if algorithm not in ALGORITHMS or ALGORITHMS[algorithm][0] != problem:
        raise ValueError("Unsupported algorithm for this problem")
    features = config.get("features", [x for x in dataset["columns"] if x != dataset["target"]])
    if (
        not isinstance(features, list)
        or not 1 <= len(features) <= 100
        or any(not isinstance(f, str) for f in features)
        or len(set(features)) != len(features)
    ):
        raise ValueError("features must be a unique non-empty list of valid column names")
    target = config.get("target", dataset["target"])
    if target != dataset["target"] or target in features or not set(features) <= set(dataset["columns"]):
        raise ValueError("Features must belong to the dataset and exclude its target")
    params = config.get("hyperparameters", {})
    if not isinstance(params, dict):
        raise ValueError("hyperparameters must be an object")
    rules = ALGORITHMS[algorithm][2]
    result_params = {}
    for key, value in params.items():
        if key not in rules:
            raise ValueError(f"Unsupported hyperparameter: {key}")
        rule = rules[key]
        if rule[0] is str:
            if not isinstance(value, str) or value not in rule[1]:
                raise ValueError(f"Invalid hyperparameter: {key}")
            result_params[key] = None if value == "none" else value
        else:
            if (
                (rule[0] is int and type(value) is not int)
                or not _finite_number(value)
                or not rule[1] <= value <= rule[2]
            ):
                raise ValueError(f"{key} outside allowed range [{rule[1]}, {rule[2]}]")
            result_params[key] = rule[0](value)
    vfrac = _fraction(config.get("validation_fraction", config.get("validation_split", 0.2)), "validation_fraction")
    tfrac = _fraction(config.get("test_fraction", config.get("test_split", 0.2)), "test_fraction")
    if vfrac + tfrac > 0.65:
        raise ValueError("Validation and test fractions must preserve at least 35% training data")
    split = config.get("split", "stratified" if problem == "classification" else "chronological")
    if split not in {"stratified", "random", "chronological"} or (
        split == "stratified" and problem != "classification"
    ):
        raise ValueError("Invalid split for problem type")
    name = config.get("model_name", config.get("name", dataset["name"]))
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
        raise ValueError("model_name must have 1–100 characters")
    return {
        "dataset_id": dataset_id,
        "model_name": name.strip(),
        "target": target,
        "features": list(features),
        "problem": problem,
        "algorithm": algorithm,
        "hyperparameters": result_params,
        "seed": _bounded_int(config.get("seed", 42), "seed", 0, 2**31 - 1),
        "validation_fraction": vfrac,
        "test_fraction": tfrac,
        "split": split,
        "timeout_seconds": _bounded_int(config.get("timeout_seconds", 180), "timeout_seconds", 5, 900),
    }


def split_indices(y: pd.Series, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.arange(len(y))
    vf, tf = config["validation_fraction"], config["test_fraction"]
    if len(ids) < 30:
        raise ValueError("At least 30 rows are required for independent train, validation and test splits")
    if config["split"] == "chronological":
        test_count = math.ceil(len(ids) * tf)
        val_count = math.ceil(len(ids) * vf)
        train, val, test = (
            ids[: -(test_count + val_count)],
            ids[-(test_count + val_count) : -test_count],
            ids[-test_count:],
        )
    else:
        strat = y if config["split"] == "stratified" else None
        try:
            remain, test = train_test_split(ids, test_size=tf, random_state=config["seed"], stratify=strat)
            train, val = train_test_split(
                remain,
                test_size=vf / (1 - tf),
                random_state=config["seed"] + 1,
                stratify=y.iloc[remain] if strat is not None else None,
            )
        except ValueError as exc:
            raise ValueError("Insufficient samples or class diversity for the requested split") from exc
    if min(len(train), len(val), len(test)) < 2:
        raise ValueError("Splits contain insufficient evaluation samples")
    if config["problem"] == "classification":
        expected = set(y)
        if len(expected) < 2 or len(expected) > 40 or any(set(y.iloc[part]) != expected for part in (train, val, test)):
            raise ValueError("Each classification split must include all 2–40 target classes")
    return train, val, test


def schema_kind(dataset: dict, feature: str) -> str:
    raw = dataset["schema"].get(feature)
    if isinstance(raw, dict):
        raw = raw.get("kind", raw.get("type"))
    s = str(raw).lower()
    return (
        "numeric"
        if s in {"numeric", "number", "integer", "float", "int", "int64", "float64", "float32", "int32"}
        else "categorical"
    )


def prepare_features(df: pd.DataFrame, features: list[str], schema: dict) -> pd.DataFrame:
    # Pure schema-driven conversion, no learned transformations before split.
    output = pd.DataFrame(index=df.index)
    for key in features:
        if schema[key] == "numeric":
            output[key] = pd.to_numeric(df[key], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            output[key] = df[key].map(lambda x: np.nan if pd.isna(x) else str(x)).astype(object)
    return output


def _pipeline(config: dict, schema: dict, baseline: bool = False) -> Pipeline:
    numeric = [c for c in config["features"] if schema[c] == "numeric"]
    categorical = [c for c in config["features"] if schema[c] == "categorical"]
    transforms = []
    if numeric:
        transforms.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transforms.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=2, max_categories=100)),
                    ]
                ),
                categorical,
            )
        )
    prep = ColumnTransformer(transforms, remainder="drop")
    algorithm, problem = config["algorithm"], config["problem"]
    params = dict(config["hyperparameters"])
    if baseline:
        estimator = (
            DummyClassifier(strategy="most_frequent")
            if problem == "classification"
            else DummyRegressor(strategy="mean")
        )
    else:
        if algorithm in {"random_forest", "random_forest_regressor"}:
            params.setdefault("n_estimators", 80)
            params.setdefault("max_depth", 12)
            params["n_jobs"] = 1
        if algorithm == "logistic_regression":
            params.setdefault("max_iter", 500)
        if algorithm not in {"ridge", "linear_regression"}:
            params["random_state"] = config["seed"]
        estimator = ALGORITHMS[algorithm][1](**params)
    return Pipeline([("preprocess", prep), ("estimator", estimator)])


def score(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, problem: str) -> dict:
    t0 = time.perf_counter_ns()
    predictions = pipe.predict(X)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    sample = X.iloc[[0]]
    timings = []
    for _ in range(12):
        start = time.perf_counter_ns()
        pipe.predict(sample)
        timings.append((time.perf_counter_ns() - start) / 1e6)
    result = {
        "samples": len(y),
        "prediction_ms": elapsed_ms,
        "prediction_throughput_rows_s": len(y) / max(elapsed_ms / 1000, 1e-9),
        "latency_p50_ms": float(np.percentile(timings, 50)),
        "latency_p95_ms": float(np.percentile(timings, 95)),
        "latency_p99_ms": float(np.percentile(timings, 99)),
    }
    if problem == "classification":
        classes = list(pipe.classes_)
        binary = len(classes) == 2
        kwargs = (
            {"average": "binary", "pos_label": classes[-1], "zero_division": 0}
            if binary
            else {"average": "weighted", "zero_division": 0}
        )
        result.update(
            {
                "accuracy": accuracy_score(y, predictions),
                "f1": f1_score(y, predictions, **kwargs),
                "precision": precision_score(y, predictions, **kwargs),
                "recall": recall_score(y, predictions, **kwargs),
                "confusion_matrix": confusion_matrix(y, predictions, labels=classes).tolist(),
                "classes": native(classes),
                "per_class": classification_report(y, predictions, labels=classes, output_dict=True, zero_division=0),
                "class_distribution": {str(k): int(v) for k, v in y.value_counts().items()},
                "positive_class": native(classes[-1]) if binary else None,
                "average": "binary" if binary else "weighted",
            }
        )
        try:
            probabilities = pipe.predict_proba(X)
            if binary:
                yy = np.asarray(y == classes[-1], dtype=int)
                result["roc_auc"] = roc_auc_score(yy, probabilities[:, 1])
                result["pr_auc"] = average_precision_score(yy, probabilities[:, 1])
            else:
                result["roc_auc"] = roc_auc_score(
                    y, probabilities, labels=classes, multi_class="ovr", average="weighted"
                )
                result["pr_auc"] = None
        except (ValueError, AttributeError):
            result["roc_auc"], result["pr_auc"] = None, None
    else:
        residual = np.asarray(y, dtype=float) - predictions
        mse = mean_squared_error(y, predictions)
        result.update(
            {
                "mae": mean_absolute_error(y, predictions),
                "mse": mse,
                "rmse": math.sqrt(mse),
                "r2": r2_score(y, predictions),
                "residual": {
                    "mean": float(np.mean(residual)),
                    "std": float(np.std(residual)),
                    "quantiles": np.quantile(residual, [0.05, 0.5, 0.95]).tolist(),
                },
            }
        )
    return native(result)


def _reference(X: pd.DataFrame, schema: dict, seed: int) -> dict:
    result = {}
    for name, kind in schema.items():
        series = X[name]
        valid = series.dropna()
        if kind == "numeric":
            sampled = valid.sample(n=min(1000, len(valid)), random_state=seed) if len(valid) else valid
            result[name] = {
                "kind": kind,
                "values": native(sampled.tolist()),
                "missing": int(series.isna().sum()),
                "count": len(series),
            }
        else:
            counts = valid.value_counts()
            # Explicitly bound storage for high-cardinality categories.
            top = counts.iloc[:500]
            categories = {str(k): int(v) for k, v in top.items()}
            other_key = None
            if len(counts) > 500:
                other_key = "__modelops_other__"
                while other_key in counts.index:
                    other_key += "_"
                categories[other_key] = int(counts.iloc[500:].sum())
            result[name] = {
                "kind": kind,
                "counts": categories,
                "missing": int(series.isna().sum()),
                "count": len(series),
                "truncated_categories": bool(other_key),
                "other_key": other_key,
            }
    return result


def _update_stage(store: Store, job_id: str, status: str, progress: int, message: str) -> dict:
    with store.transaction() as tx:
        job = tx.get("jobs", job_id)
        if not job:
            raise Cancelled("Job disappeared")
        if job["status"] in TERMINAL or job["status"] == "cancelling":
            raise Cancelled("Job is no longer runnable")
        job.update(status=status, progress=progress, updated_at=utc(), heartbeat=utc())
        job["logs"] = (job.get("logs", []) + [f"{utc()} {message}"])[-120:]
        job.setdefault("events", []).append({"status": status, "at": utc(), "progress": progress})
        tx.put("jobs", job_id, job)
    return job


def _finish_failure(store: Store, job_id: str, message: str, state: str = "failed") -> None:
    with store.transaction() as tx:
        job = tx.get("jobs", job_id)
        if not job or job["status"] in TERMINAL:
            return
        if job["status"] == "cancelling":
            state = "cancelled"
        job.update(status=state, error=message, finished_at=utc(), updated_at=utc())
        job["logs"] = (job.get("logs", []) + [f"{utc()} {message}"])[-120:]
        job.setdefault("events", []).append({"status": state, "at": utc(), "progress": job["progress"]})
        tx.put("jobs", job_id, job)
    store.audit(job.get("actor", "worker"), "training." + state, job_id, {"message": message})
    # A killed subprocess may leave its MLflow run RUNNING; reconcile only a known
    # job-owned local run and never turn completed tracking into fabricated success.
    run_id = job.get("mlflow_run_id")
    tracking_db = store.root / "mlflow" / "tracking.sqlite3"
    if run_id and tracking_db.is_file():
        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri="sqlite:///" + tracking_db.resolve().as_posix())
            run = client.get_run(run_id)
            if run.info.status == "RUNNING":
                client.set_terminated(run_id, status="KILLED" if state in {"interrupted", "cancelled"} else "FAILED")
        except Exception:
            # Preserve the primary durable job state and record a distinct diagnostic.
            store.audit(job.get("actor", "worker"), "training.tracking_reconcile_failed", job_id, {})


def _tracking(store: Store) -> Any:
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError("MLflow is required for training; install the project's pinned dependencies") from exc
    # Local SQLite backend and local artifacts; no network service or fabricated tracking.
    tracking_dir = store.root / "mlflow"
    tracking_dir.mkdir(exist_ok=True, parents=True)
    db = (tracking_dir / "tracking.sqlite3").resolve()
    mlflow.set_tracking_uri("sqlite:///" + db.as_posix())
    client = mlflow.tracking.MlflowClient()
    experiment_name = "ModelOps Studio"
    existing = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        client.create_experiment(experiment_name, artifact_location=(tracking_dir / "artifacts").resolve().as_uri())
        if existing is None
        else existing.experiment_id
    )
    return mlflow, experiment_id


def run_worker(store: Store, job_id: str) -> None:
    """Execute one genuine workload. Fail closed without a real MLflow run."""
    artifact_temp = None
    artifact_final = None
    committed = False
    try:
        job = _update_stage(store, job_id, "validating", 10, "Verifying the immutable dataset")
        config = job["config"]
        dataset = store.get("datasets", config["dataset_id"])
        if not dataset:
            raise ValueError("Dataset version is missing")
        df = read_frame(store, config["dataset_id"])
        schema = {f: schema_kind(dataset, f) for f in config["features"]}
        X = prepare_features(df, config["features"], schema)
        y = df[config["target"]]
        if y.isna().any():
            raise ValueError("Target contains missing values")
        if config["problem"] == "regression":
            y = pd.to_numeric(y, errors="coerce")
            if not np.isfinite(y.to_numpy(dtype=float)).all():
                raise ValueError("Regression target must be finite numeric")
        else:
            y = y.astype(str)
        train, val, test = split_indices(y, config)
        _update_stage(store, job_id, "preprocessing", 25, "Creating fixed splits and training-only preprocessing")
        mlflow, experiment_id = _tracking(store)
        model_id = uuid.uuid4().hex
        model_dir = store.root / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        staging = store.root / "staging"
        staging.mkdir(parents=True, exist_ok=True)
        artifact_temp = staging / (job_id + ".joblib.tmp")
        artifact_final = model_dir / (model_id + ".joblib")
        library_versions = {}
        for p in ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "mlflow"):
            library_versions[p] = importlib.metadata.version(p)
        source_revision = "uncommitted"
        try:
            source_revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[1],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
        with mlflow.start_run(experiment_id=experiment_id, run_name=config["model_name"] + " " + job_id[:8]) as run:
            run_id = run.info.run_id
            with store.transaction() as tx:
                tracked = tx.get("jobs", job_id)
                if not tracked or tracked["status"] in TERMINAL or tracked["status"] == "cancelling":
                    raise Cancelled("Cancelled before MLflow tracking")
                tracked.update(mlflow_run_id=run_id, mlflow_experiment_id=experiment_id, heartbeat=utc())
                tx.put("jobs", job_id, tracked)
            mlflow.log_params(
                {
                    "dataset_version": config["dataset_id"],
                    "dataset_sha256": dataset["checksum"],
                    "algorithm": config["algorithm"],
                    "problem": config["problem"],
                    "seed": config["seed"],
                    "validation_fraction": config["validation_fraction"],
                    "test_fraction": config["test_fraction"],
                    "split": config["split"],
                    "feature_count": len(config["features"]),
                    **{f"hp_{k}": v for k, v in config["hyperparameters"].items()},
                }
            )
            mlflow.set_tags(
                {"source_revision": source_revision, "modelops_job_id": job_id, "python": platform.python_version()}
            )
            _update_stage(store, job_id, "training", 40, "Fitting the selected sklearn model")
            pipeline = _pipeline(config, schema)
            baseline = _pipeline(config, schema, baseline=True)
            fit_start = time.perf_counter()
            pipeline.fit(X.iloc[train], y.iloc[train])
            train_seconds = time.perf_counter() - fit_start
            baseline.fit(X.iloc[train], y.iloc[train])
            _update_stage(store, job_id, "evaluating", 70, "Scoring validation, held-out test and baseline")
            validation = score(pipeline, X.iloc[val], y.iloc[val], config["problem"])
            heldout = score(pipeline, X.iloc[test], y.iloc[test], config["problem"])
            base = score(baseline, X.iloc[test], y.iloc[test], config["problem"])
            reference = _reference(X.iloc[train], schema, config["seed"])
            warmup = {k: native(v) for k, v in X.iloc[train[0]].to_dict().items()}
            _update_stage(store, job_id, "saving", 90, "Writing model artifact to staging and logging measured metrics")
            payload = {
                "pipeline": pipeline,
                "features": config["features"],
                "schema": schema,
                "problem": config["problem"],
                "target": config["target"],
                "model_id": model_id,
            }
            joblib.dump(payload, artifact_temp, compress=3)
            size = artifact_temp.stat().st_size
            if size > MAX_ARTIFACT:
                raise ValueError("Model artifact exceeds size limit")
            sha = checksum(artifact_temp)
            metrics = {**heldout, "training_seconds": train_seconds, "artifact_bytes": size}
            split_info = {
                "train": len(train),
                "validation": len(val),
                "test": len(test),
                "seed": config["seed"],
                "method": config["split"],
                "index_hashes": {
                    name: hashlib.sha256(np.asarray(part, dtype="<i8").tobytes()).hexdigest()
                    for name, part in (("train", train), ("validation", val), ("test", test))
                },
            }
            evaluation = {
                "validation": validation,
                "heldout": heldout,
                "baseline": base,
                "splits": split_info,
                "release_evidence_split": "heldout",
                "metric_limitations": "Validation and held-out results are explicitly separated; repeated release decisions on the same holdout are not a fresh test.",
            }
            for name, values in (("validation", validation), ("test", heldout), ("baseline", base)):
                mlflow.log_metrics({name + "_" + k: float(v) for k, v in values.items() if _finite_number(v)})
            mlflow.log_metrics({"training_seconds": train_seconds, "artifact_bytes": size})
            mlflow.log_dict(
                native(
                    {
                        "config": config,
                        "evaluation": evaluation,
                        "packages": library_versions,
                        "source_revision": source_revision,
                        "hardware": {
                            "os": platform.system(),
                            "processor": platform.processor(),
                            "cpu_count": os.cpu_count(),
                        },
                        "artifact_checksum": sha,
                    }
                ),
                "modelops-record.json",
            )
            mlflow.log_artifact(str(artifact_temp), artifact_path="trusted-model")
        # Run context exited successfully: only then publish candidate and job atomically.
        candidate = native(
            {
                "id": model_id,
                "name": config["model_name"],
                "version": 0,
                "algorithm": config["algorithm"],
                "problem": config["problem"],
                "dataset_id": config["dataset_id"],
                "dataset_checksum": dataset["checksum"],
                "job_id": job_id,
                "artifact": artifact_final.relative_to(store.root).as_posix(),
                "checksum": sha,
                "features": config["features"],
                "schema": schema,
                "target": config["target"],
                "metrics": metrics,
                "evaluation": evaluation,
                "reference": reference,
                "warmup_input": warmup,
                "status": "candidate",
                "created_at": utc(),
                "mlflow_run_id": run_id,
                "mlflow_experiment_id": experiment_id,
                "packages": library_versions,
                "source_revision": source_revision,
                "config": config,
                "artifact_size": size,
                "training_seconds": train_seconds,
            }
        )
        with store.transaction() as tx:
            current = tx.get("jobs", job_id)
            if not current or current["status"] != "saving":
                raise Cancelled("Job cancelled or interrupted before publication")
            candidate["version"] = 1 + max(
                (m["version"] for m in tx.list("models") if m["name"] == candidate["name"]), default=0
            )
            os.replace(artifact_temp, artifact_final)
            tx.put("models", model_id, candidate)
            current.update(
                status="completed",
                progress=100,
                model_id=model_id,
                error=None,
                finished_at=utc(),
                updated_at=utc(),
                mlflow_run_id=run_id,
                mlflow_experiment_id=experiment_id,
                duration_seconds=(
                    datetime.now(timezone.utc) - datetime.fromisoformat(current["started_at"])
                ).total_seconds(),
            )
            current["logs"].append(
                f"{utc()} Completed candidate version {candidate['version']}; real MLflow run {run_id}"
            )
            current.setdefault("events", []).append({"status": "completed", "at": utc(), "progress": 100})
            tx.put("jobs", job_id, current)
            tx.audit(job["actor"], "training.completed", job_id, {"model_id": model_id, "run_id": run_id})
        committed = True
    except Cancelled:
        _finish_failure(store, job_id, "Job was cancelled or interrupted", "cancelled")
    except Exception as exc:
        # Never include raw data rows, full local paths or credentials in exposed job messages.
        message = str(exc)
        safe_prefixes = (
            "Dataset version is missing",
            "Target contains missing",
            "Regression target must be",
            "Insufficient samples",
            "Each classification split",
            "At least 30",
            "Splits contain insufficient",
            "Model artifact exceeds",
            "MLflow is required",
            "Dataset artifact",
            "Dataset checksum",
            "Dataset content",
            "Dataset version",
        )
        useful = message if message.startswith(safe_prefixes) else "Training failed: " + type(exc).__name__
        _finish_failure(store, job_id, useful[:400])
    finally:
        if artifact_temp is not None:
            artifact_temp.unlink(missing_ok=True)
        if not committed and artifact_final is not None:
            # If the candidate truly committed (including unexpected audit failures), retain it.
            if not store.get("models", artifact_final.stem):
                artifact_final.unlink(missing_ok=True)


def _quarantine_orphan_models(store: Store) -> None:
    """Recover rename-before-metadata-commit crashes under the server's exclusive lock.

    Preserve every registered artifact and any unrelated file. Only exact names generated
    by this worker are considered. Move unregistered bytes out of the loadable directory
    instead of deleting them; metadata transaction serializes with any old worker commit.
    """
    model_dir = store.root / "models"
    quarantine = store.root / "quarantine"
    if not model_dir.exists():
        return
    if model_dir.is_symlink() or quarantine.is_symlink():
        raise RuntimeError("Refusing model recovery through a symbolic link")
    with store.transaction() as tx:
        records = tx.list("models")
        registered_ids = {str(m["id"]) for m in records}
        registered_paths = {m.get("artifact") for m in records}
        for artifact in model_dir.iterdir():
            if (
                artifact.is_symlink()
                or not artifact.is_file()
                or not re.fullmatch(r"[0-9a-f]{32}\.joblib", artifact.name)
                or artifact.stem in registered_ids
                or artifact.relative_to(store.root).as_posix() in registered_paths
            ):
                continue
            quarantine.mkdir(parents=True, exist_ok=True)
            destination = quarantine / artifact.name
            # Never overwrite an existing quarantined file.
            if destination.exists() or destination.is_symlink():
                destination = quarantine / (artifact.stem + "-" + uuid.uuid4().hex + ".joblib")
            os.replace(artifact, destination)
            tx.audit(
                "system",
                "training.artifact_quarantined",
                artifact.stem,
                {"quarantine": destination.relative_to(store.root).as_posix()},
            )


class TrainingService:
    """Single local dispatcher; durable state and bounded subprocesses."""

    def __init__(self, store: Store):
        self.store = store
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self._proc_lock = threading.RLock()
        self._job: str | None = None
        self.heartbeat = None

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            # Never restart a dispatcher with an unreaped process from an earlier session.
            self._terminate_owned()
            self._stop.clear()
            # Local single-server assumption: previous active jobs cannot safely be resumed
            # without reconstructing their process state and artifacts.
            for job in self.store.list("jobs"):
                if job["status"] in ACTIVE:
                    _finish_failure(
                        self.store, job["id"], "Previous worker was interrupted before commit", "interrupted"
                    )
            _quarantine_orphan_models(self.store)
            self._thread = threading.Thread(target=self._dispatch, name="modelops-dispatcher", daemon=True)
            self._thread.start()

    def submit(self, config: dict, actor: str) -> dict:
        normalized = normalize_config(self.store, config)
        job_id = uuid.uuid4().hex
        job = {
            "id": job_id,
            "status": "queued",
            "progress": 0,
            "logs": [f"{utc()} Queued"],
            "config": normalized,
            "actor": str(actor),
            "created_at": utc(),
            "updated_at": utc(),
            "model_id": None,
            "error": None,
            "events": [{"status": "queued", "at": utc(), "progress": 0}],
            "attempts": 0,
        }
        with self.store.transaction() as tx:
            if sum(j["status"] not in TERMINAL for j in tx.list("jobs")) >= MAX_QUEUE:
                raise ValueError("Training queue is full")
            tx.put("jobs", job_id, job)
        self.store.audit(
            actor,
            "training.queued",
            job_id,
            {"dataset_id": normalized["dataset_id"], "algorithm": normalized["algorithm"]},
        )
        return job

    def cancel(self, job_id: str, actor: str) -> dict:
        with self.store.transaction() as tx:
            job = tx.get("jobs", job_id)
            if job is None:
                raise KeyError("Training job not found")
            if job["status"] in TERMINAL:
                raise ValueError("Completed or closed job cannot be cancelled")
            job["status"] = "cancelled" if job["status"] == "queued" else "cancelling"
            job["updated_at"] = utc()
            if job["status"] == "cancelled":
                job["finished_at"] = utc()
            job["logs"].append(f"{utc()} Cancellation requested")
            job["events"].append({"status": job["status"], "at": utc(), "progress": job["progress"]})
            tx.put("jobs", job_id, job)
        self.store.audit(actor, "training.cancel_requested", job_id, {})
        return job

    def _terminate_owned(self, expected: subprocess.Popen | None = None) -> None:
        """Terminate and reap only the handle this service launched; retain it on failure."""
        with self._proc_lock:
            proc = self._proc
            if proc is None or (expected is not None and proc is not expected):
                return
            if proc.poll() is None:
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=3)
            else:
                proc.wait(timeout=1)
            if proc.poll() is None:
                raise RuntimeError("Training subprocess could not be reaped")
            # Clearing the handle is safe only after exit has been observed.
            self._proc = None

    def _dispatch(self) -> None:
        while not self._stop.is_set():
            self.heartbeat = utc()
            claimed = None
            proc = None
            try:
                with self.store.transaction() as tx:
                    queue = sorted(
                        (j for j in tx.list("jobs") if j["status"] == "queued"), key=lambda j: j["created_at"]
                    )
                    if queue:
                        claimed = queue[0]
                        claimed.update(
                            status="validating",
                            progress=3,
                            started_at=utc(),
                            updated_at=utc(),
                            heartbeat=utc(),
                            attempts=claimed.get("attempts", 0) + 1,
                        )
                        claimed["logs"].append(f"{utc()} Claimed by bounded local worker")
                        tx.put("jobs", claimed["id"], claimed)
                if not claimed:
                    self._stop.wait(0.25)
                    continue
                jid = claimed["id"]
                self._job = jid
                # Low thread limits avoid runaway BLAS/OpenMP parallelism on consumer machines.
                env = dict(os.environ)
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env[key] = "1"
                try:
                    # Serialize handle publication with shutdown; stop may not miss a spawn.
                    with self._proc_lock:
                        if self._stop.is_set():
                            _finish_failure(self.store, jid, "Worker shutdown interrupted this job", "interrupted")
                            continue
                        if self._proc is not None:
                            raise RuntimeError("Previous subprocess has not been reaped")
                        proc = subprocess.Popen(
                            [sys.executable, "-m", "modelops.training", "--worker", str(self.store.root), jid],
                            cwd=Path(__file__).resolve().parents[1],
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        self._proc = proc
                except OSError:
                    # Retry only safe process creation failures before any training began.
                    with self.store.transaction() as tx:
                        retry = tx.get("jobs", jid)
                        if retry and retry["status"] == "validating" and retry.get("attempts", 1) < 2:
                            retry.update(status="queued", progress=0, updated_at=utc())
                            retry["logs"].append(f"{utc()} Retrying a process startup failure once")
                            tx.put("jobs", jid, retry)
                        else:
                            retry = None
                    if retry is not None:
                        self._stop.wait(0.5)
                        continue
                    raise
                started = time.monotonic()
                while proc.poll() is None:
                    self.heartbeat = utc()
                    state = self.store.get("jobs", jid)
                    reason = None
                    finish = "failed"
                    if self._stop.is_set():
                        reason = "Worker shutdown interrupted this job"
                        finish = "interrupted"
                    elif state and state["status"] == "cancelling":
                        reason = "Cancelled by request"
                        finish = "cancelled"
                    elif time.monotonic() - started > claimed["config"]["timeout_seconds"]:
                        reason = "Training exceeded configured timeout"
                    if reason:
                        self._terminate_owned(proc)
                        _finish_failure(self.store, jid, reason, finish)
                        # Remove only the staging file dedicated to this exact failed job.
                        (self.store.root / "staging" / (jid + ".joblib.tmp")).unlink(missing_ok=True)
                        break
                    self._stop.wait(0.15)
                current = self.store.get("jobs", jid)
                if current and current["status"] not in TERMINAL:
                    if self._stop.is_set():
                        _finish_failure(self.store, jid, "Worker shutdown interrupted this job", "interrupted")
                    else:
                        _finish_failure(self.store, jid, "Training process exited before publishing a candidate")
                (self.store.root / "staging" / (jid + ".joblib.tmp")).unlink(missing_ok=True)
            except Exception:
                # A DB read, process wait, or supervision error must never leave a live
                # child behind when control returns to the queue. Terminate first, then
                # attempt to persist the failure; if either step fails, stop dispatching.
                try:
                    if proc is not None:
                        self._terminate_owned(proc)
                    if claimed:
                        _finish_failure(
                            self.store, claimed["id"], "Training dispatcher failed to start or supervise its worker"
                        )
                except Exception:
                    LOG.error("Training dispatcher stopped: supervision recovery failed")
                    self._stop.set()
                self._stop.wait(0.5)
            finally:
                try:
                    if proc is not None:
                        self._terminate_owned(proc)
                except Exception:
                    # Keep the owned handle for shutdown/recovery; do not dispatch more.
                    LOG.error("Training dispatcher stopped: owned subprocess not reaped")
                    self._stop.set()
                with self._proc_lock:
                    if self._proc is None:
                        self._job = None

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            # Stop the child even when the dispatcher itself is blocked on SQLite.
            self._terminate_owned()
            if self._thread:
                self._thread.join(timeout=8)
                # A supervised child cannot be started after stop has been signaled.
                # Recheck in case it was published just before shutdown obtained the lock.
                self._terminate_owned()
                if self._thread.is_alive():
                    raise RuntimeError("Training dispatcher did not stop within shutdown limit")

    def status(self) -> dict:
        return {
            "running": bool(self._thread and self._thread.is_alive()),
            "heartbeat": self.heartbeat,
            "active_job": self._job,
            "queue_capacity": MAX_QUEUE,
        }


def evaluate_gate(store: Store, model_id: str, policy: dict, actor: str) -> dict:
    if not isinstance(policy, dict):
        raise ValueError("Gate policy must be an object")
    model = store.get("models", model_id)
    if model is None:
        raise KeyError("Model version not found")
    if model.get("status") in {"approved", "deployed", "superseded", "archived", "retired"} or model.get("approved_at"):
        raise ValueError("Cannot replace gate evidence for a released or archived version")
    metric_rules = {
        "min_accuracy": ("accuracy", "min"),
        "min_f1": ("f1", "min"),
        "min_precision": ("precision", "min"),
        "min_recall": ("recall", "min"),
        "max_rmse": ("rmse", "max"),
        "max_mae": ("mae", "max"),
        "max_latency_ms": ("latency_p95_ms", "max"),
        "max_p95_latency_ms": ("latency_p95_ms", "max"),
        "max_artifact_bytes": ("artifact_bytes", "max"),
        "min_samples": ("samples", "min"),
    }
    supported = set(metric_rules) | {"baseline_tolerance", "compare_to_active", "version", "required_schema"}
    if not set(policy) <= supported:
        raise ValueError("Unsupported quality gate field(s)")
    effective = {"min_samples": 20, "max_artifact_bytes": MAX_ARTIFACT, **policy}
    if not any(
        k in policy
        for k in metric_rules
        if metric_rules[k][0] in {"accuracy", "f1", "precision", "recall", "rmse", "mae"}
    ):
        if model["problem"] == "classification":
            effective["min_f1"] = 0.5
        else:
            effective["max_rmse"] = float(model.get("evaluation", {}).get("baseline", {}).get("rmse", 0))
    checks = []

    def check(name: str, passed: bool, actual: Any = None, limit: Any = None) -> None:
        checks.append({"name": name, "passed": bool(passed), "actual": native(actual), "threshold": native(limit)})

    try:
        path = safe_artifact(store, model["artifact"])
        actual_sha = checksum(path)
        actual_size = path.stat().st_size
        size_matches = actual_size == model.get("metrics", {}).get("artifact_bytes", actual_size)
        check(
            "artifact_integrity",
            actual_sha == model["checksum"] and size_matches and actual_size <= MAX_ARTIFACT,
            actual_sha,
            model["checksum"],
        )
    except (OSError, ValueError, KeyError):
        check("artifact_integrity", False, "missing or inaccessible", model.get("checksum"))
    schema = model.get("schema", {})
    features = model.get("features", [])
    required = effective.get("required_schema", schema)
    if not isinstance(required, dict):
        raise ValueError("required_schema must be a schema map")
    check(
        "schema_compatibility",
        bool(features) and set(features) == set(schema) and schema == required,
        list(schema),
        list(required),
    )
    metrics = dict(model.get("metrics", {}))
    if metrics.get("samples") is None:
        check("heldout_evidence", False, None, "heldout")
    else:
        check(
            "heldout_evidence",
            model.get("evaluation", {}).get("release_evidence_split") == "heldout",
            model.get("evaluation", {}).get("release_evidence_split"),
            "heldout",
        )
    for rule, (metric, direction) in metric_rules.items():
        if rule not in effective:
            continue
        limit = effective[rule]
        if (
            not _finite_number(limit)
            or limit < 0
            or (metric in {"f1", "precision", "recall", "accuracy"} and limit > 1)
        ):
            raise ValueError("Invalid quality gate threshold: " + rule)
        actual = metrics.get(metric)
        passed = _finite_number(actual) and (actual >= limit if direction == "min" else actual <= limit)
        check(rule, passed, actual, limit)
    if "baseline_tolerance" in effective:
        tolerance = effective["baseline_tolerance"]
        if not _finite_number(tolerance) or not 0 <= tolerance <= 1:
            raise ValueError("baseline_tolerance must be between zero and one")
        metric = "f1" if model["problem"] == "classification" else "rmse"
        baseline = model.get("evaluation", {}).get("baseline", {}).get(metric)
        value = metrics.get(metric)
        eligible = _finite_number(baseline) and _finite_number(value)
        target = (baseline - tolerance if metric == "f1" else baseline * (1 + tolerance)) if eligible else None
        check(
            "baseline_comparison", eligible and (value >= target if metric == "f1" else value <= target), value, target
        )
    if effective.get("compare_to_active"):
        # Explicit comparison only when an active same-lineage model is identifiable.
        active = [
            m
            for m in store.list("models")
            if m.get("status") == "deployed" and m.get("name") == model.get("name") and m["id"] != model_id
        ]
        active = sorted(active, key=lambda m: m.get("version", 0), reverse=True)
        metric = "f1" if model["problem"] == "classification" else "rmse"
        value = metrics.get(metric)
        ref = active[0]["metrics"].get(metric) if active else None
        same_split = (
            bool(active)
            and active[0].get("evaluation", {}).get("splits", {}).get("index_hashes", {}).get("test") is not None
            and active[0].get("evaluation", {}).get("splits", {}).get("index_hashes", {}).get("test")
            == model.get("evaluation", {}).get("splits", {}).get("index_hashes", {}).get("test")
        )
        compatible = (
            bool(active)
            and same_split
            and active[0].get("dataset_id") == model.get("dataset_id")
            and active[0].get("features") == features
        )
        check(
            "active_model_comparison",
            compatible
            and _finite_number(value)
            and _finite_number(ref)
            and (value >= ref if metric == "f1" else value <= ref),
            value,
            ref,
        )
    gate = native(
        {
            "id": uuid.uuid4().hex,
            "model_id": model_id,
            "passed": all(c["passed"] for c in checks),
            "checks": checks,
            "policy": effective,
            "policy_version": str(effective.get("version", "1")),
            "created_at": utc(),
            "actor": str(actor),
            "metrics": metrics,
        }
    )
    with store.transaction() as tx:
        latest = tx.get("models", model_id)
        if latest is None:
            raise KeyError("Model version not found")
        if (
            latest.get("status") in {"approved", "deployed", "superseded", "archived", "retired"}
            or latest.get("approved_at")
            or latest.get("checksum") != model.get("checksum")
        ):
            raise ValueError("Model changed during gate evaluation")
        latest["gate"] = gate
        latest["status"] = "evaluated" if gate["passed"] else "rejected"
        tx.put("models", model_id, latest)
        tx.put("gates", gate["id"], gate)
        tx.audit(
            actor,
            "gate.passed" if gate["passed"] else "gate.failed",
            model_id,
            {"gate_id": gate["id"], "checks": len(checks)},
        )
    return gate


def main() -> None:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        run_worker(Store(Path(sys.argv[2])), sys.argv[3])
    else:
        raise SystemExit("Usage: python -m modelops.training --worker DATA_ROOT JOB_ID")


if __name__ == "__main__":
    main()
