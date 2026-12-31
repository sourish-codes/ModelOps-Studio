"""Reproduce the local CPU-only ModelOps lifecycle benchmark in temporary storage.

Run from repository root: python benchmarks/run.py
No live runtime files, credentials, or outside services are used.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from fastapi.testclient import TestClient
import numpy as np
import psutil
from sklearn.metrics import accuracy_score, f1_score

from modelops.datasets import read_frame
from modelops.main import create_app
from modelops.security import local_tokens
from modelops.training import split_indices

SEED = 42
PREDICTION_SAMPLE_SEED = 733
ROWS = 1500
TRIALS = 3
WORKERS = 4
DEFAULT_REQUESTS = 100
ROLLBACK_REQUESTS = 40


def package_versions():
    return {p: importlib.metadata.version(p) for p in (
        "fastapi", "starlette", "httpx", "mlflow", "scikit-learn", "numpy",
        "pandas", "scipy", "joblib", "psutil", "sqlalchemy")}


def file_hashes():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "modelops").glob("*.py"))}


def read_small(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def hardware():
    cpu = platform.processor() or platform.machine()
    cpuinfo = read_small("/proc/cpuinfo") or ""
    for line in cpuinfo.splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    proc = psutil.Process()
    try:
        affinity = len(proc.cpu_affinity())
    except (AttributeError, OSError, psutil.Error):
        affinity = None
    return {"platform": platform.system(), "kernel": platform.release(),
            "architecture": platform.machine(), "python": platform.python_version(),
            "cpu_model": cpu, "logical_cpu_count": os.cpu_count(),
            "available_affinity_cpus": affinity,
            "cgroup_cpu_max": read_small("/sys/fs/cgroup/cpu.max"),
            "cgroup_memory_max": read_small("/sys/fs/cgroup/memory.max"),
            "memory_total_visible_bytes": psutil.virtual_memory().total,
            "gpu_used": False, "packages": package_versions()}


class MemorySampler:
    """Sample parent + descendant RSS; not an exact per-process peak or unique RSS."""

    def __init__(self):
        self.stop_event = Event()
        self.parent = psutil.Process()
        self.samples = []
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                processes = [self.parent, *self.parent.children(recursive=True)]
                total = 0
                for process in processes:
                    try:
                        total += process.memory_info().rss
                    except (psutil.Error, OSError):
                        pass
                self.samples.append(total)
            except (psutil.Error, OSError):
                pass
            self.stop_event.wait(.05)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=1)


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def successful(client, method, path, token, **kwargs):
    resp = client.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs)
    if not 200 <= resp.status_code < 300:
        raise RuntimeError(f"{method} {path} failed with HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def wait_job(client, token, jid):
    start = time.monotonic()
    while time.monotonic() - start < 180:
        job = successful(client, "GET", f"/v1/training/jobs/{jid}", token)
        if job["status"] == "completed":
            return job
        if job["status"] in {"failed", "cancelled", "interrupted"}:
            raise RuntimeError(f"Training failed: {job['status']}; {job.get('error')}")
        time.sleep(.75)
    raise TimeoutError("Training did not complete within 180 seconds")


def payload_rows(store, data_id, config, count):
    frame = read_frame(store, data_id)
    _, _, test_idx = split_indices(frame[config["target"]].astype(str), config)
    # The same fixed held-out sample for each trial; no training observations.
    selected = np.random.default_rng(PREDICTION_SAMPLE_SEED).choice(test_idx, size=count, replace=False)
    rows = []
    for row_index in selected:
        row = frame.iloc[int(row_index)]
        features = {key: (value.item() if hasattr(value := row[key], "item") else value)
                    for key in config["features"]}
        rows.append((features, str(row[config["target"]])))
    return rows


def summarize_requests(events, wall_ms):
    successes = [e for e in events if e["ok"]]
    durations = [e["ms"] for e in events]
    inference = [e["server_ms"] for e in successes]
    percentile = lambda xs, percent: float(np.percentile(xs, percent)) if xs else None
    truths = [e["truth"] for e in successes if e["truth"] is not None]
    predicted = [e["prediction"] for e in successes if e["truth"] is not None]
    return {
        "requests": len(events), "successes": len(successes), "failures": len(events) - len(successes),
        "status_counts": dict(Counter(str(e["status"]) for e in events)),
        "model_versions": dict(Counter(str(e["version"]) for e in successes)),
        "success_rate": len(successes) / len(events) if events else None,
        "wall_ms": wall_ms, "throughput_requests_s": len(events) / (wall_ms / 1000) if wall_ms else None,
        "successful_throughput_requests_s": len(successes) / (wall_ms / 1000) if wall_ms else None,
        "request_p50_ms": percentile(durations, 50), "request_p95_ms": percentile(durations, 95),
        "request_p99_ms": percentile(durations, 99),
        "server_inference_p50_ms": percentile(inference, 50), "server_inference_p95_ms": percentile(inference, 95),
        "server_inference_p99_ms": percentile(inference, 99),
        "heldout_sample_accuracy": float(accuracy_score(truths, predicted)) if truths else None,
        "heldout_sample_f1": float(f1_score(truths, predicted, pos_label="1", zero_division=0)) if truths else None,
        "labeled_sample_count": len(truths)}


def predict_one(client, token, row, expected_ids):
    features, truth = row
    start_ns = time.perf_counter_ns()
    try:
        resp = client.post("/v1/predict", json={"features": features}, headers={"Authorization": f"Bearer {token}"})
        ms = (time.perf_counter_ns() - start_ns) / 1e6
        data = resp.json() if resp.status_code == 200 else {}
        ok = resp.status_code == 200 and data.get("model_id") in expected_ids and str(data.get("prediction")) in {"0", "1"}
        return {"status": resp.status_code, "ok": ok, "ms": ms, "server_ms": data.get("latency_ms"),
                "version": data.get("model_version"), "model_id": data.get("model_id"),
                "prediction": str(data.get("prediction")), "truth": truth, "start_ns": start_ns,
                "finish_ns": time.perf_counter_ns()}
    except Exception as exc:
        return {"status": type(exc).__name__, "ok": False, "ms": (time.perf_counter_ns() - start_ns) / 1e6,
                "truth": truth, "start_ns": start_ns, "finish_ns": time.perf_counter_ns()}


def traffic(client, token, rows, model_id):
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        events = list(pool.map(lambda row: predict_one(client, token, row, {model_id}), rows))
    return summarize_requests(events, elapsed(start)), events


def rollback_while_serving(client, tokens, rows, current, previous):
    # Genuine parallel traffic during a rollback. Start a few requests before
    # issuing the rollback, then keep requests flowing in the same pool.
    start = time.perf_counter()
    ready = Event()
    def task(row):
        ready.set()
        return predict_one(client, tokens["predictor"], row, {current["id"], previous["id"]})
    copies = (rows * ((ROLLBACK_REQUESTS // len(rows)) + 1))[:ROLLBACK_REQUESTS]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(task, row) for row in copies]
        ready.wait(timeout=5)
        begin_ns = time.perf_counter_ns()
        rollback = successful(client, "POST", "/v1/deployments/rollback", tokens["admin"],
                              json={"model_id": previous["id"], "reason": "Isolated controlled benchmark"})
        end_ns = time.perf_counter_ns()
        events = [f.result() for f in futures]
    after = predict_one(client, tokens["predictor"], rows[0], {previous["id"]})
    stats = summarize_requests(events, elapsed(start))
    overlapping = [e for e in events if e["start_ns"] <= end_ns and e["finish_ns"] >= begin_ns]
    stats.update({"rollback_request_ms": (end_ns-begin_ns)/1e6,
                  "rollback_prepare_ms": rollback.get("prepare_ms"),
                  "rollback_service_duration_ms": rollback.get("duration_ms"),
                  "overlap_requests": len(overlapping), "overlap_successes": sum(e["ok"] for e in overlapping),
                  "overlap_versions": dict(Counter(str(e.get("version")) for e in overlapping if e["ok"])),
                  "from_version": current["version"], "to_version": previous["version"],
                  "post_rollback_prediction_correct_version": after["ok"],
                  "deployment_status": rollback["status"]})
    return stats


def run(request_count):
    before_hashes = file_hashes()
    begin = time.perf_counter()
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        git_rev = None
    report = {"kind": "cpu-local-synthetic-control-plane-benchmark", "started_at": datetime.now(timezone.utc).isoformat(),
              "environment": hardware(), "source_revision": git_rev, "source_sha256": before_hashes,
              "configuration": {"dataset_seed": SEED, "training_seed": SEED, "prediction_sample_seed": PREDICTION_SAMPLE_SEED,
                                "rows": ROWS, "trials": TRIALS, "request_count_per_trial": request_count,
                                "concurrency": WORKERS, "rollback_requests": ROLLBACK_REQUESTS,
                                "dataset_description": "Deterministic synthetic transaction risk, not actual financial fraud",
                                "training_algorithm": "random_forest", "hyperparameters": {"n_estimators": 40, "max_depth": 8, "class_weight": "balanced"},
                                "split": "stratified; 60% training, 20% validation, 20% held-out",
                                "transport": "FastAPI HTTP through Starlette TestClient in-process ASGI; no TCP network",
                                "drift_control": "Trial 1/3 unmodified heldout samples; trial 2 amount + 10000 and new region. Labels deliberately not scored after shift."},
              "trials": []}
    with TemporaryDirectory(prefix="modelops-isolated-benchmark-") as td:
        root = Path(td)
        app = create_app(root)
        tokens = local_tokens(root)
        with TestClient(app) as client:
            dataset = successful(client, "POST", "/v1/datasets/synthetic", tokens["engineer"],
                                 json={"problem": "classification", "seed": SEED, "rows": ROWS})
            report["dataset"] = {"checksum": dataset["checksum"], "version": dataset["version"],
                                 "rows": dataset["rows"], "target_distribution": dataset["validation"]["target_distribution"]}
            models = []
            for trial in range(1, TRIALS + 1):
                start = time.perf_counter()
                with MemorySampler() as memory:
                    job = successful(client, "POST", "/v1/training/jobs", tokens["engineer"],
                                     json={"dataset_id": dataset["id"], "algorithm": "random_forest", "model_name": "Benchmark risk classifier",
                                           "seed": SEED, "validation_fraction": .2, "test_fraction": .2, "split": "stratified",
                                           "hyperparameters": report["configuration"]["hyperparameters"], "timeout_seconds": 180})
                    job = wait_job(client, tokens["viewer"], job["id"])
                total_job_ms = elapsed(start)
                model = successful(client, "GET", f"/v1/models/{job['model_id']}", tokens["viewer"])
                models.append(model)
                import mlflow
                tracking_uri = "sqlite:///" + (root / "mlflow/tracking.sqlite3").resolve().as_posix()
                run_info = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri).get_run(job["mlflow_run_id"])
                run_matches = run_info.info.status == "FINISHED" and run_info.data.params.get("dataset_sha256") == dataset["checksum"]
                gate_start = time.perf_counter()
                gate = successful(client, "POST", f"/v1/models/{model['id']}/evaluate", tokens["engineer"],
                                  json={"policy": {"min_f1": .5, "min_samples": 20}})
                gate_ms = elapsed(gate_start)
                if not gate["passed"]:
                    raise AssertionError("Benchmark candidate failed the configured gate; not deploying")
                start = time.perf_counter()
                successful(client, "POST", f"/v1/models/{model['id']}/approve", tokens["reviewer"], json={"reason": "Synthetic benchmark gate passed"})
                approval_ms = elapsed(start)
                start = time.perf_counter()
                deployment = successful(client, "POST", "/v1/deployments", tokens["admin"],
                                        json={"model_id": model["id"], "reason": "Controlled benchmark"})
                deploy_ms = elapsed(start)
                rows = payload_rows(app.state.store, dataset["id"], job["config"], request_count)
                if trial == 2:
                    rows = [({**features, "amount": float(features["amount"]) + 10000, "region": "benchmark_new_region"}, None)
                            for features, _ in rows]
                perf, _ = traffic(client, tokens["predictor"], rows, model["id"])
                drift_start = time.perf_counter()
                drift = successful(client, "POST", "/v1/drift/check", tokens["engineer"],
                                   json={"model_id": model["id"], "window_minutes": 60, "thresholds": {"minimum_samples": 50}})
                drift_ms = elapsed(drift_start)
                m = model["metrics"]
                trial_record = {
                    "trial": trial, "model_version": model["version"],
                    "algorithm": model["algorithm"], "mlflow_run_id": job["mlflow_run_id"], "mlflow_status": run_info.info.status,
                    "mlflow_run_verified": bool(run_matches),
                    "mlflow_recorded_duration_ms": run_info.info.end_time - run_info.info.start_time,
                    "training_fit_seconds": m["training_seconds"], "job_worker_duration_seconds": job.get("duration_seconds"),
                    "job_submit_to_observed_complete_ms": total_job_ms,
                    "max_sampled_parent_and_children_rss_bytes": max(memory.samples, default=0), "rss_samples": len(memory.samples),
                    "artifact_size_bytes": m["artifact_bytes"], "artifact_checksum": model["checksum"],
                    "heldout": {k: m[k] for k in ("samples", "accuracy", "f1", "precision", "recall", "roc_auc", "pr_auc")},
                    "validation_f1": model["evaluation"]["validation"]["f1"],
                    "test_split_hash": model["evaluation"]["splits"]["index_hashes"]["test"],
                    "baseline_f1": model["evaluation"]["baseline"]["f1"],
                    "quality_gate": {"passed": gate["passed"], "duration_ms": gate_ms, "checks": gate["checks"]},
                    "approval_ms": approval_ms, "deployment_request_ms": deploy_ms,
                    "deployment_prepare_ms": deployment.get("prepare_ms"), "deployment_service_duration_ms": deployment.get("duration_ms"),
                    "deployment_status": deployment["status"], "prediction_requests": perf,
                    "drift": {"scenario": "shifted amount and new region" if trial == 2 else "unshifted heldout",
                              "status": drift["status"], "comparison_ms": drift_ms, "report": drift},
                }
                report["trials"].append(trial_record)
                print(f"Trial {trial}: fit {m['training_seconds']:.3f}s; heldout F1={m['f1']:.3f}; "
                      f"{perf['successes']}/{perf['requests']} predictions, {perf['throughput_requests_s']:.1f} req/s, "
                      f"p95 {perf['request_p95_ms']:.1f}ms; drift {drift['status']}", flush=True)
            normal_rows = payload_rows(app.state.store, dataset["id"], job["config"], request_count)
            report["rollback"] = rollback_while_serving(client, tokens, normal_rows, models[-1], models[-2])
            report["monitoring_totals"] = {k: v for k, v in successful(client, "GET", "/v1/monitoring/overview", tokens["viewer"]).items()
                                             if k in {"requests", "successes", "errors", "success_rate"}}
    report["duration_seconds"] = time.perf_counter() - begin
    report["source_sha256_after"] = file_hashes()
    report["source_unchanged"] = before_hashes == report["source_sha256_after"]
    report["reproducibility"] = {
        "same_test_indices": len({r["test_split_hash"] for r in report["trials"]}) == 1,
        "heldout_f1_range": max(t["heldout"]["f1"] for t in report["trials"]) - min(t["heldout"]["f1"] for t in report["trials"]),
        "heldout_accuracy_range": max(t["heldout"]["accuracy"] for t in report["trials"]) - min(t["heldout"]["accuracy"] for t in report["trials"])}
    report["summary"] = {
        "total_concurrent_trial_requests": sum(t["prediction_requests"]["requests"] for t in report["trials"]),
        "total_successful_trial_requests": sum(t["prediction_requests"]["successes"] for t in report["trials"]),
        "median_trial_rps": statistics.median(t["prediction_requests"]["throughput_requests_s"] for t in report["trials"]),
        "median_trial_request_p95_ms": statistics.median(t["prediction_requests"]["request_p95_ms"] for t in report["trials"]),
        "median_fit_seconds": statistics.median(t["training_fit_seconds"] for t in report["trials"]),
        "median_heldout_f1": statistics.median(t["heldout"]["f1"] for t in report["trials"])}
    return report


def save(report, outdir):
    outdir.mkdir(exist_ok=True, parents=True)
    path = outdir / "lifecycle-cpu.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = [
        "trial", "model_version", "training_fit_seconds", "job_worker_duration_seconds", "job_submit_to_observed_complete_ms",
        "mlflow_recorded_duration_ms", "mlflow_status", "mlflow_run_verified", "max_sampled_parent_and_children_rss_bytes",
        "artifact_size_bytes", "heldout_accuracy", "heldout_f1", "heldout_precision", "heldout_recall",
        "heldout_roc_auc", "heldout_pr_auc", "baseline_f1", "deployment_request_ms", "deployment_prepare_ms",
        "requests", "successes", "failures", "throughput_requests_s", "request_p50_ms", "request_p95_ms",
        "request_p99_ms", "server_inference_p95_ms", "heldout_sample_accuracy", "heldout_sample_f1", "drift_status", "drift_comparison_ms"]
    with (outdir / "lifecycle-cpu.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        for t in report["trials"]:
            writer.writerow({**t, **t["prediction_requests"],
                             **{f"heldout_{k}": v for k, v in t["heldout"].items()},
                             "drift_status": t["drift"]["status"], "drift_comparison_ms": t["drift"]["comparison_ms"]})
    # Separate feature-level drift report is useful for charting without
    # flattening nullable numerical vs categorical measures into fake zeros.
    fields = ["trial", "scenario", "feature", "kind", "status", "reference_count", "window_count",
              "missing_rate_change", "ks_statistic", "adjusted_p_value", "psi", "js_divergence", "new_category_rate"]
    with (outdir / "drift-features.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        for trial in report["trials"]:
            for row in trial["drift"]["report"]["features"]:
                writer.writerow({"trial": trial["trial"], "scenario": trial["drift"]["scenario"], **row})
    print(f"Saved results: {outdir.relative_to(ROOT) if outdir.is_relative_to(ROOT) else outdir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=DEFAULT_REQUESTS, choices=range(50, 111), metavar="50..110")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "results")
    cfg = parser.parse_args()
    benchmark = run(cfg.requests)
    save(benchmark, cfg.output)
    print(json.dumps({"summary": benchmark["summary"], "reproducibility": benchmark["reproducibility"],
                      "rollback": benchmark["rollback"], "source_unchanged": benchmark["source_unchanged"]}, indent=2), flush=True)
