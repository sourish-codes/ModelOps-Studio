"""Bounded, content-addressed dataset ingress, analysis and reproducible fixtures.

The immutable artifact is the exact uploaded bytes. Re-parsing performs the same
normalization as ingestion and verifies the byte hash before a training worker
ever sees data. No dataset paths or URLs come from an HTTP caller.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import tempfile
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024
MAX_ROWS = 100_000
MAX_COLUMNS = 64
MAX_CELLS = 2_000_000
MAX_CELL_CHARS = 16_384
MAX_TARGET_CLASSES = 50
MAX_ABS_NUMERIC = 1e15
PREVIEW_ROWS = 20
MISSING_TOKENS = {"", "na", "n/a", "null", "nan", "<na>"}
FORMATS = {"csv", "parquet"}
PROBLEMS = {"classification", "regression"}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _label(value: Any, what: str, limit: int = 128) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be text")
    value = value.strip()
    if not value or len(value) > limit or any(unicodedata.category(c).startswith("C") for c in value):
        raise ValueError(f"{what} must be 1–{limit} printable characters")
    return value


def _headers(raw: list[Any]) -> list[str]:
    if not raw or len(raw) > MAX_COLUMNS:
        raise ValueError(f"dataset must contain 1–{MAX_COLUMNS} columns")
    result = [_label(x, "column name") for x in raw]
    if len(set(result)) != len(result):
        raise ValueError("duplicate column names are not allowed")
    return result


def _cell(value: Any) -> Any:
    if value is None or value is pd.NA:
        return np.nan
    if isinstance(value, str):
        if len(value) > MAX_CELL_CHARS:
            raise ValueError(f"cell exceeds {MAX_CELL_CHARS} characters")
        value = value.strip()
        if any((unicodedata.category(c) == "Cc" and c not in "\t\r\n") for c in value):
            raise ValueError("cell contains invalid control characters")
        return np.nan if value.lower() in MISSING_TOKENS else value
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return np.nan
        if not math.isfinite(float(value)):
            raise ValueError("non-finite numerical value")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return value
    # The initial training engine only accepts tabular scalar number/string
    # columns. Rich nested, binary, or arbitrary Python objects are not coerced.
    raise ValueError(f"unsupported cell type: {type(value).__name__}")


def _from_csv(content: bytes) -> pd.DataFrame:
    try:
        txt = content.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be UTF-8 encoded") from exc
    if "\x00" in txt:
        raise ValueError("CSV contains NUL bytes")
    try:
        reader = csv.reader(io.StringIO(txt, newline=""), strict=True)
        cols = _headers(next(reader, []))
        rows: list[list[Any]] = []
        for row in reader:
            # Permit whitespace-only lines between complete records.
            if not row:
                continue
            if len(row) != len(cols):
                raise ValueError(f"CSV record at line {reader.line_num} has {len(row)} cells; expected {len(cols)}")
            if len(rows) >= MAX_ROWS or (len(rows) + 1) * len(cols) > MAX_CELLS:
                raise ValueError("dataset row/cell parsing limit exceeded")
            rows.append([_cell(cell) for cell in row])
    except csv.Error as exc:
        raise ValueError(f"invalid CSV structure: {exc}") from exc
    return pd.DataFrame(rows, columns=cols, dtype=object)


def _from_parquet(content: bytes) -> pd.DataFrame:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Parquet support requires the optional pyarrow dependency") from exc
    try:
        pfile = pq.ParquetFile(pa.BufferReader(content))
        meta = pfile.metadata
        cols = _headers(pfile.schema_arrow.names)
        if meta.num_rows > MAX_ROWS or meta.num_rows * len(cols) > MAX_CELLS:
            raise ValueError("dataset row/cell parsing limit exceeded")
        if sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups)) > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("Parquet uncompressed byte limit exceeded")
        allowed = lambda typ: (
            pa.types.is_integer(typ)
            or pa.types.is_floating(typ)
            or pa.types.is_string(typ)
            or pa.types.is_large_string(typ)
            or pa.types.is_boolean(typ)
            or pa.types.is_null(typ)
        )
        if any(not allowed(field.type) for field in pfile.schema_arrow):
            raise ValueError("Parquet columns must use scalar numeric, string or boolean types")
        data = pfile.read(use_threads=False)
        if data.nbytes > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("Parquet decoded byte limit exceeded")
        frame = data.to_pandas()
        frame.columns = cols
        return pd.DataFrame({col: frame[col].map(_cell) for col in cols})
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("invalid or unsupported Parquet file") from exc


def _decode(content: bytes, format: str) -> tuple[pd.DataFrame, dict[str, str]]:
    if not isinstance(content, bytes) or not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"dataset must contain 1–{MAX_UPLOAD_BYTES} bytes")
    if format not in FORMATS:
        raise ValueError("only CSV and Parquet uploads are supported")
    frame = _from_csv(content) if format == "csv" else _from_parquet(content)
    if frame.empty:
        raise ValueError("dataset has no rows")
    schema: dict[str, str] = {}
    for col in frame.columns:
        original = frame[col]
        available = original.notna()
        candidate = pd.to_numeric(original, errors="coerce")
        # If all observed values parse numerically, preserve numeric types. An
        # entirely missing column remains numeric to let the worker choose
        # whether to exclude it during preprocessing.
        if candidate[available].notna().all():
            nums = candidate.to_numpy(dtype=float, na_value=np.nan)
            present = nums[~np.isnan(nums)]
            if not np.isfinite(present).all():
                raise ValueError(f"column {col!r} contains non-finite numerical values")
            if present.size and (np.abs(present) > MAX_ABS_NUMERIC).any():
                raise ValueError(f"column {col!r} exceeds the supported numerical magnitude ({MAX_ABS_NUMERIC:g})")
            frame[col] = nums
            schema[col] = "numeric"
        else:
            # String categories are consistent across ingestion, training and
            # serving, while missing categories remain actual NaN.
            frame[col] = original.map(lambda cell: str(cell) if pd.notna(cell) else np.nan).astype(object)
            schema[col] = "categorical"
    return frame, schema


def _validate_target(frame: pd.DataFrame, schema: dict[str, str], target: str, problem: str) -> None:
    if problem not in PROBLEMS:
        raise ValueError("problem must be classification or regression")
    if target not in frame.columns:
        raise ValueError("target column not found")
    if len(frame.columns) < 2:
        raise ValueError("dataset requires at least one feature besides target")
    y = frame[target]
    if y.isna().any():
        raise ValueError("target values cannot be missing")
    if problem == "regression":
        if schema[target] != "numeric":
            raise ValueError("regression target must be numeric")
        if y.nunique() < 2:
            raise ValueError("regression target must vary")
    elif not 2 <= y.nunique() <= MAX_TARGET_CLASSES:
        raise ValueError(f"classification target requires 2–{MAX_TARGET_CLASSES} distinct labels")
    elif schema[target] == "numeric":
        if not np.equal(np.mod(y.to_numpy(), 1), 0).all():
            raise ValueError("classification numeric labels must be integers; use regression for a continuous target")
        frame[target] = y.astype(np.int64)


def _number(value: Any) -> float | int | None:
    if pd.isna(value):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _category_distribution(series: pd.Series, limit: int = 20) -> dict[str, Any]:
    counts = series.dropna().value_counts(sort=True)
    top = [
        {"value": str(label)[:256], "count": int(n), "proportion": round(float(n / len(series)), 8)}
        for label, n in counts.iloc[:limit].items()
    ]
    return {"categories": top, "other_count": int(counts.iloc[limit:].sum()), "distinct": int(len(counts))}


def _numeric_distribution(series: pd.Series) -> dict[str, Any]:
    x = series.dropna().astype(float).to_numpy()
    if not len(x):
        return {"min": None, "max": None, "mean": None, "std": None, "quantiles": {}, "histogram": []}
    quantiles = np.quantile(x, [0, 0.25, 0.5, 0.75, 1])
    if float(x.min()) == float(x.max()):
        histogram = [{"lower": float(x.min()), "upper": float(x.max()), "count": int(len(x))}]
    else:
        counts, edges = np.histogram(x, bins=10)
        histogram = [
            {"lower": float(edges[i]), "upper": float(edges[i + 1]), "count": int(n)} for i, n in enumerate(counts)
        ]
    return {
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=0)),
        "quantiles": {key: float(value) for key, value in zip(("p0", "p25", "p50", "p75", "p100"), quantiles)},
        "histogram": histogram,
    }


def _leakage_checks(frame: pd.DataFrame, schema: dict[str, str], target: str) -> list[dict[str, Any]]:
    y = frame[target]
    findings = []
    for col in frame.columns:
        if col == target:
            continue
        feature = frame[col]
        paired = feature.notna() & y.notna()
        if int(paired.sum()) < 5 or feature.nunique() < 2:
            continue
        if feature[paired].astype(str).equals(y[paired].astype(str)):
            findings.append(
                {"column": col, "reason": "Feature exactly matches target on observed rows; possible leakage"}
            )
        elif schema[col] == schema[target] == "numeric":
            corr = feature[paired].corr(y[paired])
            if math.isfinite(corr) and abs(corr) >= 0.995:
                findings.append(
                    {
                        "column": col,
                        "reason": "Near-perfect target correlation; review possible leakage",
                        "correlation": float(corr),
                    }
                )
        if col.casefold() in {"target", "label", "outcome", "result", "actual_outcome"}:
            findings.append(
                {"column": col, "reason": "Feature name suggests possible outcome leakage; review provenance"}
            )
    return findings


def _statistics(frame: pd.DataFrame, schema: dict[str, str], target: str, problem: str) -> dict[str, Any]:
    cols: dict[str, Any] = {}
    warnings: list[dict[str, Any]] = []
    missing_total = int(frame.isna().sum().sum())
    duplicates = int(frame.duplicated().sum())
    if missing_total:
        warnings.append(
            {
                "code": "MISSING_VALUES",
                "message": f"{missing_total} missing feature cells; fit imputers on training data only",
            }
        )
    if duplicates:
        warnings.append(
            {
                "code": "DUPLICATE_ROWS",
                "message": f"{duplicates} duplicate rows; consider group-aware splitting to prevent leakage",
            }
        )
    for col in frame.columns:
        s = frame[col]
        stats = {
            "type": schema[col],
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 6),
            "distinct": int(s.nunique()),
        }
        stats.update(_numeric_distribution(s) if schema[col] == "numeric" else _category_distribution(s))
        cols[col] = stats
        if col != target and s.nunique() <= 1:
            warnings.append(
                {"code": "LOW_VARIANCE", "column": col, "message": f"{col} has at most one distinct observed value"}
            )
        if col != target and schema[col] == "categorical":
            if s.nunique() > 100:
                warnings.append(
                    {
                        "code": "HIGH_CARDINALITY",
                        "column": col,
                        "message": f"{col} has many categories; consider cardinality-aware preprocessing",
                    }
                )
            observed = s.dropna()
            numeric_fraction = pd.to_numeric(observed, errors="coerce").notna().mean() if len(observed) else 0.0
            if 0.5 <= numeric_fraction < 1:
                warnings.append(
                    {
                        "code": "MIXED_VALUE_TYPES",
                        "column": col,
                        "message": f"{col} mixes numeric-like and text values; inspect data types",
                    }
                )
    target_dist = (
        _category_distribution(frame[target], MAX_TARGET_CLASSES)
        if problem == "classification"
        else _numeric_distribution(frame[target])
    )
    if problem == "classification":
        counts = frame[target].value_counts()
        if int(counts.min()) < 10:
            warnings.append(
                {
                    "code": "RARE_CLASS",
                    "message": "Some classes have fewer than ten observations; held-out evaluation may be unreliable",
                }
            )
        if counts.min() / counts.max() < 0.25:
            warnings.append(
                {
                    "code": "CLASS_IMBALANCE",
                    "message": "Target classes are imbalanced; use per-class metrics and appropriate stratification",
                }
            )
    leakage = _leakage_checks(frame, schema, target)
    if leakage:
        warnings.append(
            {
                "code": "LEAKAGE_REVIEW",
                "message": "Potential target leakage requires manual review; correlation is evidence, not proof",
            }
        )
    numeric = [col for col in frame.columns if schema[col] == "numeric"][:12]
    corr = frame[numeric].corr() if numeric else pd.DataFrame()
    correlations = {a: {b: _number(corr.loc[a, b]) for b in numeric} for a in numeric}
    return {
        "status": "warning" if warnings else "valid",
        "valid": True,
        "rows": len(frame),
        "column_count": len(frame.columns),
        "missing_values": missing_total,
        "missing_cells": missing_total,
        "duplicate_rows": duplicates,
        "non_finite_values": 0,
        "columns": cols,
        "column_statistics": cols,
        "target_distribution": target_dist,
        "correlations": correlations,
        "correlations_truncated": sum(v == "numeric" for v in schema.values()) > len(numeric),
        "leakage_warnings": leakage,
        "warnings": warnings,
    }


def _version_comparison(prior: dict[str, Any], schema: dict[str, str], stats: dict[str, Any]) -> dict[str, Any]:
    """Compare observed schema/ranges/categories against the immediate parent.

    Changes produce review warnings rather than silently modifying or rejecting
    a potentially valid independent version. Deployment compatibility remains a
    separate mandatory check.
    """
    old_schema = prior["schema"]
    old_cols = prior["validation"]["column_statistics"]
    new_cols = stats["column_statistics"]
    added = sorted(set(schema) - set(old_schema))
    removed = sorted(set(old_schema) - set(schema))
    changed = sorted(c for c in schema.keys() & old_schema.keys() if schema[c] != old_schema[c])
    ranges: list[dict[str, Any]] = []
    categories: list[dict[str, Any]] = []
    for col in schema.keys() & old_schema.keys():
        if schema[col] == old_schema[col] == "numeric":
            before, after = old_cols[col], new_cols[col]
            if None not in (before["min"], before["max"], after["min"], after["max"]):
                if after["min"] < before["min"] or after["max"] > before["max"]:
                    ranges.append(
                        {
                            "column": col,
                            "previous": [before["min"], before["max"]],
                            "current": [after["min"], after["max"]],
                        }
                    )
        elif schema[col] == old_schema[col] == "categorical":
            before, after = old_cols[col], new_cols[col]
            # A comparison is exact only if all old categories were retained in
            # the bounded statistical report. Truncated lists are not grounds
            # for flagging a legitimate category as unexpected.
            if before["other_count"] == 0:
                unseen = sorted({v["value"] for v in after["categories"]} - {v["value"] for v in before["categories"]})
                if unseen:
                    categories.append(
                        {"column": col, "new_categories": unseen, "current_report_truncated": after["other_count"] > 0}
                    )
    if added or removed or changed:
        stats["warnings"].append(
            {"code": "SCHEMA_CHANGED", "message": "Schema differs from the parent version; review compatibility"}
        )
    if ranges:
        stats["warnings"].append(
            {
                "code": "NUMERICAL_RANGE_CHANGED",
                "message": "Some feature ranges extend past the parent version's observed limits",
            }
        )
    if categories:
        stats["warnings"].append(
            {"code": "NEW_CATEGORIES", "message": "New categories observed compared with the parent version"}
        )
    stats["status"] = "warning" if stats["warnings"] else "valid"
    return {
        "parent_version": prior["id"],
        "columns_added": added,
        "columns_removed": removed,
        "type_changes": changed,
        "range_changes": ranges,
        "new_categories": categories,
    }


def _safe_artifact(store: Any, checksum: str, format: str) -> tuple[Path, str]:
    if len(checksum) != 64 or any(c not in "0123456789abcdef" for c in checksum) or format not in FORMATS:
        raise ValueError("invalid artifact identity")
    rel = f"datasets/{checksum}.{format}"
    root = Path(store.root).resolve()
    artifact = root / rel
    # Deny symlink or path redirection even if corrupted records are passed in.
    if artifact.resolve() != artifact:
        raise ValueError("dataset artifact path is unsafe")
    return artifact, rel


def _read_checked(artifact: Path, checksum: str) -> bytes:
    if not artifact.is_file():
        raise ValueError("dataset artifact is missing")
    size = artifact.stat().st_size
    if size <= 0 or size > MAX_UPLOAD_BYTES:
        raise ValueError("dataset artifact size is invalid")
    with artifact.open("rb") as f:
        data = f.read(MAX_UPLOAD_BYTES + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("dataset artifact integrity check failed")
    return data


def _publish_artifact(artifact: Path, content: bytes, checksum: str) -> None:
    artifact.parent.mkdir(parents=True, exist_ok=True)
    if artifact.exists():
        _read_checked(artifact, checksum)
        return
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=artifact.parent, prefix=".staging-", delete=False) as tmp:
            temp_path = tmp.name
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        # All concurrent publishers of the same filename must have the same
        # SHA-256 digest, so replace is idempotent and cannot mix partial data.
        os.replace(temp_path, artifact)
        temp_path = None
    finally:
        if temp_path is not None:
            Path(temp_path).unlink(missing_ok=True)


def ingest(
    store: Any,
    content: bytes,
    name: str,
    target: str,
    problem: str,
    actor: str,
    dataset_id: str | None = None,
    source: str = "upload",
    license: str = "user provided",
    format: str = "csv",
) -> dict[str, Any]:
    name = _label(name, "dataset name")
    target = _label(target, "target column")
    source = _label(source, "source", 512)
    license = _label(license, "license", 512)
    if problem not in PROBLEMS:
        raise ValueError("problem must be classification or regression")
    frame, schema = _decode(content, format)
    _validate_target(frame, schema, target, problem)
    checksum = hashlib.sha256(content).hexdigest()
    stats = _statistics(frame, schema, target, problem)
    artifact, rel = _safe_artifact(store, checksum, format)
    prior: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    deduped = False

    with store.transaction() as tx:
        all_versions = tx.list("datasets")
        if dataset_id is None:
            matching = [
                record
                for record in all_versions
                if record["name"] == name and record["problem"] == problem and record["target"] == target
            ]
            if matching:
                dataset_id = matching[0]["dataset_id"]
        else:
            matching = [record for record in all_versions if record["dataset_id"] == dataset_id]
            if not matching:
                raise KeyError("logical dataset not found")
            if any(record["problem"] != problem or record["target"] != target for record in matching):
                raise ValueError("new dataset versions must retain the logical dataset's problem and target")
            if any(record["name"] != name for record in matching):
                raise ValueError("new dataset versions must retain the logical dataset's name")
        if dataset_id is None:
            dataset_id = str(uuid.uuid4())
        for record in matching:
            if record["checksum"] == checksum and record["format"] == format:
                _read_checked(artifact, checksum)
                result = record
                deduped = True
                break
        if not deduped:
            prior = max(matching, key=lambda item: item["version"], default=None)
            if prior:
                stats["version_comparison"] = _version_comparison(prior, schema, stats)
            _publish_artifact(artifact, content, checksum)
            version_id = str(uuid.uuid4())
            result = {
                "id": version_id,
                "dataset_id": dataset_id,
                "name": name,
                "version": (prior["version"] + 1) if prior else 1,
                "parent_version": prior["id"] if prior else None,
                "checksum": checksum,
                "sha256": checksum,
                "path": rel,
                "format": format,
                "size_bytes": len(content),
                "rows": int(len(frame)),
                "columns": list(frame.columns),
                "column_count": len(frame.columns),
                "target": target,
                "schema": schema,
                "problem": problem,
                "provenance": source,
                "source": source,
                "license": license,
                "created_at": _timestamp(),
                "created_by": actor,
                "validation": stats,
                "preparation": {
                    "normalization": "UTF-8 scalar numeric/string, trimmed categories, canonical missing values"
                },
            }
            tx.put("datasets", version_id, result)
        assert result is not None
        tx.audit(
            actor,
            "dataset.deduplicated" if deduped else "dataset.version_created",
            result["id"],
            {"dataset_id": dataset_id, "version": result["version"], "checksum": checksum},
        )
    return result


def read_frame(store: Any, version_id: str) -> pd.DataFrame:
    record = store.get("datasets", version_id)
    if record is None:
        raise KeyError("dataset version not found")
    checksum, format = record["checksum"], record["format"]
    artifact, rel = _safe_artifact(store, checksum, format)
    if rel != record["path"]:
        raise ValueError("dataset artifact metadata path mismatch")
    content = _read_checked(artifact, checksum)
    if len(content) != record["size_bytes"]:
        raise ValueError("dataset artifact metadata size mismatch")
    frame, schema = _decode(content, format)
    _validate_target(frame, schema, record["target"], record["problem"])
    if list(frame.columns) != record["columns"] or len(frame) != record["rows"] or schema != record["schema"]:
        raise ValueError("dataset artifact metadata schema mismatch")
    return frame


def _preview_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return str(value)[:256]


def inspect(store: Any, version_id: str) -> dict[str, Any]:
    record = store.get("datasets", version_id)
    if record is None:
        raise KeyError("dataset version not found")
    frame = read_frame(store, version_id)
    preview = [
        {str(col): _preview_value(value) for col, value in zip(frame.columns, row)}
        for row in frame.head(PREVIEW_ROWS).itertuples(index=False, name=None)
    ]
    return {
        **record,
        "preview": preview,
        "preview_limit": PREVIEW_ROWS,
        "statistics": record["validation"],
        "integrity_verified": True,
    }


def synthetic(store: Any, problem: str, actor: str, seed: int = 42, rows: int = 1500) -> dict[str, Any]:
    if problem not in PROBLEMS:
        raise ValueError("problem must be classification or regression")
    if isinstance(rows, bool) or not isinstance(rows, int) or not 40 <= rows <= 20_000:
        raise ValueError("synthetic dataset requires 40–20,000 rows")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in 0–4294967295")
    rng = np.random.default_rng(seed)
    if problem == "classification":
        amount = np.round(rng.lognormal(mean=4.7, sigma=0.8, size=rows), 2)
        frequency = rng.poisson(3, rows)
        region = rng.choice(["north", "south", "east", "west"], rows)
        merchant_risk = np.round(rng.beta(2, 5, rows), 4)
        device_age = rng.integers(1, 730, rows)
        score = 2.5 * (
            -2.6
            + 0.009 * amount
            + 0.38 * frequency
            + 2.7 * merchant_risk
            - 0.006 * device_age
            + 0.4 * (region == "east")
        )
        # Non-deterministic outcomes conditional on observable features are
        # generated with a fixed RNG seed for reproducible, nontrivial learning.
        y = (rng.random(rows) < (1 / (1 + np.exp(-np.clip(score, -30, 30))))).astype(int)
        if len(np.unique(y)) != 2:
            raise ValueError("selected synthetic configuration produced only one class")
        frame = pd.DataFrame(
            {
                "amount": amount,
                "frequency": frequency,
                "region": region,
                "merchant_risk": merchant_risk,
                "device_age_days": device_age,
                "risk": y,
            }
        )
        name, target = "Synthetic transaction risk", "risk"
    else:
        date_index = np.arange(rows)
        weekday = date_index % 7
        price = np.round(rng.uniform(8, 18, rows), 2)
        promotion = rng.integers(0, 2, rows)
        demand = np.round(
            np.maximum(
                0,
                135
                - 4.0 * price
                + 24 * promotion
                + 18 * np.sin(weekday * 2 * np.pi / 7)
                + 0.015 * date_index
                + rng.normal(0, 5, rows),
            ),
            2,
        )
        frame = pd.DataFrame(
            {"date_index": date_index, "price": price, "promotion": promotion, "weekday": weekday, "demand": demand}
        )
        name, target = "Synthetic demand", "demand"
    source = f"ModelOps Studio synthetic example; seed={seed}; rows={rows}; not real-world transaction or demand data"
    return ingest(
        store,
        frame.to_csv(index=False, lineterminator="\n").encode("utf-8"),
        name,
        target,
        problem,
        actor,
        source=source,
        license="Synthetic generated data (CC0-1.0)",
        format="csv",
    )
