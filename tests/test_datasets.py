"""Dataset ingress, immutable artifact integrity and fixture regression tests."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from modelops.datasets import ingest, inspect, read_frame, synthetic
from modelops.store import Store

CSV = b"amount,region,risk\n100,north,0\n250,east,1\n100,north,0\n,east,1\n"


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def ingest(self, data=CSV, **options):
        args = {"name": "Risk", "target": "risk", "problem": "classification", "actor": "tester"}
        args.update(options)
        return ingest(self.store, data, **args)

    def test_ingest_quality_and_persistence(self):
        version = self.ingest()
        self.assertEqual(version["rows"], 4)
        self.assertEqual(version["columns"], ["amount", "region", "risk"])
        self.assertEqual(version["schema"], {"amount": "numeric", "region": "categorical", "risk": "numeric"})
        self.assertEqual(version["validation"]["duplicate_rows"], 1)
        self.assertEqual(version["validation"]["missing_values"], 1)
        self.assertEqual(version["version"], 1)
        self.assertEqual(version["validation"]["status"], "warning")
        self.store = Store(Path(self.tmp.name))
        checked = inspect(self.store, version["id"])
        self.assertTrue(checked["integrity_verified"])
        self.assertIsNone(checked["preview"][3]["amount"])
        self.assertEqual(checked["preview"][1]["risk"], 1)
        json.dumps(checked, allow_nan=False)
        self.assertTrue(self.store.list("audit"))
        self.assertIn("target_distribution", checked["statistics"])

    def test_immutable_versions_and_content_dedupe(self):
        a = self.ingest()
        self.assertEqual(self.ingest()["id"], a["id"])
        b = self.ingest(b"amount,region,risk\n50,west,0\n250,south,1\n500,east,1\n", dataset_id=a["dataset_id"])
        self.assertEqual(b["version"], 2)
        self.assertEqual(b["parent_version"], a["id"])
        self.assertNotEqual(a["id"], b["id"])
        self.assertNotEqual(a["path"], b["path"])
        self.assertEqual(read_frame(self.store, a["id"]).shape, (4, 3))
        self.assertTrue(b["validation"]["version_comparison"]["new_categories"])
        same_bytes_different_group = self.ingest(name="Other risk")
        self.assertNotEqual(same_bytes_different_group["dataset_id"], a["dataset_id"])
        self.assertEqual(same_bytes_different_group["path"], a["path"])
        self.assertEqual(len(list((Path(self.store.root) / "datasets").glob("*.csv"))), 2)

    def test_concurrent_ingestion_deduplicates(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            versions = list(executor.map(lambda _: self.ingest(), range(8)))
        self.assertEqual(len({v["id"] for v in versions}), 1)
        self.assertEqual(len(self.store.list("datasets")), 1)

    def test_duplicate_missing_and_invalid_target_rejected(self):
        invalid = [
            b"amount,amount,risk\n1,2,0\n3,4,1\n",
            b"amount\n1\n2\n",
            b"amount,risk\n1,0\n2,\n",
            b"amount,risk\n1,0\n2,0\n",
            b"amount,risk\n1,0.2\n2,1.9\n",
            b"amount,risk\n1,0\n2,1,3\n",
            b'amount,risk\n1,0\n"\n',
            b"amount,risk\n1,0\ninf,1\n",
            b"amount,risk\n1,0\n1e100,1\n",
            b"amount,risk\n",
            b"\xff\xfe",
            b"amount,risk\n1,0\n2,1\x00\n",
        ]
        for candidate in invalid:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                self.ingest(candidate)
        self.assertEqual(self.store.list("datasets"), [])

    def test_row_cell_byte_and_column_limits(self):
        with patch("modelops.datasets.MAX_ROWS", 3), self.assertRaises(ValueError):
            self.ingest()
        with patch("modelops.datasets.MAX_CELLS", 5), self.assertRaises(ValueError):
            self.ingest()
        with patch("modelops.datasets.MAX_UPLOAD_BYTES", 16), self.assertRaises(ValueError):
            self.ingest()
        with patch("modelops.datasets.MAX_COLUMNS", 2), self.assertRaises(ValueError):
            self.ingest()

    def test_parquet_ingestion(self):
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("PyArrow optional dependency not installed")
        output = io.BytesIO()
        pd.DataFrame({"amount": [1.2, 5.6], "risk": [0, 1]}).to_parquet(output, index=False)
        version = self.ingest(output.getvalue(), format="parquet")
        self.assertEqual(version["format"], "parquet")
        self.assertEqual(read_frame(self.store, version["id"]).shape, (2, 2))
        with self.assertRaises(ValueError):
            self.ingest(b"not parquet", format="parquet")

    def test_integrity_missing_and_corrupted_artifacts(self):
        version = self.ingest()
        path = Path(self.store.root) / version["path"]
        path.write_bytes(CSV.replace(b"100", b"101"))
        with self.assertRaisesRegex(ValueError, "integrity"):
            read_frame(self.store, version["id"])
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.ingest()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            inspect(self.store, version["id"])
        with self.assertRaises(KeyError):
            read_frame(self.store, "not-there")

    def test_unsafe_metadata_rejected(self):
        version = self.ingest()
        version["path"] = "../../outside.csv"
        self.store.put("datasets", version["id"], version)
        with self.assertRaisesRegex(ValueError, "path"):
            read_frame(self.store, version["id"])

    def test_synthetic_classification_reproducibility_and_imbalance(self):
        v1 = synthetic(self.store, "classification", "tester", seed=42, rows=1500)
        v2 = synthetic(self.store, "classification", "tester", seed=42, rows=1500)
        self.assertEqual(v1["id"], v2["id"])
        frame = read_frame(self.store, v1["id"])
        self.assertSetEqual(set(frame["risk"]), {0, 1})
        self.assertLess(frame["risk"].mean(), 0.35)
        self.assertGreater(frame["risk"].mean(), 0.10)
        self.assertIn("not real-world", v1["provenance"])

    def test_synthetic_regression_chronology(self):
        version = synthetic(self.store, "regression", "tester", seed=42, rows=100)
        frame = read_frame(self.store, version["id"])
        self.assertTrue(frame["date_index"].is_monotonic_increasing)
        self.assertEqual(version["target"], "demand")
        self.assertEqual(version["problem"], "regression")
        self.assertGreater(frame["demand"].std(), 0)

    def test_leakage_warning(self):
        v = self.ingest(b"amount,risk\n0,0\n1,1\n0,0\n1,1\n0,0\n1,1\n")
        self.assertTrue(v["validation"]["leakage_warnings"])
        self.assertIn("LEAKAGE_REVIEW", [w["code"] for w in v["validation"]["warnings"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
