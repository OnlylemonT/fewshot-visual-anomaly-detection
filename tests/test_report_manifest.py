"""Verify report hashes across Git newline modes and detect incomplete manifests."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.check_repository import check_report_manifest
from scripts.report_checksums import HASH_CONVENTION, report_sha256


class ReportManifestTests(unittest.TestCase):
    def test_text_uses_lf_but_binary_preserves_crlf(self):
        with tempfile.TemporaryDirectory() as temp:
            for suffix in (".tex", ".csv", ".py", ".png", ".jpg", ".pdf"):
                with self.subTest(suffix=suffix):
                    path = Path(temp) / ("asset" + suffix)
                    path.write_bytes(b"x\r\ny\n")
                    expected = b"x\ny\n" if suffix in (".tex", ".csv", ".py") else b"x\r\ny\n"
                    self.assertEqual(report_sha256(path), hashlib.sha256(expected).hexdigest())

    def test_checks_hashes_and_tracked_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            figure = "figures/demo_review.png"
            table = "tables/metrics.tex"
            builder = "scripts/build_cvpr_report.py"
            inventory = [builder, "report/results_manifest.json", f"report/{figure}", f"report/{table}"]
            for name in inventory:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"data\r\n")
            hashes = {name: report_sha256(root / "report" / name) for name in (table, figure)}
            manifest = {
                "hash_convention": HASH_CONVENTION, "code_sha256": report_sha256(root / builder),
                "figures_and_tables": hashes,
            }
            manifest_path = root / "report/results_manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(check_report_manifest(root, inventory), [])
            (root / "report" / figure).write_bytes(b"replacement")
            (root / builder).write_text("changed", encoding="utf-8")
            del hashes[table]
            hashes["tables/removed.tex"] = "obsolete"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertCountEqual(check_report_manifest(root, inventory), [
                f"Report checksum mismatch: {figure}", f"Missing report checksum: {table}",
                "Report checksum has no tracked asset: tables/removed.tex",
                f"Report builder checksum mismatch: {builder}",
            ])
