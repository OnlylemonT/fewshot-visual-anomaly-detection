"""Protect the exact manifest consumed by the packaged demo and frozen replay."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from part1_baseline.dataset import save_references


ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "config" / "references.json"
RELEASE_SHA256 = "5918de6acb0f0d4849512ce2ce4e0ab46abf72e89804cdbf75321ab377563d53"


class ReferenceManifestTests(unittest.TestCase):
    def test_part1_and_generator_match_released_manifest(self):
        published = CANONICAL.read_bytes()
        self.assertEqual(hashlib.sha256(published).hexdigest(), RELEASE_SHA256)
        manifest = json.loads(published)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for category, groups in manifest.items():
                train = root / category / "train" / "good"
                train.mkdir(parents=True)
                # Names preceding the first reference stand in for calibration images.
                for i in range(20):
                    (train / f"!{i:02}.JPG").touch()
                for name in {name for members in groups.values() for name in members}:
                    (train / name).touch()
            output = root / "references.json"
            save_references(manifest, output)
            self.assertEqual(output.read_bytes(), published)
            generated = root / "generated.json"
            command = [sys.executable, str(ROOT / "scripts" / "generate_references.py"),
                       "--data-root", str(root), "--output", str(generated)]
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(generated.read_bytes(), published)

            # An equivalent older JSON remains usable by experiments and is preserved.
            legacy = published + b"\r\n"
            generated.write_bytes(legacy)
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            self.assertIn("different JSON formatting", result.stdout)
            self.assertEqual(generated.read_bytes(), legacy)

            (root / "candle" / "train" / "good" / "0000-extra.JPG").touch()
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Local train/good filenames differ", result.stderr)
            self.assertEqual(generated.read_bytes(), legacy)
