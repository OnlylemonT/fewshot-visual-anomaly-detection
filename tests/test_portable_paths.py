import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from part2_anomalydino.protocol import feature_cache_from_manifest


class PortablePathTests(unittest.TestCase):
    def test_cli_defaults_and_explicit_overrides(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--weights")
        parser.add_argument("--cache-dir")
        parsed = []
        runner = ModuleType("part2_anomalydino.runner")
        runner.main = lambda: parsed.append(parser.parse_args())
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, {"FEWSHOT_RUNTIME_ROOT": temp}), patch.dict(sys.modules, {runner.__name__: runner}):
                for argv in (["part2"], ["part2", "--weights", "custom.pth", "--cache-dir", "custom-cache"]):
                    with patch.object(sys, "argv", argv):
                        runpy.run_module("part2_anomalydino", run_name="__main__")
            self.assertEqual(Path(parsed[0].weights), Path(temp) / "wheels/dinov2_vits14_pretrain.pth")
            self.assertEqual(Path(parsed[0].cache_dir), Path(temp) / "part2_feature_cache")
            self.assertEqual((parsed[1].weights, parsed[1].cache_dir), ("custom.pth", "custom-cache"))

    def test_cache_matches_selected_run_on_shared_root(self):
        base = dict(official_commit="abc", dinov2_commit="def", weights_sha256="sha",
                    model="vit", resolution=448, resize="square", torch="2.7.1", dtype="float32",
                    normalization="imagenet", feature_layer="last", pca_seed="image")
        with tempfile.TemporaryDirectory() as temp:
            for device in ("cpu", "cuda:0"):
                identity = {**base, "device": device}
                digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
                folder = Path(temp) / digest
                manifest = {**identity, "run_id": "test", "command": {"cache_dir": temp}}
                with self.assertRaisesRegex(FileNotFoundError, "--feature-cache"):
                    feature_cache_from_manifest(manifest)
                folder.mkdir()
                (folder / "identity.json").write_text(json.dumps(identity), encoding="utf-8")
                self.assertEqual(feature_cache_from_manifest(manifest), folder)
            with self.assertRaisesRegex(ValueError, "--feature-cache"):
                feature_cache_from_manifest({"command": {}})
