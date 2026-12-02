"""Launch the self-contained Windows CPU edition from an extracted directory."""
import hashlib
import json
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT)
    os.environ['MPLBACKEND'] = 'Agg'
    from part2_anomalydino import backend
    manifest = json.loads((ROOT / 'upstream.json').read_text('utf-8'))

    def verify_snapshot(path, expected):
        meta = manifest[path.name]
        if meta['commit'] != expected:
            raise RuntimeError('Incorrect upstream revision: ' + path.name)
        files = {p.relative_to(path).as_posix() for p in path.rglob('*.py')}
        if files != set(meta['hashes']):
            raise RuntimeError('Unexpected upstream Python files: ' + path.name)
        for name, digest in meta['hashes'].items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Unexpected upstream source: ' + name)
        return expected

    # Archives contain official Git blobs, not private .git directories.
    backend.commit = verify_snapshot
    from anomaly_demo.app import main as serve
    args = sys.argv[1:]
    sys.argv[1:] = ['--weights', 'weights/dinov2_vits14_pretrain.pth', '--port', '0'] + args
    serve()


if __name__ == '__main__':
    main()
