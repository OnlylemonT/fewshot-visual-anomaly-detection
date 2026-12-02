"""Start the loopback-only VisA inspection demo with python -m anomaly_demo.app."""
import argparse
import json
import logging
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, UnidentifiedImageError
from part1_baseline.config import CATEGORIES
from .engine import Inspector

SAMPLES = json.loads(Path(__file__).with_name('examples.json').read_text('utf-8'))
MAX_BYTES = 16 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, body, mime):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/':
            self.send_body(200, Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/examples.json':
            self.send_body(200, json.dumps(SAMPLES).encode(), 'application/json')
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path != '/inspect':
            return self.send_error(404)
        origin = self.headers.get('Origin')
        if origin and origin != f'http://127.0.0.1:{self.server.server_port}':
            return self.send_error(403)
        args = parse_qs(url.query)
        category = args.get('category', [''])[0]
        sample = args.get('sample', [None])[0]
        try:
            if category not in CATEGORIES:
                raise ValueError('Select a valid product category.')
            with self.server.inference_lock:
                engine = self.server.engine
                if sample is not None:
                    if sample not in SAMPLES[category]:
                        raise ValueError('Unknown example.')
                    result = engine.inspect(engine.data / category / 'test' / sample, category)
                else:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= MAX_BYTES:
                        raise ValueError('Select a JPEG or PNG under 16 MiB.')
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder) / 'input'
                        path.write_bytes(self.rfile.read(length))
                        result = engine.inspect(path, category)
            self.send_body(200, json.dumps(result).encode(), 'application/json')
        except (ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            self.send_body(400, json.dumps({'error': str(exc)}).encode(), 'application/json')
        except Exception:
            logging.exception('Inference failed')
            self.send_body(500, b'{"error":"Inference failed. Check the server log and local data."}', 'application/json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/VisA_pytorch/1cls'))
    parser.add_argument('--references', type=Path, default=Path('results_part1/references.json'))
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('results_demo/demo_cache'))
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    engine = Inspector(args.data, args.references, args.weights, args.cache)
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.engine = engine
        server.inference_lock = threading.Lock()
        address = f'http://127.0.0.1:{server.server_port}/'
        print(address, flush=True)
        if args.open:
            webbrowser.open(address)
        server.serve_forever()


if __name__ == '__main__':
    main()
