"""Single-image inference using the frozen project pipeline."""
import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib import colormaps

from part1_baseline.config import CATEGORIES
from part1_baseline.dataset import list_sorted_files
from part2_anomalydino.backend import DinoBackend, sha256
from part2_anomalydino.protocol import load_references
from part3_selective.core import calibration, online_review

WEIGHTS_HASH = 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
REFERENCE_HASH = '5918de6acb0f0d4849512ce2ce4e0ab46abf72e89804cdbf75321ab377563d53'


def png_url(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


class Inspector:
    def __init__(self, data, references, weights, cache):
        self.data = Path(data)
        if sha256(references) != REFERENCE_HASH or sha256(weights) != WEIGHTS_HASH:
            raise ValueError('Reference manifest or DINOv2 weights differ from the frozen experiment.')
        self.refs = load_references(references, data)
        self.backend = DinoBackend(weights, cache, 'cpu')

    @lru_cache(maxsize=2)
    def prepare(self, category):
        if category not in CATEGORIES:
            raise ValueError('Choose one of the six VisA classes.')
        train = self.data / category / 'train' / 'good'
        index, _ = self.backend.index([train / n for n in self.refs[category]['shot4_seed0']])
        scores = [self.backend.score(self.backend.get(train / n), index)[0]
                  for n in list_sorted_files(str(train))[:20]]
        return index, calibration(scores)

    def inspect(self, path, category):
        with Image.open(path) as src:
            if src.format not in ('JPEG', 'PNG') or src.width * src.height > 20000000:
                raise ValueError('Use a JPEG or PNG of at most 20 megapixels.')
            image = src.convert('RGB').resize((448, 448), Image.Resampling.BICUBIC)
        index, stats = self.prepare(category)
        score, _, heat, _ = self.backend.score(self.backend.get(path), index)
        low, high = float(heat.min()), float(heat.max())
        norm = np.clip((heat - low) / max(high - low, 1e-12), 0, 1)
        colors = Image.fromarray(colormaps['inferno'](norm, bytes=True)[:, :, :3])
        return dict(category=category, shot=4, seed=0, device='CPU', score=score,
                    threshold=stats['threshold'], decision='NG' if score > stats['threshold'] else 'OK',
                    review=bool(online_review([score], stats)[0]), review_enabled=stats['online_enabled'],
                    map_min=low, map_max=high, image=png_url(image), heatmap=png_url(colors),
                    overlay=png_url(Image.blend(image, colors, .45)))
