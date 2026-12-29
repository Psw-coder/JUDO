import io
import os
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

ROOT = Path(os.getenv("JUDO_DATA", "/data/disk1/projects/datasets"))
SIZE = 448
GRID = 16


@lru_cache(None)
def archive(name):
    return zipfile.ZipFile(ROOT / 'Real-IAD' / (name + '.zip'))


def read(path):
    if path.startswith('REALIAD/'):
        _, category, rest = path.split('/', 2)
        return archive(category).read(category + '/' + rest)
    return (ROOT / 'MMAD' / path.removeprefix('mmad/')).read_bytes()


def picture(path):
    return Image.open(io.BytesIO(read(path))).convert('RGB').resize((SIZE, SIZE), Image.Resampling.BICUBIC)


def target(mask):
    if mask is None:
        return np.zeros(GRID**2, dtype=np.float32)
    if isinstance(mask, str):
        mask = Image.open(io.BytesIO(read(mask)))
    # Red foreground in DS-MVTec and low-valued LOCO labels are both valid.
    active = np.asarray(mask.convert('RGB')).any(axis=2)
    resized = Image.fromarray(active.astype('uint8') * 255).resize((SIZE, SIZE), Image.Resampling.BOX)
    pooled = np.asarray(resized).reshape(GRID, SIZE//GRID, GRID, SIZE//GRID).max(axis=(1, 3))
    return (pooled > 0).astype(np.float32).flatten()


def intervention(image, rng, hard=False):
    mask = Image.new('L', image.size)
    draw = ImageDraw.Draw(mask)
    x, y = (rng.randint(65, SIZE - 65) for _ in range(2))
    if rng.random() < .5:
        length = 18 if hard else 36
        width = rng.randint(4, 12)
        draw.line((x-length, y-length//2 if hard else y-28, x+length, y+length//2 if hard else y+28),
                  fill=255, width=max(2, width//3) if hard else width)
    else:
        rx, ry = (11, 7) if hard else (22, 15)
        draw.ellipse((x-rx, y-ry, x+rx, y+ry), fill=255)
    color = 15 if np.asarray(image)[np.asarray(mask) > 0].mean() > 127 else 240
    defect = image.copy()
    defect.paste((color,)*3, mask=mask)
    if hard:
        defect = Image.blend(image, defect, .25)
    # Same geometry and intervention in both lighting conditions.
    return [ImageEnhance.Brightness(im).enhance(b)
            for b in (rng.uniform(.75, .95), rng.uniform(1.05, 1.25))
            for im in (image, defect)], target(mask)
