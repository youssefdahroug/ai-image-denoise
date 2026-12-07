"""Load the Berkeley Segmentation Dataset (BSDS500) images for denoising."""
import glob
import os

import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "BSR", "BSDS500", "data", "images")


def list_split(split):
    files = sorted(glob.glob(os.path.join(ROOT, split, "*.jpg")))
    return files


def load_image(path):
    """Return float32 RGB image in [0, 1]."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return arr


def load_split(split, limit=None):
    files = list_split(split)
    if limit:
        files = files[:limit]
    return [load_image(f) for f in files]


def add_gaussian_noise(img, sigma, rng):
    """sigma is in 0-255 units, as in the denoising literature."""
    noisy = img + rng.normal(0.0, sigma / 255.0, img.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


def random_patches(images, patch=32, count=1, rng=None):
    """Cut `count` random patches, with random flips and rotations."""
    rng = rng or np.random.default_rng(0)
    out = []
    for _ in range(count):
        img = images[rng.integers(len(images))]
        h, w = img.shape[:2]
        y = rng.integers(0, h - patch + 1)
        x = rng.integers(0, w - patch + 1)
        p = img[y:y + patch, x:x + patch].copy()
        if rng.random() < 0.5:
            p = p[:, ::-1]
        if rng.random() < 0.5:
            p = p[::-1]
        k = rng.integers(4)
        if k:
            p = np.rot90(p, k)
        out.append(np.ascontiguousarray(p))
    return np.stack(out)


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        imgs = load_split(split)
        shapes = {im.shape for im in imgs}
        print(f"{split}: {len(imgs)} images, shapes {sorted(shapes)[:3]} ... "
              f"min {min(im.shape[0] for im in imgs)} rows")
