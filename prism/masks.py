"""Training-mask samplers.

Every sampler takes a binary artifact mask (1 = artifact) and returns a binary
training mask (1 = hide this pixel and reconstruct it) placed on clean pixels.
Pass an all-zero artifact mask to sample anywhere in the image.
"""

import cv2
import numpy as np


def polygons_to_mask(refs, width, height, size):
    """Rasterize SynthScars polygon annotations into a ``size`` x ``size`` binary mask."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for ref in refs:
        for polygon in ref.get("segmentation", []):
            if len(polygon) < 6:  # fewer than three points
                continue
            points = np.array(polygon, dtype=np.float32).reshape(-1, 2)
            points[:, 0] *= size / width
            points[:, 1] *= size / height
            cv2.fillPoly(mask, [points.astype(np.int32)], 1)
    return mask


def sample_patch_mask(artifact, rng=np.random, block=16, ratio=0.25, min_clean=0.9):
    """Scattered ``block`` x ``block`` patches, used only where at least 90% of the patch is clean."""
    height, width = artifact.shape
    clean = 1 - artifact
    mask = np.zeros_like(artifact)
    for y in range(0, height - block + 1, block):
        for x in range(0, width - block + 1, block):
            if clean[y:y + block, x:x + block].mean() < min_clean:
                continue
            if rng.random() < ratio:
                mask[y:y + block, x:x + block] = 1
    return mask


def sample_ellipse_mask(artifact, rng=np.random, min_axis=20):
    """One random ellipse clipped to the clean region.

    Its size and connectedness mimic the artifact masks used at inference.
    """
    height, width = artifact.shape
    cx = rng.randint(width // 4, 3 * width // 4)
    cy = rng.randint(height // 4, 3 * height // 4)
    ax = rng.randint(min_axis, max(min_axis + 1, width // 2))
    ay = rng.randint(min_axis, max(min_axis + 1, height // 2))
    angle = rng.randint(0, 180)
    mask = np.zeros_like(artifact)
    cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), int(angle), 0, 360, 1, -1)
    return _clip_to_clean(mask, artifact, rng)


def sample_polygon_mask(artifact, rng=np.random, vertices=8, jitter=0.3):
    """One irregular polygon with jittered vertices, clipped to the clean region."""
    height, width = artifact.shape
    cx = rng.randint(width // 4, 3 * width // 4)
    cy = rng.randint(height // 4, 3 * height // 4)
    radius = rng.randint(20, max(21, min(width, height) // 2))
    angles = np.linspace(0, 2 * np.pi, vertices, endpoint=False)
    angles += rng.uniform(0, 2 * np.pi / vertices, size=vertices)
    radii = radius * rng.uniform(1 - jitter, 1 + jitter, size=vertices)
    points = np.stack([
        np.clip((cx + radii * np.cos(angles)).astype(np.int32), 0, width - 1),
        np.clip((cy + radii * np.sin(angles)).astype(np.int32), 0, height - 1),
    ], axis=1)
    mask = np.zeros_like(artifact)
    cv2.fillPoly(mask, [points], 1)
    return _clip_to_clean(mask, artifact, rng)


def sample_brushstroke_mask(artifact, rng=np.random, steps=(20, 60), radius=(6, 24), turn=0.4):
    """A freehand stroke: a random walk with a round brush, clipped to the clean region."""
    height, width = artifact.shape
    x = float(rng.randint(width // 4, 3 * width // 4))
    y = float(rng.randint(height // 4, 3 * height // 4))
    angle = rng.uniform(0, 2 * np.pi)
    n_steps = rng.randint(steps[0], steps[1] + 1)
    step = max(height, width) / (n_steps * 0.8)
    mask = np.zeros_like(artifact)
    for _ in range(n_steps):
        r = int(rng.randint(radius[0], radius[1] + 1))
        center = (int(np.clip(x, 0, width - 1)), int(np.clip(y, 0, height - 1)))
        cv2.circle(mask, center, r, 1, -1)
        x += step * np.cos(angle)
        y += step * np.sin(angle)
        angle += rng.uniform(-turn, turn)
        if x < 0 or x >= width:  # bounce off the image border
            angle = np.pi - angle
            x = float(np.clip(x, 0, width - 1))
        if y < 0 or y >= height:
            angle = -angle
            y = float(np.clip(y, 0, height - 1))
    return _clip_to_clean(mask, artifact, rng)


def sample_coarse_grid_mask(artifact, rng=np.random, block=(32, 64), ratio=0.5, min_clean=0.85):
    """Large grid blocks at roughly 50% coverage."""
    height, width = artifact.shape
    clean = 1 - artifact
    size = rng.randint(block[0], block[1] + 1)
    y0, x0 = rng.randint(0, size), rng.randint(0, size)
    mask = np.zeros_like(artifact)
    for y in range(y0, height - size + 1, size):
        for x in range(x0, width - size + 1, size):
            if clean[y:y + size, x:x + size].mean() >= min_clean and rng.random() < ratio:
                mask[y:y + size, x:x + size] = 1
    return mask if mask.any() else sample_patch_mask(artifact, rng)


def _clip_to_clean(mask, artifact, rng):
    mask = mask * (1 - artifact)
    return mask if mask.any() else sample_patch_mask(artifact, rng)


SAMPLERS = {
    "patch": sample_patch_mask,
    "ellipse": sample_ellipse_mask,
    "polygon": sample_polygon_mask,
    "brushstroke": sample_brushstroke_mask,
    "coarse_grid": sample_coarse_grid_mask,
}


def sample_training_mask(artifact, mask_probs, rng=np.random):
    """Pick one sampler according to ``mask_probs`` and draw a non-empty mask."""
    draw, cumulative = rng.random(), 0.0
    mask = None
    for name, prob in mask_probs.items():
        cumulative += prob
        if draw < cumulative:
            mask = SAMPLERS[name](artifact, rng)
            break
    if mask is None:
        mask = sample_patch_mask(artifact, rng)
    if not mask.any():  # last resort: a small square in the middle of the image
        cy, cx = artifact.shape[0] // 2, artifact.shape[1] // 2
        mask[cy - 16:cy + 16, cx - 16:cx + 16] = 1
        mask = mask * (1 - artifact)
    return mask


def sample_eval_mask(size, rng=np.random):
    """Random polygon / brushstroke / coarse-grid mask for the Tiny-ImageNet benchmark."""
    empty = np.zeros((size, size), dtype=np.uint8)
    draw = rng.random()
    if draw < 0.33:
        return sample_polygon_mask(empty, rng)
    if draw < 0.67:
        return sample_brushstroke_mask(empty, rng, steps=(20, 50), radius=(8, 28))
    return sample_coarse_grid_mask(empty, rng)
