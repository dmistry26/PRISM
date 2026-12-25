import numpy as np
import pytest

from prism.masks import SAMPLERS, polygons_to_mask, sample_eval_mask, sample_training_mask


@pytest.fixture
def artifact():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[90:170, 100:190] = 1
    return mask


@pytest.mark.parametrize("name", ["ellipse", "polygon", "brushstroke"])
def test_shape_masks_never_touch_the_artifact(name, artifact):
    rng = np.random.RandomState(0)
    for _ in range(50):
        mask = SAMPLERS[name](artifact, rng)
        assert mask.any()
        assert not (mask & artifact).any()


@pytest.mark.parametrize("name, block, min_clean", [("patch", 16, 0.9), ("coarse_grid", None, 0.85)])
def test_grid_masks_stay_mostly_clean(name, block, min_clean, artifact):
    rng = np.random.RandomState(0)
    for _ in range(50):
        mask = SAMPLERS[name](artifact, rng)
        overlap = (mask & artifact).sum() / max(mask.sum(), 1)
        assert overlap <= 1 - min_clean


def test_training_mask_is_reproducible_and_never_empty(artifact):
    probs = {"ellipse": 0.7, "patch": 0.3}
    first = [sample_training_mask(artifact, probs, np.random.RandomState(s)) for s in range(30)]
    second = [sample_training_mask(artifact, probs, np.random.RandomState(s)) for s in range(30)]
    assert all(m.any() for m in first)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_eval_masks_are_binary():
    rng = np.random.RandomState(0)
    for _ in range(30):
        mask = sample_eval_mask(256, rng)
        assert mask.any() and set(np.unique(mask)) <= {0, 1}


def test_polygons_are_rescaled_and_short_ones_skipped():
    refs = [{"segmentation": [[0, 0, 512, 0, 512, 512, 0, 512], [1, 1, 2, 2]]}]
    mask = polygons_to_mask(refs, width=1024, height=1024, size=256)
    assert mask[:128, :128].all()
    assert not mask[130:, 130:].any()
