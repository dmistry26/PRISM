import numpy as np
import pytest
import torch
from PIL import Image

from prism.config import TrainConfig
from prism.losses import masked_diffusion_loss, masked_lpips, predict_x0
from prism.metrics import background_mse, masked_mse


def test_diffusion_loss_ignores_unmasked_latents():
    noise = torch.randn(2, 4, 32, 32)
    mask = torch.zeros(2, 1, 32, 32)
    mask[..., :16] = 1
    prediction = noise.clone()
    prediction[..., 16:] += 5  # wrong only outside the mask
    assert masked_diffusion_loss(prediction, noise, mask).item() == 0
    prediction = noise + 2
    assert masked_diffusion_loss(prediction, noise, mask).item() == pytest.approx(4, abs=1e-4)


def test_predict_x0_inverts_the_noising_step():
    clean, noise = torch.randn(3, 4, 8, 8), torch.randn(3, 4, 8, 8)
    alphas = torch.tensor([0.9, 0.5, 0.1]).view(-1, 1, 1, 1)
    noisy = alphas.sqrt() * clean + (1 - alphas).sqrt() * noise
    assert torch.allclose(predict_x0(noisy, noise, alphas), clean, atol=1e-5)


def test_spatial_lpips_averages_over_the_mask():
    mask = torch.zeros(1, 1, 4, 4)
    mask[..., :2] = 1
    image = torch.zeros(1, 3, 32, 32)
    distance = torch.ones(1, 1, 32, 32)
    distance[..., 16:] = 9
    assert masked_lpips(lambda a, b: distance, image, image, mask).item() == pytest.approx(1)


def test_region_metrics():
    original = Image.new("RGB", (8, 8), (0, 0, 0))
    pixels = np.zeros((8, 8, 3), dtype=np.uint8)
    pixels[:4] = 255
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[:4] = 1
    changed = Image.fromarray(pixels)
    assert masked_mse(original, changed, mask) == 1
    assert background_mse(original, changed, mask) == 0


@pytest.mark.parametrize("name", [
    "prism", "no_lpips", "artifact_agnostic", "two_mask",
    "morphology_polygon", "morphology_brushstroke", "morphology_coarse_grid",
])
def test_configs_load(name):
    assert TrainConfig.from_yaml(f"configs/{name}.yaml").name == name
