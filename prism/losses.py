"""Training losses, computed only where the training mask is set."""

from pathlib import Path

import lpips
import torch
import torch.nn.functional as F


def load_lpips(spatial):
    """Frozen AlexNet LPIPS.

    The lpips package ships its weights in a legacy format that recent PyTorch
    versions reject by default, so they are loaded explicitly from the package.
    """
    model = lpips.LPIPS(net="alex", spatial=spatial, pretrained=False, verbose=False)
    weights = Path(lpips.__file__).parent / "weights" / "v0.1" / "alex.pth"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False), strict=False)
    return model.requires_grad_(False).eval()


def masked_diffusion_loss(noise_pred, noise, latent_mask):
    """Noise-prediction MSE averaged over masked latent cells."""
    error = F.mse_loss(noise_pred.float(), noise.float(), reduction="none")
    return (error * latent_mask).sum() / (latent_mask.sum() * error.shape[1] + 1e-6)


def predict_x0(noisy_latents, noise_pred, alphas_cumprod):
    """Estimate the clean latents from the predicted noise."""
    sigma = (1 - alphas_cumprod).sqrt()
    return (noisy_latents - sigma * noise_pred.float()) / alphas_cumprod.sqrt().clamp(min=1e-6)


def masked_lpips(lpips_fn, prediction, target, latent_mask):
    """LPIPS weighted by the training mask.

    With ``lpips.LPIPS(spatial=True)`` this averages a per-pixel distance map over
    the mask. With ``spatial=False`` LPIPS returns one value per image, so the term
    is divided by the mask area and contributes very little to the gradient. The
    released configs use ``spatial=False`` because the original runs did.
    """
    distance = lpips_fn(prediction, target)
    pixel_mask = F.interpolate(latent_mask, size=prediction.shape[-2:], mode="nearest")
    weights = F.interpolate(pixel_mask, size=distance.shape[-2:], mode="nearest")
    return (distance * weights).sum() / (pixel_mask.sum() + 1e-6)
