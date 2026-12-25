"""Image metrics on PIL images. All of them are "lower is closer"."""

import numpy as np
import torch


def _region_mse(a, b, weights):
    a = np.asarray(a, dtype=np.float32) / 255.0
    b = np.asarray(b, dtype=np.float32) / 255.0
    weights = weights.astype(np.float32)[..., None]
    return float(((a - b) ** 2 * weights).sum() / max(weights.sum() * 3, 1.0))


def masked_mse(reference, output, mask):
    """MSE inside the mask.

    On Tiny-ImageNet the reference is the true image, so this is reconstruction
    error. On SynthScars the reference is the image that contains the artifact, so
    it is the *deviation from the original*, not a measure of artifact removal.
    """
    return _region_mse(reference, output, mask)


def background_mse(reference, output, mask):
    """MSE outside the mask. Use the raw output: compositing makes it zero."""
    return _region_mse(reference, output, 1 - mask)


class DreamSim:
    """Full-image DreamSim distance."""

    def __init__(self, device):
        from dreamsim import dreamsim

        self.device = device
        self.model, self.preprocess = dreamsim(pretrained=True, device=device)
        self.model.eval()

    @torch.no_grad()
    def __call__(self, reference, output):
        a = self.preprocess(reference).to(self.device)
        b = self.preprocess(output).to(self.device)
        return float(self.model(a, b).item())
