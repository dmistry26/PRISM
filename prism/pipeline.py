"""Mask-guided repair with the untuned backbone or a fine-tuned UNet."""

from dataclasses import dataclass

import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline, UNet2DConditionModel
from PIL import Image

from .config import BASE_MODEL, TRAIN_PROMPT


@dataclass
class Repair:
    raw: Image.Image        # direct model output
    composite: Image.Image  # output inside the mask, original pixels everywhere else


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def composite(output, original, mask):
    """Keep ``output`` inside the mask and ``original`` outside it."""
    inside = mask.astype(bool)[..., None]
    return Image.fromarray(np.where(inside, np.asarray(output), np.asarray(original)))


class Inpainter:
    """Stable Diffusion Inpainting, optionally with a fine-tuned UNet checkpoint."""

    def __init__(self, checkpoint=None, base_model=BASE_MODEL, device=None, size=256):
        self.device = device or default_device()
        self.size = size
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        overrides = {}
        if checkpoint is not None:
            overrides["unet"] = UNet2DConditionModel.from_pretrained(checkpoint, torch_dtype=dtype)
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            base_model, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False,
            **overrides,
        )
        self.pipe.scheduler = DDIMScheduler.from_pretrained(base_model, subfolder="scheduler")
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.to(self.device)

    def __call__(self, image, mask, seed=42, prompt=TRAIN_PROMPT, steps=75, guidance=10.0):
        """Repair ``image`` where ``mask`` is 1. Both must already be ``size`` x ``size``."""
        generator = torch.Generator(self.device).manual_seed(seed)
        output = self.pipe(
            prompt=prompt, image=image, mask_image=Image.fromarray(mask.astype(np.uint8) * 255),
            height=self.size, width=self.size, strength=1.0, num_inference_steps=steps,
            guidance_scale=guidance, generator=generator,
        ).images[0].resize((self.size, self.size), Image.LANCZOS)
        return Repair(raw=output, composite=composite(output, image, mask))
