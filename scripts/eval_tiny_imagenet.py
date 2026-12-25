"""Benchmark generic inpainting on Tiny-ImageNet, where the true pixels are known.

Real photos are masked at random and every method fills the same holes.
Tiny-ImageNet is 64x64 and is upsampled to 256x256.

Example:
    python scripts/eval_tiny_imagenet.py --checkpoint PRISM=checkpoints/prism/ema --classical --lama
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from prism.masks import sample_eval_mask
from prism.metrics import DreamSim, background_mse, masked_mse
from prism.pipeline import Inpainter, Repair, composite, default_device

PROMPT = ("Professional photography, high quality, sharp focus, photorealistic, "
          "natural appearance, anatomically correct")
SIZE = 256


class Classical:
    """OpenCV inpainting (Telea or Navier-Stokes)."""

    def __init__(self, flag, radius=10):
        self.flag, self.radius = flag, radius

    def __call__(self, image, mask, **_):
        filled = Image.fromarray(cv2.inpaint(np.asarray(image), mask * 255, self.radius, self.flag))
        return Repair(raw=filled, composite=filled)


class LaMa:
    def __init__(self):
        from simple_lama_inpainting import SimpleLama

        self.model = SimpleLama()

    def __call__(self, image, mask, **_):
        output = self.model(image, Image.fromarray(mask * 255)).resize(image.size, Image.LANCZOS)
        return Repair(raw=output, composite=composite(output, image, mask))


class SDXL:
    """SDXL Inpainting at its native 1024x1024, resized back for scoring."""

    def __init__(self, native=1024):
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLInpaintPipeline

        self.native = native
        self.pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            "diffusers/stable-diffusion-xl-1.0-inpainting-0.1", torch_dtype=torch.float16,
            variant="fp16").to("cuda")
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, image, mask, seed, prompt):
        shape = (self.native, self.native)
        output = self.pipe(
            prompt=prompt, image=image.resize(shape, Image.LANCZOS),
            mask_image=Image.fromarray(mask * 255).resize(shape, Image.NEAREST),
            height=self.native, width=self.native, strength=1.0, num_inference_steps=75,
            guidance_scale=7.5, generator=torch.Generator("cuda").manual_seed(seed),
        ).images[0].resize(image.size, Image.LANCZOS)
        return Repair(raw=output, composite=composite(output, image, mask))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH",
                        help="fine-tuned model to compare; repeat for several")
    parser.add_argument("--classical", action="store_true", help="add Telea and Navier-Stokes")
    parser.add_argument("--lama", action="store_true", help="add LaMa")
    parser.add_argument("--sdxl", action="store_true", help="add SDXL Inpainting (needs CUDA)")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--output", default="results/tiny_imagenet.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Each entry is a constructor, so only one model is in memory at a time.
    methods = {"SD Inpainting": Inpainter}
    if args.classical:
        methods["Telea"] = lambda: Classical(cv2.INPAINT_TELEA)
        methods["Navier-Stokes"] = lambda: Classical(cv2.INPAINT_NS)
    if args.lama:
        methods["LaMa"] = LaMa
    if args.sdxl:
        methods["SDXL Inpainting"] = SDXL
    for entry in args.checkpoint:
        name, path = entry.split("=", 1)
        methods[name] = lambda path=path: Inpainter(path)

    stream = load_dataset("zh-plus/tiny-imagenet", split="valid", streaming=True)
    images = [item["image"].convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
              for item in stream.shuffle(seed=args.seed).take(args.samples)]
    rng = np.random.RandomState(args.seed)
    masks = [sample_eval_mask(SIZE, rng) for _ in images]
    dreamsim = DreamSim(default_device())

    summary = {}
    for name, build in methods.items():
        method = build()
        scores = []
        for i, (image, mask) in enumerate(zip(tqdm(images, desc=name), masks, strict=True)):
            repair = method(image, mask, seed=args.seed + i, prompt=PROMPT)
            scores.append((masked_mse(image, repair.composite, mask),
                           background_mse(image, repair.raw, mask),
                           dreamsim(image, repair.composite)))
        mse, background, distance = np.mean(scores, axis=0)
        summary[name] = {"n": len(scores), "masked_mse": float(mse),
                         "background_mse": float(background), "dreamsim": float(distance)}
        del method

    print(f"\n{'method':<24}{'masked MSE':>12}{'background':>12}{'DreamSim':>10}")
    for name, row in summary.items():
        print(f"{name:<24}{row['masked_mse']:>12.4f}{row['background_mse']:>12.5f}{row['dreamsim']:>10.3f}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
