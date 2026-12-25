"""Repair one image given a mask (white = region to repair).

Example:
    python scripts/inpaint.py --image photo.png --mask mask.png --checkpoint checkpoints/prism/ema
"""

import argparse

import numpy as np
from PIL import Image

from prism.pipeline import Inpainter


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--checkpoint", help="fine-tuned UNet folder (default: untuned backbone)")
    parser.add_argument("--output", default="repaired.png")
    parser.add_argument("--size", type=int, default=256, help="PRISM was trained at 256")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    shape = (args.size, args.size)
    image = Image.open(args.image).convert("RGB").resize(shape, Image.LANCZOS)
    mask = np.asarray(Image.open(args.mask).convert("L").resize(shape, Image.NEAREST)) > 127
    repair = Inpainter(args.checkpoint, size=args.size)(image, mask.astype(np.uint8), seed=args.seed)
    repair.composite.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
