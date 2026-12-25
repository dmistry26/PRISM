"""Break SynthScars results down by artifact category and artifact size.

Categories come from keyword matching on the SynthScars captions and
explanations, so they are approximate.

Example:
    python scripts/eval_categories.py --checkpoint checkpoints/prism/ema
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from prism.data import load_records, load_sample
from prism.metrics import background_mse, masked_mse
from prism.pipeline import Inpainter

PROMPT = "Professional photography, anatomically correct, high quality, sharp focus, photorealistic"

KEYWORDS = {
    "anatomical": [
        "hand", "finger", "arm", "leg", "foot", "face", "eye", "ear", "nose", "mouth", "lip",
        "teeth", "neck", "head", "body", "deformed", "fused", "missing", "extra", "twisted",
        "distorted", "syndactyly", "anatomical", "pupil", "limb",
    ],
    "structural": [
        "leg", "foot", "chair", "table", "desk", "bookcase", "furniture", "building", "structure",
        "missing", "broken", "disconnected", "geometry", "proportion", "shape", "object",
    ],
    "semantic": [
        "text", "symbol", "word", "letter", "writing", "sign", "logo", "watch", "dial", "clock",
        "number", "label", "indecipherable", "blends", "pattern", "ornament", "backdrop",
        "inconsistent",
    ],
}
GROUPS = ["overall", "anatomical", "structural", "semantic", "small", "medium", "large"]


def classify(annotation):
    """Category with the most keyword hits. Ties go to the first; no hits means semantic."""
    text = annotation.get("caption", "") + " ".join(
        ref.get("explanation", "") for ref in annotation.get("refs", []))
    hits = {name: sum(word in text.lower() for word in words) for name, words in KEYWORDS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] else "semantic"


def size_group(mask):
    """Small below 5% of the image, medium up to 15%, large above."""
    area = mask.mean()
    return "small" if area < 0.05 else "medium" if area < 0.15 else "large"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", help="fine-tuned UNet folder (default: untuned backbone)")
    parser.add_argument("--data", default="SynthScars")
    parser.add_argument("--output", default="results/categories.json")
    parser.add_argument("--samples", type=int, help="limit the number of images (default: all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = [r for r in load_records(args.data, "test") if r[1].get("refs")][:args.samples]
    inpaint = Inpainter(args.checkpoint)
    groups = defaultdict(list)
    for i, (path, annotation) in enumerate(tqdm(records)):
        image, mask = load_sample(path, annotation, inpaint.size)
        repair = inpaint(image, mask, seed=args.seed + i, prompt=PROMPT)
        scores = (masked_mse(image, repair.composite, mask), background_mse(image, repair.raw, mask))
        for group in ("overall", classify(annotation), size_group(mask)):
            groups[group].append(scores)

    summary = {}
    print(f"{'group':<12}{'n':>6}{'deviation (mean ± std)':>26}{'background':>12}")
    for group in GROUPS:
        if group not in groups:
            continue
        deviation, background = np.array(groups[group]).T
        summary[group] = {
            "n": len(deviation), "deviation_mean": float(deviation.mean()),
            "deviation_std": float(deviation.std()), "background_mean": float(background.mean()),
        }
        spread = f"{deviation.mean():.3f} ± {deviation.std():.3f}"
        print(f"{group:<12}{len(deviation):>6}{spread:>26}{background.mean():>12.5f}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
