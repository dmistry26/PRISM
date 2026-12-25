"""Compare models on SynthScars artifact regions.

Reports how far each repair moves from the original pixels inside the artifact
mask (deviation from original) and outside it (background change). SynthScars has
no clean reference, so neither number measures artifact removal.

Example:
    python scripts/eval_synthscars.py --checkpoint PRISM=checkpoints/prism/ema
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from prism.data import load_records, load_sample
from prism.metrics import background_mse, masked_mse
from prism.pipeline import Inpainter
from prism.viz import comparison_grid, overlay_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH",
                        help="fine-tuned model to compare; repeat for several")
    parser.add_argument("--data", default="SynthScars")
    parser.add_argument("--output", default="results/synthscars")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--grids", type=int, default=16, help="number of comparison grids to save")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records = [r for r in load_records(args.data, "test") if r[1].get("refs")]
    records = random.Random(args.seed).sample(records, min(args.samples, len(records)))
    models = {"SD Inpainting": None, **dict(c.split("=", 1) for c in args.checkpoint)}

    panels = {}
    summary = {}
    for name, checkpoint in models.items():
        inpaint = Inpainter(checkpoint)
        deviation, background = [], []
        for i, record in enumerate(tqdm(records, desc=name)):
            image, mask = load_sample(*record, inpaint.size)
            repair = inpaint(image, mask, seed=args.seed + i)  # same noise for every model
            deviation.append(masked_mse(image, repair.composite, mask))
            background.append(background_mse(image, repair.raw, mask))
            if i < args.grids:
                row = panels.setdefault(i, {"original": image, "mask": overlay_mask(image, mask)})
                row[name] = repair.composite
        summary[name] = {
            "n": len(deviation),
            "deviation_from_original": float(np.mean(deviation)),
            "background_change": float(np.mean(background)),
        }
        del inpaint

    for i, row in panels.items():
        comparison_grid(row).save(output / f"{i:03d}_{records[i][0].stem}.png")
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{'model':<24}{'deviation':>12}{'background':>12}")
    for name, row in summary.items():
        print(f"{name:<24}{row['deviation_from_original']:>12.4f}{row['background_change']:>12.5f}")


if __name__ == "__main__":
    main()
