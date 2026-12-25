# PRISM

**Perceptual Reconstruction and Inpainting via Self-supervised Masking**

Yuvan Siddharth Katamaneni\*, Deepac Ganesan\*, Devshree Mistry\*, Tim Chou (\* equal contribution)

WVAQ Workshop at WACV 2027

PRISM adapts Stable Diffusion Inpainting to repair artifacts in AI-generated images, such as distorted faces, malformed hands and objects that could not exist. These artifacts have no clean version to learn from, so PRISM learns only from the parts of each image that are already correct.

![A dog and a duck: original, artifact mask, untuned Stable Diffusion Inpainting, and the fine-tuned two-mask variant](assets/example.png)

*A SynthScars test image. The fine-tuned result comes from the two-mask variant described below.*

## How it works

**Training.** Each step hides a region of the image that contains no annotated artifact and asks the model to fill it back in. The loss covers only the hidden region. 70% of the masks are large ellipses, which resemble real artifact masks, and 30% are scattered 16×16 patches.

**Repair.** The artifact mask takes the place of the training mask. The model fills it from the surrounding context, and the result is pasted back so that every pixel outside the mask stays the same.

## Installation

Requires Python 3.10 or newer. Training needs a CUDA GPU with at least 16 GB of memory.

```bash
git clone https://github.com/dmistry26/PRISM.git
cd PRISM
pip install -e ".[eval]"
```

The backbone, [`stable-diffusion-v1-5/stable-diffusion-inpainting`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting), downloads on first use.

## Data

Download [SynthScars](https://huggingface.co/datasets/khr0516/SynthScars) and unzip it into the repository root:

```
SynthScars/
├── train/
│   ├── images/
│   └── annotations/train.json
└── test/
    ├── images/
    └── annotations/test.json
```

Tiny-ImageNet downloads automatically when its benchmark runs.

## Training

```bash
python scripts/train.py --config configs/prism.yaml --data SynthScars
```

One run takes about 8 hours on an NVIDIA A10. Checkpoints are saved to `checkpoints/<config name>/`; use the `ema` folder for inference. Add `--wandb` to log to Weights & Biases (`pip install wandb`, then `wandb login`).

| Config | What it trains |
|---|---|
| `prism.yaml` | The final model |
| `no_lpips.yaml` | PRISM without the perceptual loss |
| `artifact_agnostic.yaml` | Control that ignores the artifact annotations |
| `two_mask.yaml` | Earlier variant that also hides the artifact from the training context |
| `morphology_*.yaml` | Mask-shape ablations: polygons, brushstrokes, coarse grid |

Pretrained checkpoints are not available.

## Repairing an image

```bash
python scripts/inpaint.py --image photo.png --mask mask.png --checkpoint checkpoints/prism/ema
```

White pixels in the mask are repaired. Leave out `--checkpoint` to use the untuned backbone.

## Evaluation

```bash
# Compare models on SynthScars artifact regions
python scripts/eval_synthscars.py --checkpoint PRISM=checkpoints/prism/ema

# Break PRISM down by artifact category and size
python scripts/eval_categories.py --checkpoint checkpoints/prism/ema

# Generic inpainting on real photos, where the true pixels are known
python scripts/eval_tiny_imagenet.py --checkpoint PRISM=checkpoints/prism/ema --classical
```

`--checkpoint NAME=PATH` can be repeated to compare several models. The Tiny-ImageNet benchmark also accepts `--lama` (`pip install -e ".[lama]"`) and `--sdxl`.

## Results

### Tiny-ImageNet

The paper reports **17% lower masked MSE** than the untuned backbone on Tiny-ImageNet (0.144 to 0.120, 200 images, one training run per model).

| Model | Masked MSE |
|---|---|
| Untuned SD Inpainting | 0.144 |
| Two-mask variant | 0.126 |
| PRISM without LPIPS | 0.120 |
| **PRISM** | **0.120** |

The script and logs that produced this table have not been located, so it has not been reproduced from this repository. `scripts/eval_tiny_imagenet.py` measures the same metric.

### SynthScars

SynthScars has no clean reference for an artifact region, so these tables report the **deviation from the original**: masked MSE between the repaired region and the original pixels. It shows how strongly a model changes the region, not whether the artifact is gone.

**Model comparison** (200 test images, one training run per model)

| Model | Deviation from original |
|---|---|
| Untuned SD Inpainting | 0.128 |
| Artifact-agnostic control | 0.120 |
| PRISM without LPIPS | 0.113 |
| **PRISM** | **0.113** |

**PRISM by artifact type and size** (all 1,000 test images)

| Group | Images | Deviation from original |
|---|---|---|
| Anatomical | 918 | 0.108 ± 0.068 |
| Structural | 31 | 0.131 ± 0.071 |
| Semantic | 51 | 0.149 ± 0.073 |
| Small (under 5% of the image) | 577 | 0.097 ± 0.059 |
| Medium (5% to 15%) | 266 | 0.122 ± 0.073 |
| Large (over 15%) | 157 | 0.144 ± 0.081 |

The SynthScars numbers come from the original experiment scripts. This repository is a cleaned-up version of that code and reads files in sorted order, so a new run draws a different 200-image subset and training split.

## Repository layout

```
configs/    one YAML file per experiment
prism/      masks, dataset, losses, metrics and the repair pipeline
scripts/    training, inference and evaluation
tests/      unit tests (pip install -e ".[dev]" && pytest)
```

## Citation

```bibtex
@inproceedings{katamaneni2027prism,
  title     = {{PRISM}: Perceptual Reconstruction and Inpainting via Self-supervised Masking},
  author    = {Katamaneni, Yuvan Siddharth and Ganesan, Deepac and Mistry, Devshree and Chou, Tim},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
  year      = {2027}
}
```

## License

Code is released under the [MIT License](LICENSE). SynthScars and Stable Diffusion have their own licenses.
