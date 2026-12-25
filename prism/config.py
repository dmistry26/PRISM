"""Training configuration, loaded from the YAML files in ``configs/``."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"

TRAIN_PROMPT = (
    "Professional photography with anatomically correct features, proper proportions, "
    "natural appearance, high quality, sharp focus, photorealistic"
)


@dataclass
class TrainConfig:
    name: str

    # Model and data
    model: str = BASE_MODEL
    image_size: int = 256
    prompt: str = TRAIN_PROMPT

    # Masking. Keys of mask_probs are the names in prism.masks.SAMPLERS.
    mask_probs: dict = field(default_factory=lambda: {"ellipse": 0.7, "patch": 0.3})
    use_artifact_masks: bool = True       # False: ignore annotations (artifact-agnostic control)
    hide_artifact_in_context: bool = False  # True: two-mask variant
    min_clean_fraction: float = 0.1

    # Optimization
    epochs: int = 30
    batch_size: int = 4
    grad_accum: int = 12
    lr: float = 5e-6
    warmup_steps: int = 500
    max_grad_norm: float = 1.0
    timestep_min: int = 200
    timestep_max: int = 900
    val_fraction: float = 0.15
    mixed_precision: str = "bf16"
    seed: int = 42

    # Perceptual loss
    lambda_lpips: float = 0.05
    lpips_every: int = 4
    lpips_spatial: bool = False  # see prism.losses.masked_lpips

    # Checkpointing
    save_every: int = 10
    num_workers: int = 4

    def __post_init__(self):
        total = sum(self.mask_probs.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"mask_probs must sum to 1, got {total}")

    @classmethod
    def from_yaml(cls, path):
        values = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**values)

    def to_dict(self):
        return asdict(self)
