"""SynthScars loading and the self-supervised training dataset."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .masks import polygons_to_mask, sample_training_mask

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_records(root, split):
    """Return a sorted list of ``(image_path, annotation)`` pairs for one split."""
    split_dir = Path(root) / split
    annotation_file = split_dir / "annotations" / f"{split}.json"
    if not annotation_file.is_file():
        raise FileNotFoundError(f"{annotation_file} not found. See the Data section of the README.")
    annotations = {}
    for entry in json.loads(annotation_file.read_text()):
        for item in entry.values():
            if item.get("img_file_name"):
                annotations[item["img_file_name"]] = item
    return [
        (path, annotations[path.name])
        for path in sorted((split_dir / "images").iterdir())
        if path.suffix.lower() in IMAGE_EXTENSIONS and path.name in annotations
    ]


def load_sample(path, annotation, size):
    """Load one image resized to ``size`` together with its artifact mask."""
    image = Image.open(path).convert("RGB")
    mask = polygons_to_mask(annotation.get("refs", []), *image.size, size)
    return image.resize((size, size), Image.LANCZOS), mask


def to_tensor(array):
    """HWC float array in [0, 1] to a CHW tensor in [-1, 1]."""
    return torch.from_numpy(array).permute(2, 0, 1) * 2.0 - 1.0


class CleanRegionDataset(Dataset):
    """Images paired with a training mask that covers clean pixels only.

    Each item holds the full image (reconstruction target), the context image the
    model sees (target region blanked out) and the training mask.
    """

    def __init__(self, records, config, tokenizer):
        self.records = records
        self.config = config
        self.prompt_ids = tokenizer(
            config.prompt, padding="max_length", truncation=True,
            max_length=tokenizer.model_max_length, return_tensors="pt",
        ).input_ids[0]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        cfg = self.config
        image, artifact = load_sample(*self.records[index], cfg.image_size)
        if not cfg.use_artifact_masks:
            artifact = np.zeros_like(artifact)
        if 1.0 - artifact.mean() < cfg.min_clean_fraction:
            return self[np.random.randint(len(self))]  # almost no clean pixels: draw another image

        training_mask = sample_training_mask(artifact, cfg.mask_probs)
        hidden = training_mask
        if cfg.hide_artifact_in_context:
            hidden = np.clip(training_mask + artifact, 0, 1)

        pixels = np.asarray(image, dtype=np.float32) / 255.0
        return {
            "pixel_values": to_tensor(pixels),
            "context": to_tensor(pixels * (1.0 - hidden[..., None].astype(np.float32))),
            "training_mask": torch.from_numpy(training_mask).float()[None],
            "prompt_ids": self.prompt_ids,
        }
