"""Side-by-side comparison panels."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def overlay_mask(image, mask, color=(255, 64, 64), alpha=0.4):
    pixels = np.asarray(image, dtype=np.float32)
    tinted = pixels * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
    blended = np.where(mask.astype(bool)[..., None], tinted, pixels)
    return Image.fromarray(blended.astype(np.uint8))


def comparison_grid(panels, gutter=6, caption=26):
    """Lay out ``{label: image}`` in one row with a caption under each panel."""
    images = list(panels.values())
    width, height = images[0].size
    grid = Image.new("RGB", (len(images) * (width + gutter) - gutter, height + caption), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=14)
    for i, (label, image) in enumerate(panels.items()):
        x = i * (width + gutter)
        grid.paste(image, (x, 0))
        draw.text((x + width // 2, height + caption // 2), label, fill="black", font=font, anchor="mm")
    return grid
