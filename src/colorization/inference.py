"""Colorize one photo of any size. Used by the CLI and by bird_app.py."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from src.colorization.color import AB_SCALE, lab_to_rgb, rgb_to_lab
from src.colorization.model import IMAGENET_MEAN, IMAGENET_STD, load_generator
from src.utils.seed import get_device


class Colorizer:
    def __init__(self, path, device):
        if not Path(path).is_file():
            raise FileNotFoundError(f"colorizer: no file at '{path}'")
        self.device = device
        self.model, checkpoint = load_generator(path, device)
        self.size = int(checkpoint.get("image_size", 256))
        self.ab_scale = float(checkpoint.get("ab_scale", AB_SCALE))

    @torch.no_grad()
    def __call__(self, image):
        """RGB PIL photo -> colored RGB PIL image of the same size."""
        width, height = image.size
        gray = torch.from_numpy(np.array(image.convert("L"))).float().div(255)
        gray3 = gray[None, None].expand(1, 3, height, width).to(self.device)
        # The network sees a small square version; the full-size lightness is kept untouched
        small = F.interpolate(gray3, size=(self.size, self.size), mode="bilinear", antialias=True,
                              align_corners=False).clamp(0, 1)
        L_small = rgb_to_lab(small)[:, :1]
        net_in = (small - IMAGENET_MEAN.to(self.device)) / IMAGENET_STD.to(self.device)
        ab = self.model(net_in, L_small / 50 - 1)
        ab = F.interpolate(ab, size=(height, width), mode="bilinear", align_corners=False) * self.ab_scale
        L_full = rgb_to_lab(gray3)[:, :1]
        rgb = lab_to_rgb(torch.cat([L_full, ab], dim=1))[0]
        array = (rgb.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(array)


def predict_colorization(checkpoint, image_path, output=None):
    """Colorize one image file and save the result; returns the saved path."""
    output = Path(output or Path("outputs/colorization/predictions") / f"{Path(image_path).stem}_colorized.png")
    colorizer = Colorizer(checkpoint, get_device())
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    output.parent.mkdir(parents=True, exist_ok=True)
    colorizer(image).save(output)
    print(f"Saved the colorized image to {output}")
    return output
