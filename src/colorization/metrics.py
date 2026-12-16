"""Colorization metrics: ab L1, PSNR, SSIM, LPIPS and colorfulness.

``evaluate`` runs a predictor over a loader and averages them over the photos.
"""
from collections import defaultdict

import torch
from torch.nn import functional as F

from src.colorization.color import AB_SCALE, lab_to_rgb
from src.colorization.data import prepare


def autocast(device, enabled=True):
    """Mixed precision on the GPU, about twice as fast on a T4; does nothing on the CPU."""
    return torch.autocast(device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def to_rgb(batch, ab):
    """The input's lightness with predicted a, b (-1..1) as an RGB image 0..1."""
    return lab_to_rgb(torch.cat([batch["L"], ab.float() * AB_SCALE], dim=1))


def psnr(pred, target):
    mse = ((pred - target) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-10)
    return 10 * torch.log10(1 / mse)


def ssim(pred, target, window=11, sigma=1.5):
    coords = torch.arange(window, dtype=torch.float32, device=pred.device) - window // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(3, 1, window, window).contiguous()
    blur = lambda x: F.conv2d(x, kernel, groups=3)
    mu_p, mu_t = blur(pred), blur(target)
    var_p = blur(pred * pred) - mu_p ** 2
    var_t = blur(target * target) - mu_t ** 2
    cov = blur(pred * target) - mu_p * mu_t
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / ((mu_p ** 2 + mu_t ** 2 + c1) * (var_p + var_t + c2))
    return s.mean(dim=(1, 2, 3))


def colorfulness(rgb):
    """Hasler and Suesstrunk (2003): how saturated and varied the colors are."""
    r, g, b = (rgb * 255).unbind(1)
    rg, yb = (r - g).flatten(1), (0.5 * (r + g) - b).flatten(1)
    return (torch.sqrt(rg.var(1, unbiased=False) + yb.var(1, unbiased=False))
            + 0.3 * torch.sqrt(rg.mean(1) ** 2 + yb.mean(1) ** 2))


def build_lpips(device):
    """The LPIPS metric, or None if torchmetrics or its weights are not available."""
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        return LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device).eval()
    except Exception as error:          # missing package, or no internet for its weights
        print("LPIPS is skipped:", repr(error)[:200])
        return None


def no_color(batch):
    """The baseline: leave the photo gray."""
    return torch.zeros_like(batch["ab"])


def generator_fn(generator):
    return lambda batch: generator(batch["net_in"], batch["L_norm"])


@torch.no_grad()
def evaluate(predict_ab, loader, device, full=False, lpips=None, use_amp=True, max_batches=None):
    """Mean of each metric over the photos, plus ``psnr_per_image`` (a list).

    ``predict_ab(batch)`` returns [B, 2, H, W] a, b in -1..1. SSIM and LPIPS
    are only computed with ``full`` (training skips them to save time).
    """
    totals, n, psnr_each = defaultdict(float), 0, []
    for k, raw in enumerate(loader):
        if max_batches and k >= max_batches:
            break
        batch = prepare(raw, device)
        with autocast(device, use_amp):
            ab = predict_ab(batch)
        ab = ab.float()
        rgb = to_rgb(batch, ab)
        scores = {"ab_l1": (ab - batch["ab"]).abs().mean(dim=(1, 2, 3)), "psnr": psnr(rgb, batch["rgb"]),
                  "colorfulness": colorfulness(rgb), "colorfulness_real": colorfulness(batch["rgb"])}
        if full:
            scores["ssim"] = ssim(rgb, batch["rgb"])
            if lpips is not None:
                totals["lpips"] += lpips(rgb, batch["rgb"]).item() * len(rgb)
        for name, values in scores.items():
            totals[name] += values.sum().item()
        psnr_each += scores["psnr"].cpu().tolist()
        n += len(rgb)
    result = {name: total / n for name, total in totals.items()}
    result["psnr_per_image"] = psnr_each
    return result
