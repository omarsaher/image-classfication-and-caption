"""Score a colorization checkpoint on the val or test split.

Writes metrics.json (the model next to the "leave it gray" baseline),
examples.png and worst.png.
"""
import json
from pathlib import Path

import numpy as np
import torch

from src.colorization.data import ColorizationPairs, download, make_loader, prepare, split_files
from src.colorization.metrics import build_lpips, evaluate, generator_fn, no_color, to_rgb
from src.colorization.model import load_generator
from src.utils.config import apply_overrides, load_config
from src.utils.seed import get_device
from src.visualization.colorization import plot_colorization_grid

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "color_unet_gan.yaml"


@torch.no_grad()
def _figure(generator, dataset, indices, path, title, device):
    batch = prepare(torch.stack([dataset[i] for i in indices]), device)
    pred = to_rgb(batch, generator(batch["net_in"], batch["L_norm"]))
    plot_colorization_grid([("input", batch["gray"]), ("model", pred), ("real", batch["rgb"])], path, title)


def evaluate_colorizer(checkpoint_path, split="test", overrides=None, output_dir=None):
    device = get_device()
    generator, checkpoint = load_generator(checkpoint_path, device)
    # Checkpoints written by the notebook carry no config: the default one has the same data settings
    if "config" in checkpoint:
        cfg = apply_overrides(checkpoint["config"], overrides)
    else:
        cfg = load_config(DEFAULT_CONFIG, overrides)
    output_dir = Path(output_dir or Path(checkpoint_path).parent / f"eval_{split}")
    output_dir.mkdir(parents=True, exist_ok=True)

    download(cfg["data"])
    dataset = ColorizationPairs(split_files(cfg["data"], cfg["experiment"]["seed"])[split], cfg["data"])
    loader = make_loader(dataset, cfg, False, device)
    lpips = build_lpips(device)
    max_batches = cfg["train"].get("max_batches")
    results = {name: evaluate(fn, loader, device, full=True, lpips=lpips, max_batches=max_batches)
               for name, fn in (("no color", no_color), ("model", generator_fn(generator)))}
    psnr = {name: np.array(r.pop("psnr_per_image")) for name, r in results.items()}
    report = {"split": split, "images": len(psnr["model"]), **results,
              "beats_gray_psnr": float((psnr["model"] > psnr["no color"]).mean())}
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)

    n = len(psnr["model"])
    shown = sorted(np.random.default_rng(cfg["experiment"]["seed"]).choice(n, size=min(8, n), replace=False))
    _figure(generator, dataset, shown, output_dir / "examples.png", f"Random {split} photos", device)
    _figure(generator, dataset, np.argsort(psnr["model"])[:4], output_dir / "worst.png", "Lowest PSNR", device)

    print(f"{split}: {n} photos")
    names = [k for k in results["model"] if k != "colorfulness_real"]
    print(f"{'':<10}" + "".join(f"{k:>14}" for k in names))
    for name, scores in results.items():
        print(f"{name:<10}" + "".join(f"{scores[k]:>14.4f}" for k in names))
    print(f"colorfulness of the real photos: {results['model']['colorfulness_real']:.1f}")
    print(f"higher PSNR than the gray photo on {report['beats_gray_psnr']:.0%} of photos")
    print(f"Saved to {output_dir}")
    return report
