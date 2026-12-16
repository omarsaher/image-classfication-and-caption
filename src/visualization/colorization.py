"""Figures for Task 2.1: image grids and training curves."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_colorization_grid(rows, path, title=""):
    """``rows`` is a list of ``(name, images)``; images are [N, 3, H, W] tensors in 0..1."""
    columns = len(rows[0][1])
    fig, axes = plt.subplots(len(rows), columns, figsize=(2.4 * columns, 2.5 * len(rows)), squeeze=False)
    for r, (name, images) in enumerate(rows):
        for c in range(columns):
            axes[r, c].imshow(images[c].permute(1, 2, 0).float().cpu().numpy())
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(name, fontsize=11)
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def plot_colorization_curves(history, path, baseline, stage):
    """Curves of one training stage; ``baseline`` holds the validation scores of the gray photo."""
    epochs = [r["epoch"] for r in history]
    series = lambda key: [r[key] for r in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    if stage == 1:
        axes[0].plot(epochs, series("train_l1"), label="train")
        axes[0].plot(epochs, series("val_ab_l1"), label="validation")
        axes[0].axhline(baseline["ab_l1"], color="gray", ls="--", label="no color")
        axes[0].set(title="ab L1 (lower is better)", xlabel="epoch")
        axes[1].plot(epochs, series("val_psnr"), label="validation")
        axes[1].axhline(baseline["psnr"], color="gray", ls="--", label="no color")
        axes[1].set(title="PSNR, dB (higher is better)", xlabel="epoch")
    else:
        axes[0].plot(epochs, series("d_real_prob"), label="D(real)")
        axes[0].plot(epochs, series("d_fake_prob"), label="D(fake)")
        axes[0].set(title="discriminator: average 'real' probability", xlabel="epoch", ylim=(0, 1))
        axes[1].plot(epochs, series("val_ab_l1"), label="validation")
        axes[1].axhline(baseline["ab_l1"], color="gray", ls="--", label="no color")
        axes[1].set(title="validation ab L1", xlabel="epoch")
    axes[2].plot(epochs, series("val_colorfulness"), label="model")
    axes[2].axhline(baseline["colorfulness_real"], color="green", ls="--", label="real photos")
    axes[2].set(title="colorfulness", xlabel="epoch")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
