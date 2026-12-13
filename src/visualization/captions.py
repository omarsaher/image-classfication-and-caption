"""Figures for captioning: training curves, example captions and attention maps."""
import textwrap

import numpy as np
import torch
from torch.nn import functional as F
from torchvision import transforms

from src.visualization.plots import _save, plt


def plot_caption_curves(history, path, title=None):
    """Train vs validation loss, and the validation caption scores per epoch."""
    epochs = [r["epoch"] for r in history]
    fig, (ax_loss, ax_bleu, ax_other) = plt.subplots(1, 3, figsize=(15, 4))
    ax_loss.plot(epochs, [r["train_loss"] for r in history], label="train", color="#2a78d6")
    ax_loss.plot(epochs, [r["val_loss"] for r in history], label="validation", color="#eb6834")
    ax_loss.set(xlabel="epoch", ylabel="cross-entropy per word", title="Loss")
    for n in range(1, 5):
        ax_bleu.plot(epochs, [r[f"val_bleu{n}"] for r in history], label=f"BLEU-{n}")
    ax_bleu.set(xlabel="epoch", ylabel="score", title="Validation BLEU (greedy)")
    ax_other.plot(epochs, [r["val_rouge_l"] for r in history], label="ROUGE-L")
    ax_other.plot(epochs, [r["val_cider_d"] for r in history], label="CIDEr-D")
    ax_other.set(xlabel="epoch", ylabel="score", title="Validation ROUGE-L and CIDEr-D (greedy)")
    for ax in (ax_loss, ax_bleu, ax_other):
        ax.legend()
        ax.grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    return _save(fig, path)


def model_view(image, encoder_info):
    """The part of the image the encoder sees: same resize and centre crop, no normalisation."""
    return transforms.Compose([
        transforms.Resize(encoder_info["resize_size"]),
        transforms.CenterCrop(encoder_info["image_size"]),
    ])(image)


def _upsample(alpha, grid, size):
    """Attention over ``grid`` regions -> a ``size`` x ``size`` map scaled to [0, 1]."""
    heat = torch.as_tensor(alpha, dtype=torch.float32).view(1, 1, *grid)
    heat = F.interpolate(heat, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    return (heat / heat.max().clamp(min=1e-8)).numpy()


def plot_attention(image, words, alphas, grid, path, columns=5, title=None):
    """The image once per generated word, with the attention used for that word on top."""
    image = np.asarray(image)
    size = image.shape[0]
    panels = len(words) + 1
    rows = int(np.ceil(panels / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    axes.flat[0].imshow(image)
    axes.flat[0].set_title("input", fontsize=10)
    for ax, word, alpha in zip(list(axes.flat)[1:], words, alphas):
        ax.imshow(image)
        ax.imshow(_upsample(alpha, grid, size), cmap="jet", alpha=0.5, vmin=0, vmax=1)
        ax.set_title(word, fontsize=11)
    if title:
        fig.suptitle(textwrap.fill(title, 100), fontsize=11)
    return _save(fig, path)


def plot_caption_examples(rows, path, columns=4):
    """Images with the generated caption and one human reference under each."""
    n_rows = int(np.ceil(len(rows) / columns))
    fig, axes = plt.subplots(n_rows, columns, figsize=(4.2 * columns, 5.6 * n_rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        ax.imshow(row["image"])
        text = (f"model: {textwrap.fill(row['generated'], 42)}\n\n"
                f"human: {textwrap.fill(row['reference'], 42)}")
        ax.set_title(text, fontsize=8.5, loc="left")
    return _save(fig, path)


def plot_caption_run_comparison(histories, path):
    """Several caption runs (e.g. Swin vs scratch ResNet encoder) on the same axes."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, history in histories.items():
        epochs = [r["epoch"] for r in history]
        axes[0].plot(epochs, [r["val_cider_d"] for r in history], label=name)
        axes[1].plot(epochs, [r["val_bleu4"] for r in history], label=name)
        axes[2].plot(epochs, [r["val_loss"] for r in history], label=name)
    for ax, (ylabel, title) in zip(axes, [("CIDEr-D", "Validation CIDEr-D"), ("BLEU-4", "Validation BLEU-4"),
                                          ("cross-entropy per word", "Validation loss")]):
        ax.set(xlabel="epoch", ylabel=ylabel, title=title)
        ax.legend()
        ax.grid(alpha=0.3)
    return _save(fig, path)
