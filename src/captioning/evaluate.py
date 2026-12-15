"""Evaluate a trained captioner on a split, and caption single images.

Evaluation writes, in ``<run>/eval_<split>_beam<k>/``:
- ``metrics.json``: BLEU-1..4, ROUGE-L, CIDEr-D, plus caption length and
  how many different words the model uses;
- ``predictions.csv``: every generated caption with the human references;
- ``examples.png``: images with generated and human captions;
- ``attention_<n>.png``: per-word attention maps for a few images.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.captioning.data import (
    build_frozen_encoder,
    encode_images,
    encoder_transform,
    load_caption_split,
    open_split_image,
    read_encoder_checkpoint,
)
from src.captioning.metrics import caption_metrics
from src.captioning.model import build_decoder
from src.captioning.text import Vocabulary
from src.captioning.train import generate, references
from src.utils.config import apply_overrides
from src.utils.seed import get_device


def load_captioner(path, device, overrides=None):
    """Return ``(decoder, vocab, checkpoint, cfg)`` with the decoder in eval mode."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No caption checkpoint at '{path}'")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = apply_overrides(checkpoint["config"], overrides or [])
    vocab = Vocabulary.from_itos(checkpoint["vocab"])
    decoder = build_decoder(cfg["decoder"], len(vocab), checkpoint["feature_dim"], vocab.pad_id)
    decoder.load_state_dict(checkpoint["decoder_state"])
    return decoder.to(device).eval(), vocab, checkpoint, cfg


def _length_stats(captions, refs):
    return {
        "mean_length": float(np.mean([len(c) for c in captions])) if captions else 0.0,
        "reference_mean_length": float(np.mean([len(r) for rs in refs for r in rs])),
        "distinct_words": len({w for c in captions for w in c}),
        "distinct_captions": len({" ".join(c) for c in captions}),
    }


def evaluate_captioner(checkpoint_path, split="test", overrides=None, output_dir=None,
                       beam_size=None, n_examples=8, n_attention=4):
    device = get_device()
    decoder, vocab, checkpoint, cfg = load_captioner(checkpoint_path, device, overrides)
    beam_size = beam_size or cfg["eval"]["beam_size"]
    data = load_caption_split(cfg, split, device)
    if data.features.shape[2] != checkpoint["feature_dim"]:
        raise ValueError(f"Cached features have {data.features.shape[2]} channels, the decoder expects "
                         f"{checkpoint['feature_dim']}: check features.tag / encoder.checkpoint")

    print(f"Captioning {len(data)} {split} images (beam size {beam_size}) ...")
    captions, alphas = generate(decoder, data.features, vocab, cfg["text"]["max_len"], device,
                                beam_size=beam_size, length_norm=cfg["eval"].get("length_norm", True),
                                return_alphas=True)
    refs = references(data)
    metrics = caption_metrics(captions, refs)
    metrics.update(_length_stats(captions, refs))
    metrics.update({"split": split, "beam_size": beam_size, "n_images": len(data),
                    "checkpoint_epoch": checkpoint["epoch"]})

    output_dir = Path(output_dir or Path(checkpoint_path).parent / f"eval_{split}_beam{beam_size}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    with open(output_dir / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "generated", "references"])
        for key, caption, ref in zip(data.keys, captions, data.captions):
            writer.writerow([key, " ".join(caption), " | ".join(ref)])

    _figures(cfg, checkpoint, data, captions, alphas, output_dir, n_examples, n_attention)
    print(" | ".join(f"{k} {metrics[k]:.4f}" for k in ("bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider_d")))
    print(f"mean caption length {metrics['mean_length']:.1f} words (human {metrics['reference_mean_length']:.1f}), "
          f"{metrics['distinct_words']} different words, {metrics['distinct_captions']} different captions")
    print(f"Saved metrics, predictions and figures to {output_dir}")
    return metrics


def _figures(cfg, checkpoint, data, captions, alphas, output_dir, n_examples, n_attention):
    from src.visualization.captions import model_view, plot_attention, plot_caption_examples

    hf_dataset = None
    if data.keys and data.keys[0].startswith("test/"):
        from src.captioning.data import load_hf_test

        hf_dataset = load_hf_test(cfg["data"])
    # Spread the examples over the split (images are ordered by class)
    picks = np.linspace(0, len(data) - 1, num=min(n_examples, len(data)), dtype=int).tolist()
    rows = []
    for i in picks:
        image = model_view(open_split_image(cfg, data.keys[i], hf_dataset), checkpoint["encoder_info"])
        rows.append({"image": image, "generated": " ".join(captions[i]), "reference": data.captions[i][0]})
    plot_caption_examples(rows, output_dir / "examples.png")
    for n, (i, row) in enumerate(zip(picks[:n_attention], rows)):
        plot_attention(row["image"], captions[i], alphas[i], tuple(checkpoint["grid"]),
                       output_dir / f"attention_{n + 1}.png", title=f"human: {row['reference']}")


@torch.no_grad()
def predict_caption(checkpoint_path, image_path, beam_size=None, attention_out=None, overrides=None):
    """Caption one image file; optionally save its attention figure."""
    from PIL import Image

    from src.visualization.captions import model_view, plot_attention

    device = get_device()
    decoder, vocab, checkpoint, cfg = load_captioner(checkpoint_path, device, overrides)
    state, info = read_encoder_checkpoint(cfg["encoder"]["checkpoint"], cfg["encoder"].get("fallback"))
    encoder = build_frozen_encoder(state, info, device)
    image = Image.open(image_path).convert("RGB")
    batch = encoder_transform(info)(image).unsqueeze(0).to(device)
    features, grid = encode_images(encoder, batch, cfg["encoder"]["feature_map"], device.type == "cuda")

    beam_size = beam_size or cfg["eval"]["beam_size"]
    captions, alphas = generate(decoder, features, vocab, cfg["text"]["max_len"], device, beam_size=beam_size,
                                length_norm=cfg["eval"].get("length_norm", True), return_alphas=True)
    caption = " ".join(captions[0])
    print(f"{image_path}: {caption}")
    if attention_out:
        path = plot_attention(model_view(image, info), captions[0], alphas[0], grid, attention_out, title=caption)
        print(f"Saved attention figure to {path}")
    return caption
