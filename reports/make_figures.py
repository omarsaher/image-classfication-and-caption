"""Figures for the report: dataset analysis, augmentation examples and curves from saved logs.

Run from the repository root:  python reports/make_figures.py
Nothing is trained: it reads the committed images and metadata and the executed notebooks / logs.
"""
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.captioning.text import split_captions, tokenize  # noqa: E402

OUT = ROOT / "reports/figures/report"
IMAGES = ROOT / "src/data/original/images"
AUGMENTED = ROOT / "src/data/processed/augmented/images"
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)


def show_grid(cells, cols, name, width=2.0, height=1.8):
    rows = (len(cells) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * width, rows * height), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image, title) in zip(axes.flat, cells):
        ax.imshow(image, cmap="gray" if image.mode == "L" else None)
        ax.set_title(title, fontsize=8)
    save(fig, name)


def dataset_analysis(rows):
    stats = {"images": len(rows)}
    per_class = Counter(r["class_name"] for r in rows)
    stats["classes"] = len(per_class)
    stats["per_class_min"], stats["per_class_max"] = min(per_class.values()), max(per_class.values())
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    ax.bar(range(len(per_class)), [per_class[r] for r in sorted(per_class)], width=0.9)
    ax.set(xlabel="class (200 species, alphabetical)", ylabel="images", title="Cleaned images per class")
    save(fig, "class_distribution.png")

    sizes = []
    for r in rows:
        with Image.open(IMAGES / r["filename"]) as image:
            sizes.append(image.size)
    widths, heights = zip(*sizes)
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.4))
    for ax, values, title in zip(axes, (widths, heights, [w / h for w, h in sizes]),
                                 ("width (px)", "height (px)", "aspect ratio (w/h)")):
        ax.hist(values, bins=30)
        ax.set(title=title, ylabel="images")
    save(fig, "image_sizes.png")
    stats["width"] = [min(widths), sorted(widths)[len(widths) // 2], max(widths)]
    stats["height"] = [min(heights), sorted(heights)[len(heights) // 2], max(heights)]
    stats["side_below_224"] = sum(min(s) < 224 for s in sizes)

    captions = [c for r in rows for c in split_captions(r["description"])]
    tokens = [tokenize(c) for c in captions]
    words = Counter(w for t in tokens for w in t)
    lengths = [len(t) for t in tokens]
    stats.update(captions=len(captions), unique_captions=len(set(captions)),
                 captions_per_image=sorted({len(split_captions(r["description"])) for r in rows}),
                 length_mean=round(sum(lengths) / len(lengths), 1), length_median=sorted(lengths)[len(lengths) // 2],
                 length_max=max(lengths), length_p99=sorted(lengths)[int(0.99 * len(lengths))],
                 vocabulary=len(words), singletons=sum(c == 1 for c in words.values()),
                 words_min5=sum(c >= 5 for c in words.values()))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8), width_ratios=(1, 1.5))
    axes[0].hist(lengths, bins=range(0, 70, 2))
    axes[0].axvline(32, color="crimson", linestyle="--", label="32-word limit")
    axes[0].set(xlabel="words per caption", ylabel="captions", title="Caption length")
    axes[0].legend()
    top = words.most_common(25)
    axes[1].bar([w for w, _ in top], [c for _, c in top])
    axes[1].tick_params(axis="x", rotation=60)
    axes[1].set(title="25 most frequent words", ylabel="occurrences")
    save(fig, "caption_stats.png")
    return stats


def samples(rows):
    rng = random.Random(3)
    cells = []
    for r in rng.sample(rows, 8):
        caption = split_captions(r["description"])[0]
        short = caption if len(caption) <= 42 else caption[:40].rsplit(" ", 1)[0] + " ..."
        cells.append((Image.open(IMAGES / r["filename"]), f"{r['class_name']}\n{short}"))
    show_grid(cells, 4, "samples.png", width=2.4, height=2.2)


def augmentation(rows):
    copies = {}
    for r in read_csv(ROOT / "src/data/processed/augmented/metadata/metadata.csv"):
        copies.setdefault(r["original_id"], []).append(r["filename"])
    cells = []
    for r in [r for r in rows if len(copies.get(r["original_id"], [])) == 2][40:43]:
        cells.append((Image.open(IMAGES / r["filename"]), "original"))
        cells += [(Image.open(AUGMENTED / n), f"offline copy {i}")
                  for i, n in enumerate(sorted(copies[r["original_id"]]), 1)]
    show_grid(cells, 3, "augmentation_offline.png")

    import torch
    torch.manual_seed(1)
    online = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
                                 transforms.RandomHorizontalFlip(), transforms.ColorJitter(0.1, 0.1, 0.1)])
    source = Image.open(IMAGES / "482_original.jpg").convert("RGB")
    show_grid([(source, "original")] + [(online(source), f"training view {i}") for i in range(1, 6)], 6,
              "augmentation_online.png", width=1.25, height=1.4)


def colorization_pairs(rows):
    cells = []
    for name in ("452_original.jpg", "1381_original.jpg", "2584_original.jpg"):
        image = Image.open(IMAGES / name).convert("RGB")
        cells += [(image.convert("L"), "input (grayscale)"), (image, "target (color)")]
    show_grid(cells, 6, "gray_color_pairs.png", width=1.25, height=1.2)


def curves_from_text(text, name, title):
    """Plot the 'epoch N | train loss a acc b | val loss c acc d' lines the project's Trainer prints."""
    pattern = re.compile(r"epoch\s+(\d+) \| train loss ([\d.]+) acc ([\d.]+) \| val loss ([\d.]+) acc ([\d.]+)")
    records = [tuple(map(float, m.groups())) for m in pattern.finditer(text)]
    if not records:
        raise ValueError(f"no epoch lines for {name}")
    x = range(1, len(records) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.4))
    for ax, (a, b, label) in zip(axes, ((1, 3, "loss"), (2, 4, "accuracy"))):
        ax.plot(x, [r[a] for r in records], label="train")
        ax.plot(x, [r[b] for r in records], label="validation")
        ax.set(xlabel="epoch", title=f"{title}: {label}")
        ax.legend()
    save(fig, name)


def notebook_outputs(path):
    notebook = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return ["".join(o.get("text", [])) for c in notebook["cells"] for o in c.get("outputs", [])]


def notebook_image(path, cell, index, name):
    import base64
    notebook = json.loads((ROOT / path).read_text(encoding="utf-8"))
    images = [o["data"]["image/png"] for o in notebook["cells"][cell]["outputs"]
              if "image/png" in o.get("data", {})]
    (OUT / name).write_bytes(base64.b64decode(images[index]))


def run_curves():
    curves_from_text("".join(notebook_outputs("notebooks/dl-phase1-alexnet.ipynb")),
                     "curves_alexnet.png", "AlexNet")
    log = json.loads((ROOT / "outputs/swin_s0/swin-base-cub200.log").read_text(encoding="utf-8"))
    curves_from_text("".join(e.get("data", "") for e in log), "curves_swin.png", "Swin-Base")

    g = "notebooks/kaggle-train-googlenet.ipynb"
    for cell, index, name in ((15, 0, "googlenet_tuning.png"), (18, 0, "googlenet_runs.png"),
                              (20, 0, "googlenet_confusion.png"), (22, 0, "googlenet_gradcam_correct.png"),
                              (22, 1, "googlenet_gradcam_wrong.png")):
        notebook_image(g, cell, index, name)
    a = "notebooks/dl-phase1-alexnet.ipynb"
    notebook_image(a, 14, 0, "alexnet_gradcam_correct.png")
    notebook_image(a, 14, 1, "alexnet_gradcam_wrong.png")
    for name in ("alexnet_gradcam_correct.png", "alexnet_gradcam_wrong.png"):   # keep four of the eight rows
        with Image.open(OUT / name) as grid:
            top = grid.crop((0, 0, grid.width, 1825))
        top.save(OUT / name)
    v = "notebooks/vggclassifier.ipynb"
    notebook_image(v, 24, 0, "vgg_accuracy.png")
    notebook_image(v, 24, 1, "vgg_curves.png")
    notebook_image(v, 21, 3, "vgg16_confusion.png")

    color = ROOT / "outputs/kaggle/colorization/outputs/colorization/C0_resnet34_unet_gan"
    for source, name in (("stage1_curves.png", "color_stage1.png"), ("stage2_curves.png", "color_stage2.png"),
                         ("test_examples.png", "color_test_examples.png"), ("test_worst.png", "color_test_worst.png")):
        shutil.copy(color / source, OUT / name)


def colorization_on_birds(rows, n=200):
    """Run the trained colorizer (inference only) on CUB validation photos it never saw."""
    import numpy as np
    import torch

    import bird_app

    if not bird_app.DEFAULT_COLORIZER.is_file():
        return {}
    colorizer = bird_app.Colorizer(bird_app.DEFAULT_COLORIZER, torch.device("cpu"))

    def psnr(a, b):
        error = np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)
        return 10 * np.log10(255 ** 2 / error)

    def colorfulness(image):          # Hasler and Suesstrunk (2003)
        r, g, b = (np.asarray(image, float)[..., i] for i in range(3))
        rg, yb = r - g, 0.5 * (r + g) - b
        return np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())

    by_name = {r["filename"]: r for r in rows}
    val = set(json.loads((ROOT / "splits/val_original_ids.json").read_text())["val_original_ids"])
    chosen = random.Random(0).sample(sorted(f for f, r in by_name.items() if r["original_id"] in val), n)
    scores = []
    for name in chosen:
        real = Image.open(IMAGES / name).convert("RGB")
        gray = real.convert("L").convert("RGB")
        output = colorizer(gray)
        scores.append((psnr(output, real), psnr(gray, real), colorfulness(output), colorfulness(real)))
    model, baseline, color_model, color_real = np.array(scores).T

    cells = []
    for name in ("452_original.jpg", "1381_original.jpg", "2584_original.jpg", "482_original.jpg"):
        real = Image.open(IMAGES / name).convert("RGB")
        gray = real.convert("L")
        cells += [(gray, "input"), (colorizer(gray.convert("RGB")), "model output"), (real, "real")]
    show_grid(cells, 6, "color_birds.png", width=1.25, height=1.25)
    return {"n": n, "psnr_model": round(float(model.mean()), 2), "psnr_gray": round(float(baseline.mean()), 2),
            "beats_gray_percent": round(float((model > baseline).mean() * 100)),
            "colorfulness_model": round(float(color_model.mean()), 1),
            "colorfulness_real": round(float(color_real.mean()), 1)}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = read_csv(ROOT / "src/data/original/metadata/metadata.csv")
    stats = dataset_analysis(rows)
    stats["augmented_copies"] = len(read_csv(ROOT / "src/data/processed/augmented/metadata/metadata.csv"))
    samples(rows)
    augmentation(rows)
    colorization_pairs(rows)
    run_curves()
    stats["colorization_on_birds"] = colorization_on_birds(rows)
    (OUT / "data_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))
