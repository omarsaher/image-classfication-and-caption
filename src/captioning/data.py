"""Caption data and frozen-encoder features.

The encoder is frozen, so its output for an image never changes. Each split
is therefore passed through the encoder once and the feature maps are cached
on disk (``features.cache_dir``). Training the decoder then reads these
features directly, which is much faster than running the encoder every epoch.

A cached split holds, for every image:
- ``features``: the chosen map (e.g. ``c5``) as ``[regions, channels]`` in
  float16, one region per spatial cell (Swin at 384 px: 12x12 = 144 regions);
- ``keys``: where the image came from (file path, or ``test/<row>`` for the
  Hugging Face test split), used to show the image again in figures;
- ``captions``: its reference captions (10 per CUB image).

Splits: train and val are the Task 1.1 originals with the team's fixed
validation split (5 originals per class); test is the full Hugging Face test
split (5,794 images).
"""
import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.captioning.text import split_captions
from src.data.cub_dataset import HF_TEST_NAME
from src.data.loaders import load_records
from src.data.transforms import build_eval_transform
from src.models.registry import build_encoder

SPLITS = ("train", "val", "test")


@dataclass
class CaptionSplit:
    features: torch.Tensor   # [images, regions, channels], float16
    grid: tuple              # (height, width) of the feature map; regions = height * width
    keys: list
    captions: list           # one list of reference strings per image

    def __len__(self):
        return len(self.keys)


# ---------------------------------------------------------------- frozen encoder

def _strip_prefix(state, prefix):
    if state and all(k.startswith(prefix) for k in state):
        return {k[len(prefix):]: v for k, v in state.items()}
    return state


def read_encoder_checkpoint(path, fallback=None):
    """Return ``(encoder_state_dict, info)`` from a classifier checkpoint.

    ``info`` holds what is needed to rebuild the encoder and feed it new
    images: the model config, image/resize size and the normalisation stats it
    was trained with. Checkpoints saved by the project's Trainer carry all of
    this. For a bare state dict, ``fallback`` (``encoder.fallback`` in the
    config) must give ``model``, ``image_size``, ``resize_size``, ``mean`` and ``std``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No encoder checkpoint at '{path}'. Set encoder.checkpoint "
                                "to the classifier's best.pt (see configs/cap_*.yaml).")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(checkpoint, dict) and "config" in checkpoint and "model_state" in checkpoint:
        data_cfg = checkpoint["config"]["data"]
        info = {
            "model": dict(checkpoint["config"]["model"]),
            "image_size": data_cfg["image_size"],
            "resize_size": data_cfg["resize_size"],
            "mean": list(checkpoint["norm_stats"]["mean"]),
            "std": list(checkpoint["norm_stats"]["std"]),
        }
        state = checkpoint["model_state"]
    else:
        if not fallback:
            raise ValueError(f"'{path}' is a bare state dict: set encoder.fallback in the config "
                             "(model, image_size, resize_size, mean, std)")
        info = {key: fallback[key] for key in ("model", "image_size", "resize_size", "mean", "std")}
        info["model"] = dict(info["model"])
        state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

    state = _strip_prefix(state, "module.")
    # A classifier's weights are "encoder.*" + "head.*"; only the encoder is kept
    if any(k.startswith("encoder.") for k in state):
        state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")}
    return state, info


def build_frozen_encoder(state, info, device):
    """The encoder in eval mode with every parameter frozen."""
    model_cfg = {k: v for k, v in info["model"].items() if k not in ("num_classes", "dropout")}
    if "pretrained" in model_cfg:
        model_cfg["pretrained"] = False      # weights come from the checkpoint
    encoder = build_encoder({**model_cfg, "num_classes": 0})
    encoder.load_state_dict(state)
    encoder.to(device).eval()
    for param in encoder.parameters():
        param.requires_grad = False
    return encoder


def load_frozen_encoder(path, device, fallback=None):
    """Return ``(encoder, info)``; see ``read_encoder_checkpoint``."""
    state, info = read_encoder_checkpoint(path, fallback)
    return build_frozen_encoder(state, info, device), info


def encoder_transform(info):
    """The classifier's own evaluation transform (resize, centre crop, normalise)."""
    data_cfg = {"image_size": info["image_size"], "resize_size": info["resize_size"]}
    return build_eval_transform(data_cfg, info["mean"], info["std"])


@torch.no_grad()
def encode_images(encoder, images, feature_map, use_amp):
    """Batch of normalised images -> ``([batch, regions, channels], (h, w))``."""
    with torch.autocast(images.device.type, enabled=use_amp):
        maps = encoder.forward_features(images)[feature_map]
    if feature_map == "pooled" or maps.dim() != 4:
        raise ValueError(f"feature_map must be a spatial map (c2..c5), got '{feature_map}'")
    _, _, height, width = maps.shape
    return maps.flatten(2).transpose(1, 2).float(), (height, width)


# ---------------------------------------------------------------- images and captions

class _Images(Dataset):
    """Images by key: a file path, or ``test/<row>`` for the Hugging Face test split."""

    def __init__(self, keys, transform, hf_dataset=None):
        self.keys = keys
        self.transform = transform
        self.hf_dataset = hf_dataset

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        return self.transform(_open_image(self.keys[index], self.hf_dataset))


def _open_image(key, hf_dataset):
    if key.startswith("test/"):
        return hf_dataset[int(key.split("/", 1)[1])]["image"].convert("RGB")
    return Image.open(key).convert("RGB")


def load_hf_test(data_cfg):
    from datasets import load_dataset

    return load_dataset(HF_TEST_NAME, split="test", cache_dir=data_cfg.get("hf_cache_dir"))


def _descriptions(images_dir, metadata_csv):
    """{image path: description} from a Task 1.1 metadata file."""
    with open(metadata_csv, "r", encoding="utf-8", newline="") as f:
        return {str(Path(images_dir) / row["filename"]): row["description"] for row in csv.DictReader(f)}


def split_keys_and_captions(cfg, split):
    """Return ``(keys, captions, hf_dataset_or_None)`` for one split."""
    data_cfg = cfg["data"]
    if split == "test":
        dataset = load_hf_test(data_cfg)
        captions = [split_captions(d) for d in dataset["description"]]
        return [f"test/{i}" for i in range(len(dataset))], captions, dataset
    if split not in ("train", "val"):
        raise ValueError(f"Unknown split '{split}', expected one of {SPLITS}")

    train, val, _ = load_records(data_cfg, cfg["experiment"]["seed"])
    descriptions = _descriptions(data_cfg["original_images"], data_cfg["original_metadata"])
    if data_cfg.get("use_offline_augmented", False):
        descriptions.update(_descriptions(data_cfg["augmented_images"], data_cfg["augmented_metadata"]))
    records = train if split == "train" else val
    keys = [str(r["path"]) for r in records]
    return keys, [split_captions(descriptions[k]) for k in keys], None


def open_split_image(cfg, key, hf_dataset=None):
    """The original image behind a key (for figures)."""
    if key.startswith("test/") and hf_dataset is None:
        hf_dataset = load_hf_test(cfg["data"])
    return _open_image(key, hf_dataset)


# ---------------------------------------------------------------- feature cache

def _cache_path(cfg, split):
    features_cfg = cfg["features"]
    return Path(features_cfg["cache_dir"]) / f"{features_cfg['tag']}_{split}.pt"


def _cache_source(cfg, split):
    """What the cached features depend on; a different value means extract again."""
    checkpoint = Path(cfg["encoder"]["checkpoint"])
    return {
        "encoder_checkpoint": checkpoint.name,
        "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.exists() else None,
        "feature_map": cfg["encoder"]["feature_map"],
        "split": split,
        "use_offline_augmented": bool(cfg["data"].get("use_offline_augmented", False)) and split == "train",
        "max_batches": cfg["encoder"].get("max_batches"),   # smoke tests cache only part of a split
    }


def extract_split(cfg, split, device):
    """Run the frozen encoder over a split and return a ``CaptionSplit``."""
    encoder_cfg = cfg["encoder"]
    keys, captions, hf_dataset = split_keys_and_captions(cfg, split)
    encoder, info = load_frozen_encoder(encoder_cfg["checkpoint"], device, encoder_cfg.get("fallback"))
    workers = cfg["data"].get("num_workers", 2)
    loader = DataLoader(_Images(keys, encoder_transform(info), hf_dataset),
                        batch_size=encoder_cfg.get("batch_size", 32), shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda",
                        persistent_workers=False)
    use_amp = encoder_cfg.get("amp", True) and device.type == "cuda"
    max_batches = encoder_cfg.get("max_batches")

    features, grid, filled = None, None, 0
    for step, images in enumerate(tqdm(loader, desc=f"features {split}")):
        if max_batches and step >= max_batches:
            break
        batch, grid = encode_images(encoder, images.to(device, non_blocking=True),
                                    encoder_cfg["feature_map"], use_amp)
        if features is None:
            features = torch.empty(len(keys), batch.shape[1], batch.shape[2], dtype=torch.float16)
        features[filled:filled + len(batch)] = batch.cpu().half()
        filled += len(batch)

    if not torch.isfinite(features[:filled]).all():
        raise RuntimeError("Encoder features overflow float16; lower the input scale or keep float32")
    del encoder
    return CaptionSplit(features[:filled].clone() if filled < len(keys) else features, grid,
                        keys[:filled], captions[:filled])


def load_caption_split(cfg, split, device):
    """Cached features for a split, extracting (and caching) them on first use."""
    path = _cache_path(cfg, split)
    source = _cache_source(cfg, split)
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=False)
        if cached["source"] == source:
            return CaptionSplit(cached["features"], tuple(cached["grid"]), cached["keys"], cached["captions"])
        print(f"Cached features in {path} came from {cached['source']}; extracting again")

    print(f"Extracting {cfg['encoder']['feature_map']} features for the {split} split "
          f"with {cfg['encoder']['checkpoint']} ...")
    data = extract_split(cfg, split, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    torch.save({"source": source, "features": data.features, "grid": data.grid,
                "keys": data.keys, "captions": data.captions}, temp_path)
    temp_path.replace(path)
    print(f"Saved {tuple(data.features.shape)} features ({data.grid[0]}x{data.grid[1]} grid) to {path}")
    return data
