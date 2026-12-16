"""Gray / color training pairs from the Hugging Face set ``csr/Image-Colorization``.

Every file is one photo shown twice side by side: gray on the left, color on
the right. The two archives hold overlapping photos, so one copy per photo id
is kept (the largest) and train/val/test are split by id.
"""
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from src.colorization.color import AB_SCALE, rgb_to_lab
from src.colorization.model import IMAGENET_MEAN, IMAGENET_STD

SPLITS = ("train", "val", "test")


def download(data_cfg):
    """Download and extract each archive that is not on disk yet."""
    root = Path(data_cfg["root"])
    root.mkdir(parents=True, exist_ok=True)
    for archive, folder in data_cfg["archives"].items():
        if any((root / folder).rglob("*.jpg")):
            continue
        from huggingface_hub import hf_hub_download

        print(f"Downloading {archive} from {data_cfg['repo_id']} ...", flush=True)
        path = hf_hub_download(data_cfg["repo_id"], archive, repo_type="dataset", local_dir=root / "archives")
        with tarfile.open(path) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(root, filter="data")     # refuses unsafe paths inside the archive
            else:
                tar.extractall(root)
        Path(path).unlink()


def _width(path):
    with Image.open(path) as image:          # reads the header only
        return image.width


def split_files(data_cfg, seed):
    """``{"train": [paths], "val": [...], "test": [...]}``, the same for the same files and seed."""
    root = Path(data_cfg["root"])
    paths = sorted(root.glob("*/*/*.jpg"))   # <subset>/<train|val>/<photo id>.jpg
    if not paths:
        raise FileNotFoundError(f"no images under '{root}' (expected <subset>/<split>/<id>.jpg)")

    unique = {}
    for path in sorted(paths, key=lambda p: (-_width(p), p.parent.parent.name)):
        unique.setdefault(path.stem, path)
    ids = np.array(sorted(unique), dtype=object)

    rng = np.random.default_rng(seed)
    mode = data_cfg.get("split_mode", "resplit")
    if mode == "resplit":                    # new split of all unique photos
        shuffled = ids.copy()
        rng.shuffle(shuffled)
        n_test = round(len(ids) * data_cfg["test_fraction"])
        n_val = round(len(ids) * data_cfg["val_fraction"])
        part_of = {i: "test" for i in shuffled[:n_test]}
        part_of.update({i: "val" for i in shuffled[n_test:n_test + n_val]})
        part_of.update({i: "train" for i in shuffled[n_test + n_val:]})
    elif mode == "original":                 # keep the dataset's folders; half of its val becomes test
        in_val = {p.stem for p in paths if p.parent.name == "val"}
        held_out = np.array(sorted(in_val), dtype=object)
        rng.shuffle(held_out)
        part_of = {i: "train" for i in ids if i not in in_val}
        part_of.update({i: ("val" if k % 2 == 0 else "test") for k, i in enumerate(held_out)})
    else:
        raise ValueError(f"unknown data.split_mode '{mode}', expected 'resplit' or 'original'")

    limit = data_cfg.get("max_per_split")
    parts = {name: [unique[i] for i in ids if part_of[i] == name] for name in SPLITS}
    return {name: files[:limit] if limit else files for name, files in parts.items()}


def load_pair(path, size):
    """(gray [size, size], color [size, size, 3]) as uint8 arrays."""
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    half = image.width // 2
    gray = image.crop((0, 0, half, image.height)).convert("L")
    color = image.crop((half, 0, 2 * half, image.height))
    return (np.asarray(gray.resize((size, size), Image.LANCZOS)),
            np.asarray(color.resize((size, size), Image.LANCZOS)))


class ColorizationPairs(Dataset):
    """All pairs of one split, decoded once and held in memory.

    An item is a uint8 tensor [4, H, W]: gray, then R, G, B. With ``augment``
    the random crop and flip hit all four channels alike.
    """

    def __init__(self, files, data_cfg, augment=False):
        size = data_cfg["image_size"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            pairs = list(pool.map(lambda p: load_pair(p, size), files))
        # A "color" half that is itself black and white would teach the network to predict gray
        keep = [(g, c) for g, c in pairs
                if (c.max(axis=2).astype(np.int16) - c.min(axis=2)).mean() >= data_cfg["gray_target_threshold"]]
        if not keep:
            raise ValueError("every photo of this split is black and white")
        self.dropped = len(pairs) - len(keep)
        self.gray = np.stack([g for g, _ in keep])      # [N, H, W]
        self.color = np.stack([c for _, c in keep])     # [N, H, W, 3]
        self.transform = v2.Compose([
            v2.RandomResizedCrop(size, scale=tuple(data_cfg["crop_scale"]), ratio=(3 / 4, 4 / 3), antialias=True),
            v2.RandomHorizontalFlip(),
        ]) if augment else None

    def __len__(self):
        return len(self.gray)

    def __getitem__(self, i):
        gray = torch.from_numpy(self.gray[i].copy())[None]
        color = torch.from_numpy(self.color[i].copy()).permute(2, 0, 1)
        pair = torch.cat([gray, color])
        return self.transform(pair) if self.transform else pair


def make_loader(dataset, cfg, train, device):
    workers = cfg["data"].get("num_workers", 0)
    return DataLoader(
        dataset, batch_size=cfg["train"]["batch_size"], shuffle=train, drop_last=train, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=train and workers > 0,
        generator=torch.Generator().manual_seed(cfg["experiment"]["seed"]),
    )


def prepare(batch, device):
    """A uint8 batch [B, 4, H, W] as the tensors the networks, losses and metrics use."""
    x = batch.to(device, non_blocking=True).float() / 255
    gray3 = x[:, :1].expand(-1, 3, -1, -1)
    L = rgb_to_lab(gray3)[:, :1]
    return {
        "gray": gray3,
        "net_in": (gray3 - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device),
        "L": L,
        "L_norm": L / 50 - 1,
        "ab": rgb_to_lab(x[:, 1:])[:, 1:] / AB_SCALE,
        "rgb": x[:, 1:],
    }
