"""Bird image pipeline: colorize (if needed) -> classify -> caption.

Give it a photo. If the photo is black and white it is colorized first (ResNet-34
U-Net + GAN from the colorization notebook). The colored photo is then classified
into one of the 200 CUB bird species (fine-tuned Swin-B, 384 px) and described
with a sentence (frozen from-scratch ResNet encoder + attention LSTM decoder).

Run it
    python bird_app.py                      # opens the GUI
    python bird_app.py photo.jpg            # command line, prints the results
    python bird_app.py photo.jpg --save-colorized out.png
    python bird_app.py --gui photo.jpg      # GUI with a photo already loaded

Needs: torch, torchvision, pillow, numpy, timm (Swin classifier), tkinter (GUI, ships with Python).

Checkpoints (change the defaults below, or pass the --*-ckpt flags):
    colorizer   generator_gan.pt        from the colorization notebook
    classifier  best.pt                 Swin-B run (S0_swin_base_384)
    captioner   best.pt                 the decoder (feature_dim 512, 7x7 grid)
    encoder     scratch_B_augmented/best.pt
                The captioner only holds the decoder. It reads feature maps made
                by the frozen from-scratch ResNet of Task 1.2 (Run B), so that
                classifier checkpoint is needed too.
Every stage is independent: if one checkpoint is missing the others still run.
"""
import argparse
import queue
import sys
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torchvision import transforms

# ----------------------------------------------------------------------------- settings

ROOT = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / "Downloads"


def _first_existing(*candidates):
    """The first path that exists, else the first candidate (so the error names a sensible file)."""
    for path in candidates:
        if Path(path).is_file():
            return Path(path)
    return Path(candidates[0])


DEFAULT_COLORIZER = _first_existing(
    ROOT / "outputs/kaggle/colorization/outputs/colorization/C0_resnet34_unet_gan/generator_gan.pt",
    ROOT / "checkpoints/generator_gan.pt")
DEFAULT_CLASSIFIER = _first_existing(
    ROOT / "outputs/swin_s0/outputs/classification/S0_swin_base_384/best.pt",
    ROOT / "checkpoints/swin_final.pt")
DEFAULT_CAPTIONER = _first_existing(
    ROOT / "checkpoints/caption_best.pt", DOWNLOADS / "best.pt")
DEFAULT_ENCODER = _first_existing(
    ROOT / "checkpoints/scratch_B_augmented_best.pt",
    ROOT / "checkpoints/scratch_B_augmented/best.pt",
    DOWNLOADS / "scratch_B_augmented" / "best.pt")

GRAY_THRESHOLD = 6.0     # mean |max(R,G,B) - min(R,G,B)| (0..255) below this = a black and white photo
MAX_SIDE = 1024          # larger photos are shrunk to this before anything else
BEAM_SIZE = 3
MAX_CAPTION_WORDS = 32
TOP_K = 5
LOW_CONFIDENCE = 0.30   # top probability below this: warn that the bird may not be one of the 200 species

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint(path, what):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{what}: no file at '{path}'")
    # weights_only: these files hold tensors and plain dicts only, nothing is executed on load
    return torch.load(path, map_location="cpu", weights_only=True)


# ----------------------------------------------------------------------------- image helpers

try:    # optional: adds HEIC / HEIF / AVIF (iPhone and modern camera photos)
    import pillow_heif
    pillow_heif.register_heif_opener()
    try:
        pillow_heif.register_avif_opener()
    except Exception:
        pass
except ImportError:
    pass

GRAY_MODES = ("L", "LA", "La", "1", "I", "I;16", "I;16L", "I;16B", "I;16N", "F")


def supported_extensions():
    """Every file extension Pillow (and pillow-heif, if installed) can open, for the file dialog."""
    Image.init()
    return sorted({ext for ext, fmt in Image.registered_extensions().items() if fmt in Image.OPEN})


def _to_rgb(image):
    """Any Pillow mode -> 8-bit RGB. Transparency goes onto white, high bit depths are rescaled."""
    if image.mode in ("I", "F") or image.mode.startswith("I;16"):
        array = np.array(image, dtype=np.float64)
        high = 65535.0 if image.mode.startswith("I;16") else array.max()
        low = 0.0 if image.mode.startswith("I;16") else array.min()
        array = (array - low) / max(high - low, 1e-9)
        return Image.fromarray((array * 255).round().astype(np.uint8)).convert("RGB")
    if image.mode in ("RGBA", "LA", "La", "PA", "RGBa") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def open_image(path):
    """Open a photo as RGB, honour its EXIF rotation and shrink it to MAX_SIDE.

    Animated files (GIF, APNG, WebP, multi-page TIFF) use their first frame.
    """
    with Image.open(path) as opened:
        opened.seek(0)
        opened.load()
        image = ImageOps.exif_transpose(opened)
        gray_mode = image.mode in GRAY_MODES
        image = _to_rgb(image)
    if max(image.size) > MAX_SIDE:
        scale = MAX_SIDE / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    return image, gray_mode


def color_spread(image):
    """Same measure the colorization notebook used to drop black and white training photos."""
    small = image.copy()
    small.thumbnail((256, 256))
    pixels = np.asarray(small).astype(np.int16)
    return float((pixels.max(axis=2) - pixels.min(axis=2)).mean())


def is_black_and_white(image, gray_mode=False):
    return gray_mode or color_spread(image) < GRAY_THRESHOLD


# ----------------------------------------------------------------------------- colorizer
# Copied from notebooks/colorization-unet-gan.ipynb so the weights load unchanged.

AB_SCALE = 110.0
_RGB_TO_XYZ = torch.tensor([[0.412453, 0.357580, 0.180423],
                            [0.212671, 0.715160, 0.072169],
                            [0.019334, 0.119193, 0.950227]])
_XYZ_TO_RGB = torch.linalg.inv(_RGB_TO_XYZ)
_WHITE_D65 = torch.tensor([0.95047, 1.0, 1.08883]).view(1, 3, 1, 1)


def rgb_to_lab(rgb):
    """[B, 3, H, W] sRGB in 0..1 -> Lab (L 0..100, a and b about -110..110)."""
    rgb = rgb.float().clamp(0, 1)
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = torch.einsum("ij,bjhw->bihw", _RGB_TO_XYZ.to(rgb.device), linear) / _WHITE_D65.to(rgb.device)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-8) ** (1 / 3), 7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1:2] - 16
    a = 500 * (f[:, 0:1] - f[:, 1:2])
    b = 200 * (f[:, 1:2] - f[:, 2:3])
    return torch.cat([L, a, b], dim=1)


def lab_to_rgb(lab):
    lab = lab.float()
    fy = (lab[:, 0:1] + 16) / 116
    f = torch.cat([fy + lab[:, 1:2] / 500, fy, fy - lab[:, 2:3] / 200], dim=1)
    xyz = torch.where(f > 0.2068966, f ** 3, (f - 16 / 116) / 7.787).clamp(min=0) * _WHITE_D65.to(lab.device)
    linear = torch.einsum("ij,bjhw->bihw", _XYZ_TO_RGB.to(lab.device), xyz).clamp(0, 1)
    rgb = torch.where(linear > 0.0031308, 1.055 * linear.clamp(min=0.0031308) ** (1 / 2.4) - 0.055, 12.92 * linear)
    return rgb.clamp(0, 1)


class ConvBNReLU(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = nn.Sequential(ConvBNReLU(c_in + c_skip, c_out), ConvBNReLU(c_out, c_out))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNetColorizer(nn.Module):
    def __init__(self, encoder="resnet34"):
        super().__init__()
        resnet = getattr(torchvision.models, encoder)(weights=None)   # weights come from the checkpoint
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.pool = resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        c1, c2, c3, c4, c5 = self._encoder_channels()
        self.up4 = UpBlock(c5, c4, 256)
        self.up3 = UpBlock(256, c3, 128)
        self.up2 = UpBlock(128, c2, 64)
        self.up1 = UpBlock(64, c1, 64)
        self.up0 = UpBlock(64, 1, 32)
        self.head = nn.Conv2d(32, 2, kernel_size=1)

    def encode(self, x):
        f1 = self.stem(x)
        f2 = self.layer1(self.pool(f1))
        f3 = self.layer2(f2)
        f4 = self.layer3(f3)
        f5 = self.layer4(f4)
        return f1, f2, f3, f4, f5

    @torch.no_grad()
    def _encoder_channels(self):
        return [f.shape[1] for f in self.encode(torch.zeros(1, 3, 64, 64))]

    def forward(self, net_in, L_norm):
        f1, f2, f3, f4, f5 = self.encode(net_in)
        x = self.up4(f5, f4)
        x = self.up3(x, f3)
        x = self.up2(x, f2)
        x = self.up1(x, f1)
        x = self.up0(x, L_norm)
        return torch.tanh(self.head(x))        # a/110 and b/110


class Colorizer:
    def __init__(self, path, device):
        checkpoint = load_checkpoint(path, "colorizer")
        self.device = device
        self.size = int(checkpoint.get("image_size", 256))
        self.ab_scale = float(checkpoint.get("ab_scale", AB_SCALE))
        self.model = UNetColorizer(checkpoint.get("encoder", "resnet34"))
        self.model.load_state_dict(checkpoint["generator"])
        self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, image):
        """RGB PIL photo -> colored RGB PIL image of the same size."""
        width, height = image.size
        gray = torch.from_numpy(np.array(image.convert("L"))).float().div(255)
        gray3 = gray[None, None].expand(1, 3, height, width).to(self.device)
        # The network sees a 256 x 256 version; the full-size lightness is kept untouched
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


# ----------------------------------------------------------------------------- classifier

class BirdClassifier:
    """Fine-tuned Swin-B (timm) + linear head, rebuilt from the project's Trainer checkpoint."""

    def __init__(self, path, device):
        try:
            import timm
        except ImportError as error:
            raise ImportError("the classifier needs timm: pip install timm") from error

        checkpoint = load_checkpoint(path, "classifier")
        model_cfg = checkpoint["config"]["model"]
        data_cfg = checkpoint["config"].get("data", {})
        self.class_names = list(checkpoint["class_names"])
        state = checkpoint["model_state"]

        swin = timm.create_model(model_cfg["variant"], pretrained=False, num_classes=0)
        swin_state = {k[len("encoder.swin."):]: v for k, v in state.items() if k.startswith("encoder.swin.")}
        result = swin.load_state_dict(swin_state, strict=False)
        # Position-index and mask buffers are rebuilt by timm; any other mismatch is a real problem
        skip = ("relative_position_index", "attn_mask", "relative_coords_table")
        bad = [k for k in list(result.missing_keys) + list(result.unexpected_keys) if not any(s in k for s in skip)]
        if bad:
            raise RuntimeError(f"classifier weights do not match the Swin model, e.g. {bad[:3]}")

        head = nn.Linear(swin.num_features, len(self.class_names))
        head.load_state_dict({"weight": state["head.1.weight"], "bias": state["head.1.bias"]})
        self.model = nn.Sequential(swin, head).to(device).eval()
        self.device = device

        size = int(data_cfg.get("image_size", 384))
        resize = int(data_cfg.get("resize_size", size))
        self.transform = transforms.Compose([
            transforms.Resize(resize), transforms.CenterCrop(size), transforms.ToTensor(),
            transforms.Normalize(checkpoint["norm_stats"]["mean"], checkpoint["norm_stats"]["std"]),
        ])

    @torch.no_grad()
    def __call__(self, image, top_k=TOP_K):
        batch = self.transform(image).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            logits = self.model(batch)
        probs = logits.float().softmax(dim=1)[0]
        values, indices = probs.topk(min(top_k, len(self.class_names)))
        return [(self.class_names[i], v) for i, v in zip(indices.tolist(), values.tolist())]


# ----------------------------------------------------------------------------- captioner
# The encoder and decoder follow src/captioning/model.py and
# src/models/encoders/scratch_resnet.py (branch feature/captioning).

def _scaled(channels, width_mult):
    return max(8, int(round(channels * width_mult)))


def _conv_bn_relu(in_ch, out_ch, stride=1):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                                          nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class ScratchResNet(nn.Module):
    def __init__(self, width_mult=0.5, blocks_per_stage=(2, 2, 2, 2), in_channels=3):
        super().__init__()
        widths = [_scaled(c, width_mult) for c in (64, 128, 256, 512)]
        stem_mid = _scaled(32, width_mult)
        self.stem = nn.Sequential(_conv_bn_relu(in_channels, stem_mid, 2), _conv_bn_relu(stem_mid, stem_mid),
                                  _conv_bn_relu(stem_mid, widths[0]))
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        stages, in_ch = [], widths[0]
        for i, (out_ch, n_blocks) in enumerate(zip(widths, blocks_per_stage)):
            blocks = [BasicBlock(in_ch, out_ch, 1 if i == 0 else 2)]
            blocks += [BasicBlock(out_ch, out_ch) for _ in range(n_blocks - 1)]
            stages.append(nn.Sequential(*blocks))
            in_ch = out_ch
        self.stages = nn.ModuleList(stages)
        self.pool = nn.AdaptiveAvgPool2d(1)   # no weights; kept so the state dict keys match

    def last_map(self, x):
        """The c5 map: [batch, channels, 7, 7] for a 224 px input."""
        x = self.maxpool(self.stem(x))
        for stage in self.stages:
            x = stage(x)
        return x


class SoftAttention(nn.Module):
    def __init__(self, feature_dim, hidden_dim, attention_dim):
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, attention_dim)
        self.hidden_proj = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, projected_features, hidden):
        scores = self.score(torch.tanh(projected_features + self.hidden_proj(hidden).unsqueeze(1)))
        return scores.squeeze(2).softmax(dim=1)


class AttentionLSTMDecoder(nn.Module):
    def __init__(self, vocab_size, feature_dim, embed_dim=512, hidden_dim=512, attention_dim=512,
                 dropout=0.5, pad_id=0):
        super().__init__()
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.attention = SoftAttention(feature_dim, hidden_dim, attention_dim)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim, feature_dim)
        self.cell = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def prepare(self, features):
        features = self.feature_norm(features.float())
        return features, self.attention.feature_proj(features)

    def init_state(self, features):
        mean = features.mean(dim=1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def step(self, features, projected, words, h, c):
        alpha = self.attention(projected, h)
        context = (alpha.unsqueeze(2) * features).sum(dim=1)
        context = torch.sigmoid(self.gate(h)) * context
        h, c = self.cell(torch.cat([self.embedding(words), context], dim=1), (h, c))
        return self.out(self.dropout(h)), h, c

    @torch.no_grad()
    def beam_search(self, features, start_id, end_id, max_len, beam_size=3, length_norm=True, banned=()):
        """Beam search for one image (features: [1, regions, channels]); returns the word ids without <end>."""
        features, projected = self.prepare(features)
        h, c = self.init_state(features)
        vocab_size = self.out.out_features
        words = torch.full((1,), start_id, dtype=torch.long, device=features.device)
        scores = torch.zeros(1, device=features.device)
        sequences = [[]]
        done = []          # (ranking score, ids)
        keep = []

        for _ in range(max_len + 1):
            n = len(sequences)
            logits, h, c = self.step(features.expand(n, -1, -1), projected.expand(n, -1, -1), words, h, c)
            logits[:, list(banned)] = float("-inf")
            total = (F.log_softmax(logits.float(), dim=1) + scores.unsqueeze(1)).view(-1)
            top_scores, top_index = total.topk(beam_size - len(done))
            beams = torch.div(top_index, vocab_size, rounding_mode="floor")
            next_words = top_index % vocab_size

            keep = []
            for score, beam, word in zip(top_scores.tolist(), beams.tolist(), next_words.tolist()):
                ids = sequences[beam] + [word]
                if word == end_id:
                    length = len(ids) - 1
                    done.append((score / max(length, 1) if length_norm else score, ids[:-1]))
                else:
                    keep.append((score, beam, ids))
            if not keep or len(done) >= beam_size:
                break
            scores = torch.tensor([k[0] for k in keep], device=features.device)
            index = torch.tensor([k[1] for k in keep], device=features.device)
            h, c = h[index], c[index]
            words = torch.tensor([k[2][-1] for k in keep], device=features.device)
            sequences = [k[2] for k in keep]

        if not done:       # nothing finished within max_len words: take the best unfinished caption
            done.append((keep[0][0], keep[0][2]))
        return max(done, key=lambda d: d[0])[1]


class Captioner:
    def __init__(self, caption_path, encoder_path, device):
        checkpoint = load_checkpoint(caption_path, "captioner")
        self.device = device
        self.vocab = list(checkpoint["vocab"])
        pad_id, start_id, end_id, unk_id = (self.vocab.index(t) for t in ("<pad>", "<start>", "<end>", "<unk>"))
        self.start_id, self.end_id, self.banned = start_id, end_id, (pad_id, start_id, unk_id)

        decoder_cfg = checkpoint["config"]["decoder"]
        self.max_len = int(checkpoint["config"].get("text", {}).get("max_len", MAX_CAPTION_WORDS))
        self.length_norm = bool(checkpoint["config"].get("eval", {}).get("length_norm", True))
        self.decoder = AttentionLSTMDecoder(
            len(self.vocab), checkpoint["feature_dim"], decoder_cfg.get("embed_dim", 512),
            decoder_cfg.get("hidden_dim", 512), decoder_cfg.get("attention_dim", 512),
            decoder_cfg.get("dropout", 0.5), pad_id)
        self.decoder.load_state_dict(checkpoint["decoder_state"])
        self.decoder.to(device).eval()

        # Frozen encoder: weights from the Task 1.2 classifier, recipe from the caption checkpoint
        info = checkpoint["encoder_info"]
        model_cfg = info["model"]
        if model_cfg.get("name") != "scratch_resnet":
            raise NotImplementedError(f"this script only rebuilds the scratch_resnet encoder, not "
                                      f"'{model_cfg.get('name')}'")
        encoder_ckpt = load_checkpoint(encoder_path, "caption encoder (scratch ResNet, Task 1.2 Run B best.pt)")
        state = encoder_ckpt.get("model_state", encoder_ckpt.get("state_dict", encoder_ckpt))
        state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        state = {k[len("encoder."):]: v for k, v in state.items() if k.startswith("encoder.")} or state
        self.encoder = ScratchResNet(model_cfg.get("width_mult", 1.0), tuple(model_cfg.get("blocks_per_stage", (2, 2, 2, 2))))
        try:
            self.encoder.load_state_dict(state)
        except RuntimeError as error:
            raise RuntimeError("the encoder checkpoint does not match the encoder the captioner was trained "
                               f"with (width_mult {model_cfg.get('width_mult')}): {str(error)[:300]}") from error
        self.encoder.to(device).eval()

        self.transform = transforms.Compose([
            transforms.Resize(info["resize_size"]), transforms.CenterCrop(info["image_size"]),
            transforms.ToTensor(), transforms.Normalize(info["mean"], info["std"]),
        ])

    @torch.no_grad()
    def __call__(self, image, beam_size=BEAM_SIZE):
        batch = self.transform(image).unsqueeze(0).to(self.device)
        maps = self.encoder.last_map(batch)                       # [1, C, 7, 7]
        features = maps.flatten(2).transpose(1, 2).float()        # [1, 49, C]
        ids = self.decoder.beam_search(features, self.start_id, self.end_id, self.max_len, beam_size,
                                       self.length_norm, self.banned)
        words = [self.vocab[i] for i in ids]
        sentence = " ".join(words)
        return (sentence[:1].upper() + sentence[1:] + ".") if sentence else ""


# ----------------------------------------------------------------------------- the pipeline

@dataclass
class Result:
    original: Image.Image = None
    final: Image.Image = None            # what was classified and captioned
    was_black_and_white: bool = False
    colorized: bool = False
    top: list = field(default_factory=list)      # [(species, probability)]
    caption: str = ""
    errors: dict = field(default_factory=dict)   # stage -> message

    @property
    def low_confidence_note(self):
        """A warning when the classifier is unsure, else an empty string."""
        if not self.top or self.top[0][1] >= LOW_CONFIDENCE:
            return ""
        note = (f"Low confidence ({self.top[0][1] * 100:.1f}%): this may not be one of the 200 species "
                "the model knows, so treat these guesses with care.")
        if self.colorized:
            note += " Colorized photos are also harder to classify than real color ones."
        return note


class Pipeline:
    """Loads each model the first time it is needed and runs the three stages independently."""

    def __init__(self, colorizer_ckpt=DEFAULT_COLORIZER, classifier_ckpt=DEFAULT_CLASSIFIER,
                 captioner_ckpt=DEFAULT_CAPTIONER, encoder_ckpt=DEFAULT_ENCODER, device=None):
        self.paths = {"colorizer": colorizer_ckpt, "classifier": classifier_ckpt,
                      "captioner": captioner_ckpt, "encoder": encoder_ckpt}
        self.device = device or pick_device()
        self._models = {}
        self._failed = {}

    def _get(self, name, build):
        if name in self._failed:
            raise self._failed[name]
        if name not in self._models:
            try:
                self._models[name] = build()
            except Exception as error:
                self._failed[name] = error
                raise
        return self._models[name]

    def colorizer(self):
        return self._get("colorizer", lambda: Colorizer(self.paths["colorizer"], self.device))

    def classifier(self):
        return self._get("classifier", lambda: BirdClassifier(self.paths["classifier"], self.device))

    def captioner(self):
        return self._get("captioner", lambda: Captioner(self.paths["captioner"], self.paths["encoder"], self.device))

    def run(self, path, force_colorize=False, status=lambda message: None):
        result = Result()
        result.original, gray_mode = open_image(path)
        result.was_black_and_white = is_black_and_white(result.original, gray_mode)
        result.final = result.original

        if result.was_black_and_white or force_colorize:
            status("Colorizing ...")
            try:
                result.final = self.colorizer()(result.original)
                result.colorized = True
            except Exception as error:
                result.errors["colorize"] = _describe(error)

        status("Classifying ...")
        try:
            result.top = self.classifier()(result.final)
        except Exception as error:
            result.errors["classify"] = _describe(error)

        status("Writing the caption ...")
        try:
            result.caption = self.captioner()(result.final)
        except Exception as error:
            result.errors["caption"] = _describe(error)
        return result


def _describe(error):
    return f"{type(error).__name__}: {error}"


# ----------------------------------------------------------------------------- command line

def print_result(result, path):
    print(f"\nImage: {path}")
    if result.colorized:
        print("Colorized: yes (the photo was black and white)" if result.was_black_and_white
              else "Colorized: yes (forced)")
    else:
        print("Colorized: no" + (" (the colorizer failed, see below)" if result.was_black_and_white else
                                 " (the photo is already in color)"))
    print("\nClassification:")
    for name, probability in result.top:
        print(f"  {probability * 100:5.1f}%  {name}")
    if result.low_confidence_note:
        print(f"  ! {result.low_confidence_note}")
    print(f"\nCaption: {result.caption}")
    for stage, message in result.errors.items():
        print(f"\n[{stage} failed] {message}")


def run_cli(pipeline, args):
    result = pipeline.run(args.image, args.force_colorize, status=lambda m: print(m, file=sys.stderr))
    print_result(result, args.image)
    if args.save_colorized:
        if result.colorized:
            result.final.save(args.save_colorized)
            print(f"\nSaved the colorized image to {args.save_colorized}")
        else:
            print("\nNothing to save: the photo was not colorized")
    return 1 if len(result.errors) == 3 else 0


# ----------------------------------------------------------------------------- GUI

def run_gui(pipeline, first_image=None, force_colorize=False):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    from PIL import ImageTk

    PREVIEW = 380
    root = tk.Tk()
    root.title("Bird photo: colorize, classify, caption")
    root.minsize(900, 700)

    force = tk.BooleanVar(value=force_colorize)
    status_text = tk.StringVar(value="Open a photo to begin.")
    path_text = tk.StringVar(value="No photo opened")
    caption_text = tk.StringVar(value="")
    notice_text = tk.StringVar(value="")
    warning_text = tk.StringVar(value="")
    events = queue.Queue()
    state = {"path": None, "result": None, "busy": False, "photos": []}

    # --- layout
    top = ttk.Frame(root, padding=8)
    top.pack(fill="x")
    open_button = ttk.Button(top, text="Open photo ...")
    open_button.pack(side="left")
    ttk.Checkbutton(top, text="Colorize even if the photo already has color", variable=force).pack(side="left", padx=12)
    save_button = ttk.Button(top, text="Save colorized image ...", state="disabled")
    save_button.pack(side="right")
    ttk.Label(root, textvariable=path_text, foreground="#555").pack(fill="x", padx=10)

    images = ttk.Frame(root, padding=8)
    images.pack(fill="both", expand=True)
    images.columnconfigure((0, 1), weight=1, uniform="img")
    panels = {}
    for column, (key, title) in enumerate((("original", "Input"), ("final", "Used for classification and caption"))):
        box = ttk.LabelFrame(images, text=title, padding=4)
        box.grid(row=0, column=column, sticky="nsew", padx=4)
        label = ttk.Label(box, anchor="center")
        label.pack(fill="both", expand=True)
        caption = ttk.Label(box, text="", foreground="#555")
        caption.pack()
        panels[key] = (label, caption)

    results = ttk.LabelFrame(root, text="Classification (top 5 of 200 bird species)", padding=8)
    results.pack(fill="x", padx=12, pady=4)
    results.columnconfigure(1, weight=1)
    rows = []
    for i in range(TOP_K):
        name = ttk.Label(results, text="", width=34, anchor="w", font=("Segoe UI", 10, "bold" if i == 0 else "normal"))
        bar = ttk.Progressbar(results, maximum=100, length=300)
        percent = ttk.Label(results, text="", width=7, anchor="e")
        name.grid(row=i, column=0, sticky="w")
        bar.grid(row=i, column=1, sticky="ew", padx=8, pady=2)
        percent.grid(row=i, column=2, sticky="e")
        rows.append((name, bar, percent))

    warning = ttk.Label(results, textvariable=warning_text, foreground="#b36b00", wraplength=820, justify="left")
    warning.grid(row=TOP_K, column=0, columnspan=3, sticky="w", pady=(4, 0))

    caption_box = ttk.LabelFrame(root, text="Caption", padding=8)
    caption_box.pack(fill="x", padx=12, pady=4)
    ttk.Label(caption_box, textvariable=caption_text, wraplength=820, font=("Segoe UI", 12)).pack(anchor="w")
    ttk.Label(root, textvariable=notice_text, foreground="#b00020", wraplength=860, justify="left").pack(fill="x", padx=12)
    ttk.Label(root, textvariable=status_text, relief="sunken", anchor="w", padding=3).pack(fill="x", side="bottom")

    # --- behaviour
    def show(key, image, note=""):
        label, caption = panels[key]
        preview = image.copy()
        preview.thumbnail((PREVIEW, PREVIEW))
        photo = ImageTk.PhotoImage(preview)
        state["photos"].append(photo)          # keep a reference, or Tk drops the picture
        label.configure(image=photo)
        caption.configure(text=note)

    def clear_results():
        for name, bar, percent in rows:
            name.configure(text="")
            bar.configure(value=0)
            percent.configure(text="")
        caption_text.set("")
        notice_text.set("")
        warning_text.set("")
        for label, caption in panels.values():
            label.configure(image="")
            caption.configure(text="")
        state["photos"].clear()

    def set_busy(busy):
        state["busy"] = busy
        open_button.configure(state="disabled" if busy else "normal")
        save_button.configure(state="disabled" if busy or not (state["result"] and state["result"].colorized) else "normal")

    def worker(path, force_colorize):
        try:
            result = pipeline.run(path, force_colorize, status=lambda m: events.put(("status", m)))
            events.put(("done", result))
        except Exception as error:
            traceback.print_exc()
            events.put(("crash", _describe(error)))

    def analyze(path):
        if state["busy"]:
            return
        state["path"], state["result"] = path, None
        path_text.set(str(path))
        clear_results()
        set_busy(True)
        status_text.set("Loading models, the first photo takes longer ...")
        threading.Thread(target=worker, args=(path, force.get()), daemon=True).start()

    def finish(result):
        state["result"] = result
        if result.colorized:
            why = "was black and white" if result.was_black_and_white else "colorized on request"
            show("original", result.original, f"original ({why})")
            show("final", result.final, "colorized")
        else:
            show("original", result.original, "original")
            show("final", result.final, "unchanged (already in color)" if not result.was_black_and_white
                 else "unchanged (colorizer failed)")
        for (name, bar, percent), (species, probability) in zip(rows, result.top):
            name.configure(text=species)
            bar.configure(value=probability * 100)
            percent.configure(text=f"{probability * 100:.1f}%")
        warning_text.set(("⚠ " + result.low_confidence_note) if result.low_confidence_note else "")
        caption_text.set(result.caption or "(no caption)")
        notice_text.set("\n".join(f"{stage} failed: {message}" for stage, message in result.errors.items()))
        status_text.set("Done." if not result.errors else "Done, but some steps failed (see below).")
        set_busy(False)

    def poll():
        try:
            while True:
                kind, payload = events.get_nowait()
                if kind == "status":
                    status_text.set(payload)
                elif kind == "done":
                    finish(payload)
                elif kind == "crash":
                    set_busy(False)
                    status_text.set("Could not process this photo.")
                    messagebox.showerror("Error", payload)
        except queue.Empty:
            pass
        root.after(100, poll)

    def choose():
        patterns = " ".join(f"*{ext}" for ext in supported_extensions())
        path = filedialog.askopenfilename(title="Choose a bird photo", filetypes=[
            ("All supported images", patterns), ("All files", "*.*")])
        if path:
            analyze(path)

    def save():
        result = state["result"]
        if not (result and result.colorized):
            return
        suggested = Path(state["path"]).stem + "_colorized.png"
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile=suggested,
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            result.final.save(path)
            status_text.set(f"Saved {path}")

    open_button.configure(command=choose)
    save_button.configure(command=save)
    root.after(100, poll)
    if first_image:
        root.after(200, lambda: analyze(first_image))
    root.mainloop()


# ----------------------------------------------------------------------------- entry point

def parse_args():
    p = argparse.ArgumentParser(description="Colorize (if needed), classify and caption a bird photo.")
    p.add_argument("image", nargs="?", help="photo to process; without it the GUI opens")
    p.add_argument("--gui", action="store_true", help="open the GUI (with the photo loaded, if one is given)")
    p.add_argument("--force-colorize", action="store_true", help="colorize even if the photo already has color")
    p.add_argument("--save-colorized", metavar="FILE", help="CLI: write the colorized image here")
    p.add_argument("--colorizer-ckpt", default=DEFAULT_COLORIZER, type=Path)
    p.add_argument("--classifier-ckpt", default=DEFAULT_CLASSIFIER, type=Path)
    p.add_argument("--captioner-ckpt", default=DEFAULT_CAPTIONER, type=Path)
    p.add_argument("--encoder-ckpt", default=DEFAULT_ENCODER, type=Path,
                   help="Task 1.2 Run B best.pt (scratch ResNet) that the captioner reads features from")
    p.add_argument("--device", choices=["cpu", "cuda"], help="default: cuda if available")
    return p.parse_args()


def main():
    args = parse_args()
    pipeline = Pipeline(args.colorizer_ckpt, args.classifier_ckpt, args.captioner_ckpt, args.encoder_ckpt,
                        torch.device(args.device) if args.device else None)
    if args.gui or not args.image:
        run_gui(pipeline, args.image, args.force_colorize)
        return 0
    return run_cli(pipeline, args)


if __name__ == "__main__":
    sys.exit(main())
