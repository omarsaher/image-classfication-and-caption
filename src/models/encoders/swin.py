"""Pretrained Swin Transformer encoder (timm) behind the common ``Encoder`` interface.

Moved here from ``notebooks/swin_base_classifier.ipynb`` so its checkpoints
(``name: swin``) load through the registry, the CLI and the captioning code.

- Swin's stages have strides 4, 8, 16 and 32, returned as ``c2``..``c5``.
  There is no stride-2 map, so there is no ``c1``.
- timm keeps maps as ``[batch, H, W, channels]``; they are turned into the
  project's ``[batch, channels, H, W]``.
"""
from torch import nn

from src.models.encoders.base import Encoder


class ToNCHW(nn.Module):
    # [batch, H, W, C] -> [batch, C, H, W]. A module of its own so Grad-CAM can hook its output.
    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class SwinEncoder(Encoder):
    def __init__(self, variant="swin_base_patch4_window12_384.ms_in22k", pretrained=True,
                 drop_path_rate=0.2, grad_checkpointing=False):
        super().__init__()
        import timm  # only needed for Swin, so the other encoders work without it

        self.swin = timm.create_model(variant, pretrained=pretrained, num_classes=0,
                                      drop_path_rate=drop_path_rate)
        self.grad_checkpointing = grad_checkpointing
        self.to_nchw = ToNCHW()
        self.out_channels = [info["num_chs"] for info in self.swin.feature_info]   # c2..c5
        self.feature_dim = self.swin.num_features
        self.train(self.training)

    def train(self, mode=True):
        # Checkpointing only helps when gradients are kept, so evaluation runs without it
        super().train(mode)
        self.swin.set_grad_checkpointing(self.grad_checkpointing and mode)
        return self

    @property
    def gradcam_layer(self):
        return self.to_nchw

    def forward_features(self, x):
        # Same steps as timm's own forward_features, keeping each stage's output on the way
        x = self.swin.patch_embed(x)
        features = {}
        for i, stage in enumerate(self.swin.layers, start=2):
            x = stage(x)
            features[f"c{i}"] = x.permute(0, 3, 1, 2)
        features["c5"] = self.to_nchw(self.swin.norm(x))     # timm's final LayerNorm, then the pooling
        features["pooled"] = features["c5"].mean(dim=(2, 3))
        return features
