"""U-Net generator with a torchvision ResNet encoder, and the PatchGAN discriminator.

The module names must not change: checkpoints are loaded by these names.
"""
import torch
import torchvision
from torch import nn
from torch.nn import functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class ConvBNReLU(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(inplace=True))


class UpBlock(nn.Module):
    """Upsample x to the size of skip, concatenate them, then two 3x3 conv layers."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = nn.Sequential(ConvBNReLU(c_in + c_skip, c_out), ConvBNReLU(c_out, c_out))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNetColorizer(nn.Module):
    """``forward(net_in, L_norm)`` -> [B, 2, H, W]: a / 110 and b / 110.

    ``net_in`` is the gray image as 3 ImageNet-normalized channels, ``L_norm``
    its lightness scaled to -1..1.
    """

    def __init__(self, encoder="resnet34", pretrained=False):
        super().__init__()
        resnet = getattr(torchvision.models, encoder)(weights="DEFAULT" if pretrained else None)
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
        f1 = self.stem(x)                     # 1/2
        f2 = self.layer1(self.pool(f1))       # 1/4
        f3 = self.layer2(f2)                  # 1/8
        f4 = self.layer3(f3)                  # 1/16
        f5 = self.layer4(f4)                  # 1/32
        return f1, f2, f3, f4, f5

    @torch.no_grad()
    def _encoder_channels(self):
        training = self.training
        self.eval()                           # keeps the batch norm statistics of the loaded weights
        channels = [f.shape[1] for f in self.encode(torch.zeros(1, 3, 64, 64))]
        self.train(training)
        return channels

    def forward(self, net_in, L_norm):
        f1, f2, f3, f4, f5 = self.encode(net_in)
        x = self.up4(f5, f4)
        x = self.up3(x, f3)
        x = self.up2(x, f2)
        x = self.up1(x, f1)
        x = self.up0(x, L_norm)
        return torch.tanh(self.head(x))

    def encoder_parameters(self):
        return [p for m in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4) for p in m.parameters()]

    def decoder_parameters(self):
        encoder_ids = {id(p) for p in self.encoder_parameters()}
        return [p for p in self.parameters() if id(p) not in encoder_ids]


class PatchDiscriminator(nn.Module):
    """Scores overlapping patches of an (L, a, b) image as real or generated."""

    def __init__(self, in_channels=3, base=64):
        super().__init__()

        def block(c_in, c_out, stride):
            return [nn.Conv2d(c_in, c_out, 4, stride, 1, bias=False), nn.BatchNorm2d(c_out),
                    nn.LeakyReLU(0.2, inplace=True)]

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            *block(base, base * 2, 2),
            *block(base * 2, base * 4, 2),
            *block(base * 4, base * 8, 1),
            nn.Conv2d(base * 8, 1, 4, 1, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, lab_norm):           # [B, 3, H, W]: L/50-1, a/110, b/110
        return self.net(lab_norm)          # [B, 1, 30, 30] logits for a 256 px input


def load_generator(path, device):
    """``(generator in eval mode, checkpoint dict)`` from a generator_*.pt file."""
    path = str(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "generator" not in checkpoint:
        raise ValueError(f"{path} is not a colorization checkpoint (no 'generator' entry)")
    generator = UNetColorizer(checkpoint.get("encoder", "resnet34"))
    generator.load_state_dict(checkpoint["generator"])
    return generator.to(device).eval(), checkpoint
