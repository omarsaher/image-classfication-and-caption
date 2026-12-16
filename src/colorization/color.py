"""sRGB <-> CIE Lab (D65) on tensors.

The network gets the lightness L and predicts the two colour channels a, b,
scaled to -1..1 by ``AB_SCALE``.
"""
import torch

AB_SCALE = 110.0

_RGB_TO_XYZ = torch.tensor([[0.412453, 0.357580, 0.180423],
                            [0.212671, 0.715160, 0.072169],
                            [0.019334, 0.119193, 0.950227]])
_XYZ_TO_RGB = torch.linalg.inv(_RGB_TO_XYZ)
_WHITE_D65 = torch.tensor([0.95047, 1.0, 1.08883]).view(1, 3, 1, 1)


def rgb_to_lab(rgb):
    """[B, 3, H, W] sRGB in 0..1 -> Lab (L 0..100, a and b about -110..110)."""
    rgb = rgb.float().clamp(0, 1)
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)   # undo the sRGB gamma
    xyz = torch.einsum("ij,bjhw->bihw", _RGB_TO_XYZ.to(rgb.device), linear) / _WHITE_D65.to(rgb.device)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-8) ** (1 / 3), 7.787 * xyz + 16 / 116)
    L = 116 * f[:, 1:2] - 16
    a = 500 * (f[:, 0:1] - f[:, 1:2])
    b = 200 * (f[:, 1:2] - f[:, 2:3])
    return torch.cat([L, a, b], dim=1)


def lab_to_rgb(lab):
    """The inverse of rgb_to_lab. Colors a screen cannot show are clipped to 0..1."""
    lab = lab.float()
    fy = (lab[:, 0:1] + 16) / 116
    f = torch.cat([fy + lab[:, 1:2] / 500, fy, fy - lab[:, 2:3] / 200], dim=1)
    xyz = torch.where(f > 0.2068966, f ** 3, (f - 16 / 116) / 7.787).clamp(min=0) * _WHITE_D65.to(lab.device)
    linear = torch.einsum("ij,bjhw->bihw", _XYZ_TO_RGB.to(lab.device), xyz).clamp(0, 1)
    rgb = torch.where(linear > 0.0031308, 1.055 * linear.clamp(min=0.0031308) ** (1 / 2.4) - 0.055, 12.92 * linear)
    return rgb.clamp(0, 1)
