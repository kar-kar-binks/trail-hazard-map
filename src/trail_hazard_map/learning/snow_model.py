

import torch
from torch import nn
from torch.nn import functional as F


RAW_BANDS = ("B02", "B03", "B04", "B08", "B11")


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels),
        nn.ReLU(inplace=True),
    )


class SnowUNet(nn.Module):
    def __init__(self, in_channels=len(RAW_BANDS)):
        super().__init__()
        self.encoder1 = conv_block(in_channels, 16)
        self.encoder2 = conv_block(16, 32)
        self.center = conv_block(32, 64)
        self.decoder2 = conv_block(64 + 32, 32)
        self.decoder1 = conv_block(32 + 16, 16)
        self.head = nn.Conv2d(16, 2, 1)

    def forward(self, image):
        fine = self.encoder1(image)
        coarse = self.encoder2(F.max_pool2d(fine, 2))
        center = self.center(F.max_pool2d(coarse, 2))
        up = F.interpolate(center, size=coarse.shape[-2:], mode="bilinear", align_corners=False)
        up = self.decoder2(torch.cat((up, coarse), dim=1))
        up = F.interpolate(up, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.decoder1(torch.cat((up, fine), dim=1)))
