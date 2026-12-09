import torch
import torch.nn as nn
import torch.nn.functional as F

class ACP(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()

        c1 = int(c1)
        c2 = int(c2)

        self.pool1 = nn.AdaptiveAvgPool2d(1)
        self.pool3 = nn.AdaptiveAvgPool2d(3)
        self.pool5 = nn.AdaptiveAvgPool2d(5)
        self.pool7 = nn.AdaptiveAvgPool2d(7)

        self.conv = nn.Conv2d(c1 * 4, c2, 1)

    def forward(self, x):
        size = x.shape[2:]

        p1 = F.interpolate(self.pool1(x), size=size, mode='bilinear', align_corners=False)
        p3 = F.interpolate(self.pool3(x), size=size, mode='bilinear', align_corners=False)
        p5 = F.interpolate(self.pool5(x), size=size, mode='bilinear', align_corners=False)
        p7 = F.interpolate(self.pool7(x), size=size, mode='bilinear', align_corners=False)

        out = torch.cat([p1, p3, p5, p7], dim=1)
        return self.conv(out)