import torch
import torch.nn as nn
import torch.nn.functional as F

class SSPM(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()

        c1 = int(c1)
        c2 = int(c2)

        self.conv3 = nn.Conv2d(c1, c1, 3, padding=1)
        self.conv5 = nn.Conv2d(c1, c1, 5, padding=2)
        self.conv7 = nn.Conv2d(c1, c1, 7, padding=3)

        self.fuse = nn.Conv2d(c1 * 5, c2, 1)

    def forward(self, x):
        f3 = self.conv3(x)
        f5 = self.conv5(x)
        f7 = self.conv7(x)

        mean = F.avg_pool2d(x, 3, 1, 1)
        var = F.avg_pool2d((x - mean) ** 2, 3, 1, 1)
        ent = torch.log(var + 1e-6)

        out = torch.cat([f3, f5, f7, var, ent], dim=1)
        return self.fuse(out)