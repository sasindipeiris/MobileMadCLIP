"""MadCLIP's MFCFC adapter, from CLIP/adapter_shared.py of MadCLIP (MIT, Copyright (c) 2024 MediaBrain-SJTU).

Only MFCFC is kept; the class itself is unchanged.
"""

from torch import nn


class MFCFC(nn.Module):
    """Tap features [L, B, C] -> (detection features, segmentation features), each [L, B, bottleneck]."""

    def __init__(self, c_in, bottleneck=768):
        super(MFCFC, self).__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(c_in, c_in, bias=False), nn.LeakyReLU(inplace=False)
        )
        self.norm1 = nn.InstanceNorm1d(c_in)
        self.fc2 = nn.Sequential(
            nn.Linear(c_in, bottleneck, bias=False), nn.LeakyReLU(inplace=False)
        )
        self.fc3 = nn.Sequential(
            nn.Linear(c_in, bottleneck, bias=False), nn.LeakyReLU(inplace=False)
        )

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm1(x)
        y = self.fc2(x)
        z = self.fc3(x)
        return y, z
