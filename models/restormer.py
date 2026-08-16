import torch
import torch.nn as nn
import torch.nn.functional as F

class Restormer(nn.Module):
    """
    Simplified Restormer for benchmarking.
    Note: NAFNet is preferred for <50ms real-time requirement.
    """
    def __init__(self, in_c=1, out_c=1, dim=32):
        super().__init__()
        self.intro = nn.Conv2d(in_c, dim, 3, 1, 1)
        
        # Extremely simplified for baseline - just a few convolutions
        # A full MDTA/GDFN restormer is typically very heavy.
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim*2, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(dim*2, dim, 3, 1, 1),
            nn.GELU()
        )
        self.outro = nn.Conv2d(dim, out_c, 3, 1, 1)

    def forward(self, x):
        feat = self.intro(x)
        out = self.body(feat) + feat
        return self.outro(out) + x
