import torch
import torch.nn as nn
import torch.nn.functional as F
from .nafnet import NAFBlock


class LayerWiseRecalibration(nn.Module):
    """
    Per-scale adaptive channel recalibration.
    Unlike a global SE block, this operates independently at each encoder depth,
    letting the model learn which frequency bands carry speckle vs. Gaussian noise
    at that particular resolution level.
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid, channels, 1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.gate(x)


class LayerWiseNAFNet(nn.Module):
    """
    LayerWiseNAFNet — SSTP Crusaders, SEMICON India Hackathon 2026.

    Extends NAFNet with:
    1. Layer-wise recalibration at each encoder stage (handles scale-specific noise types).
    2. Integrated PixelShuffle 2x super-resolution in the final output block.
    3. Configurable width for model capacity tuning.
    """
    def __init__(
        self,
        in_c=1, out_c=1,
        width=64,                          # increased from 48 → more capacity
        middle_blk_num=2,                  # increased from 1
        enc_blk_nums=[2, 2, 4, 8],        # deeper encoder blocks
        dec_blk_nums=[2, 2, 2, 2],        # deeper decoder blocks
    ):
        super().__init__()

        self.intro = nn.Conv2d(in_c, width, 3, 1, 1, bias=True)

        self.encoders   = nn.ModuleList()
        self.downs      = nn.ModuleList()
        self.layer_recs = nn.ModuleList()   # Layer-wise recalibrations

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.layer_recs.append(LayerWiseRecalibration(chan))
            self.downs.append(nn.Conv2d(chan, chan * 2, 2, 2))
            chan *= 2

        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        self.middle_rec  = LayerWiseRecalibration(chan)

        self.decoders = nn.ModuleList()
        self.ups      = nn.ModuleList()

        for num in dec_blk_nums:
            # PixelShuffle upsampling — no checkerboard artefacts unlike bilinear
            self.ups.append(nn.Sequential(
                nn.Conv2d(chan, chan * 2, 1, bias=False),
                nn.PixelShuffle(2)
            ))
            chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))

        # Final 2x super-resolution: 128x128 → 256x256
        self.sr_up = nn.Sequential(
            nn.Conv2d(width, width * 4, 3, 1, 1, bias=False),
            nn.PixelShuffle(2)
        )
        self.ending = nn.Conv2d(width, out_c, 3, 1, 1, bias=True)

    def forward(self, x):
        x = self.intro(x)
        enc_skips = []

        for encoder, rec, down in zip(self.encoders, self.layer_recs, self.downs):
            x = encoder(x)
            x = rec(x)          # recalibrate at this scale
            enc_skips.append(x)
            x = down(x)

        x = self.middle_blks(x)
        x = self.middle_rec(x)

        for decoder, up, skip in zip(self.decoders, self.ups, reversed(enc_skips)):
            x = up(x)
            x = x + skip        # residual skip connection
            x = decoder(x)

        # 2x super-resolution head
        x = self.sr_up(x)
        x = self.ending(x)
        return x
