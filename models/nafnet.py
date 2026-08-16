import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2

class SimplifiedChannelAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(c, c, 1, 1, 0, bias=True)

    def forward(self, x):
        out = self.avg_pool(x)
        out = self.conv(out)
        return x * out

class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layer_norm = nn.LayerNorm(c)
        self.conv1 = nn.Conv2d(c, c * 2, 1, 1, 0, bias=True)
        self.dwconv = nn.Conv2d(c * 2, c * 2, 3, 1, 1, groups=c * 2, bias=True)
        self.sg = SimpleGate()
        self.sca = SimplifiedChannelAttention(c)
        self.conv2 = nn.Conv2d(c, c, 1, 1, 0, bias=True)
        
        self.norm2 = nn.LayerNorm(c)
        self.conv3 = nn.Conv2d(c, c * 2, 1, 1, 0, bias=True)
        self.conv4 = nn.Conv2d(c, c, 1, 1, 0, bias=True)
        
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, x):
        # LayerNorm expects (B, H, W, C) so we permute
        b, c, h, w = x.shape
        out = x.permute(0, 2, 3, 1)
        out = self.layer_norm(out)
        out = out.permute(0, 3, 1, 2)
        
        out = self.conv1(out)
        out = self.dwconv(out)
        out = self.sg(out)
        out = self.sca(out)
        out = self.conv2(out)
        
        x = x + out * self.beta
        
        out = x.permute(0, 2, 3, 1)
        out = self.norm2(out)
        out = out.permute(0, 3, 1, 2)
        out = self.conv3(out)
        out = self.sg(out)
        out = self.conv4(out)
        
        x = x + out * self.gamma
        return x

class NAFNet(nn.Module):
    """
    Nonlinear Activation Free Network (NAFNet)
    Tailored for high-speed wafer image restoration.
    """
    def __init__(self, in_c=1, out_c=1, width=32, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 1], dec_blk_nums=[1, 1, 1, 1]):
        super().__init__()
        
        self.intro = nn.Conv2d(in_c, width, 3, 1, 1, bias=True)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, 2, 2))
            chan = chan * 2
            
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        
        for num in dec_blk_nums:
            self.ups.append(nn.Sequential(
                nn.Conv2d(chan, chan * 2, 1, bias=False),
                nn.PixelShuffle(2)
            ))
            chan = chan // 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            
        self.ending = nn.Conv2d(width, out_c, 3, 1, 1, bias=True)

    def forward(self, x):
        x = self.intro(x)
        encs = []
        
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)
            
        x = self.middle_blks(x)
        
        for decoder, up, enc_skip in zip(self.decoders, self.ups, encs[::-1]):
            x = up(x)
            x = x + enc_skip
            x = decoder(x)
            
        x = self.ending(x)
        return x
