import torch
import torch.nn as nn
import torch.nn.functional as F

class ResUNet(nn.Module):
    """
    Residual U-Net baseline for image restoration.
    """
    def __init__(self, in_c=1, out_c=1, features=32):
        super(ResUNet, self).__init__()
        self.encoder1 = self.res_block(in_c, features)
        self.pool1 = nn.MaxPool2d(2)
        self.encoder2 = self.res_block(features, features*2)
        self.pool2 = nn.MaxPool2d(2)
        self.encoder3 = self.res_block(features*2, features*4)
        self.pool3 = nn.MaxPool2d(2)
        
        self.bottleneck = self.res_block(features*4, features*8)
        
        self.upconv3 = nn.ConvTranspose2d(features*8, features*4, kernel_size=2, stride=2)
        self.decoder3 = self.res_block(features*8, features*4)
        self.upconv2 = nn.ConvTranspose2d(features*4, features*2, kernel_size=2, stride=2)
        self.decoder2 = self.res_block(features*4, features*2)
        self.upconv1 = nn.ConvTranspose2d(features*2, features, kernel_size=2, stride=2)
        self.decoder1 = self.res_block(features*2, features)
        
        self.final = nn.Conv2d(features, out_c, kernel_size=1)

    def res_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool1(e1))
        e3 = self.encoder3(self.pool2(e2))
        
        b = self.bottleneck(self.pool3(e3))
        
        d3 = self.upconv3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.decoder3(d3)
        
        d2 = self.upconv2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.decoder2(d2)
        
        d1 = self.upconv1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.decoder1(d1)
        
        # Residual connection over the whole network
        out = self.final(d1) + x
        return out
