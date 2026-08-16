import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """
    Robust L1 loss variant. Better than MSE for sparse, 
    high-contrast semiconductor defect features.
    eps prevents gradient explosion near zero.
    """
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        return torch.mean(torch.sqrt(diff * diff + self.eps ** 2))


class EdgeLoss(nn.Module):
    """
    Sobel gradient loss — penalises blurry edges.
    Critical for preserving sub-pixel semiconductor circuit patterns.
    Numerically stable in float16 (only L1, no squares or logs).
    """
    def __init__(self):
        super().__init__()
        kx = torch.Tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]])
        ky = torch.Tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]])
        self.register_buffer('kx', kx)
        self.register_buffer('ky', ky)

    def forward(self, x, y):
        gx_pred = F.conv2d(x, self.kx, padding=1)
        gy_pred = F.conv2d(x, self.ky, padding=1)
        gx_gt   = F.conv2d(y, self.kx, padding=1)
        gy_gt   = F.conv2d(y, self.ky, padding=1)
        return F.l1_loss(gx_pred, gx_gt) + F.l1_loss(gy_pred, gy_gt)


class FrequencyLoss(nn.Module):
    """
    FFT-based frequency domain loss. 
    Encourages the model to learn high-frequency content (sharp edges, fine patterns)
    that spatial pixel losses tend to underweight.
    Numerically safe — operates on magnitude spectrum in float32.
    """
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred, target):
        # Cast to float32 explicitly — FFT is always fp32 safe
        pred_f   = torch.fft.rfft2(pred.float(), norm='ortho')
        target_f = torch.fft.rfft2(target.float(), norm='ortho')
        # Safe magnitude calculation to prevent NaN gradients near zero
        pred_mag   = torch.sqrt(pred_f.real**2 + pred_f.imag**2 + 1e-8)
        target_mag = torch.sqrt(target_f.real**2 + target_f.imag**2 + 1e-8)
        return F.l1_loss(pred_mag, target_mag) * self.loss_weight


class CombinedLoss(nn.Module):
    """
    Triple loss: Charbonnier (pixel) + EdgeLoss (spatial gradient) + FrequencyLoss (FFT).

    Why this combination:
    - Charbonnier: stable pixel accuracy — drives raw PSNR
    - EdgeLoss:    Sobel gradients — keeps circuit edge sharpness
    - FrequencyLoss: FFT magnitude — recovers fine textures that pixel losses blur out

    All three are numerically stable in AMP (float16/float32 mixed precision).
    """
    def __init__(self, alpha=0.01, beta=0.01):
        super().__init__()
        self.char  = CharbonnierLoss()
        self.edge  = EdgeLoss()
        self.freq  = FrequencyLoss()
        self.alpha = alpha   # edge loss weight
        self.beta  = beta    # frequency loss weight

    def forward(self, pred, target):
        char_l = self.char(pred, target)
        edge_l = self.edge(pred, target)
        freq_l = self.freq(pred, target)
        return char_l + self.alpha * edge_l + self.beta * freq_l
