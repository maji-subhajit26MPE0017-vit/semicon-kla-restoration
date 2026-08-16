import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric

def calculate_psnr(img1, img2, data_range=1.0):
    """
    Calculate PSNR for PyTorch tensors (B, C, H, W)
    """
    mse = torch.mean((img1 - img2) ** 2, dim=[1, 2, 3])
    psnr = 10 * torch.log10((data_range ** 2) / (mse + 1e-8))
    return torch.mean(psnr).item()

def calculate_ssim(img1, img2, data_range=1.0):
    """
    Calculate SSIM. Moves tensors to CPU and uses scikit-image.
    """
    img1_np = img1.detach().cpu().numpy().transpose(0, 2, 3, 1)
    img2_np = img2.detach().cpu().numpy().transpose(0, 2, 3, 1)
    
    val = 0
    for i in range(img1_np.shape[0]):
        # data_range=1.0 for float32 images in [0, 1]
        val += ssim_metric(img1_np[i, ..., 0], img2_np[i, ..., 0], data_range=data_range)
    return val / img1_np.shape[0]

def calculate_mae(img1, img2):
    return torch.mean(torch.abs(img1 - img2)).item()
