import os
import glob
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Universal Auto-Configuring Dataset Loader
# Team: SSTP Crusaders — SEMICON India Hackathon 2026
# ─────────────────────────────────────────────────────────────────────────────

def _load_image_file(path):
    """
    Load any image file (.npy, .png, .jpg, .tif, 8-bit or 16-bit) and
    return a float32 numpy array normalised to [0, 1].
    Handles grayscale and RGB.
    """
    if path.endswith('.npy'):
        arr = np.load(path)
    else:
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Cannot read image: {path}")

    arr = arr.astype(np.float32)

    # Normalise based on actual dtype range
    if arr.max() > 255.0:          # 16-bit (0-65535)
        arr /= 65535.0
    elif arr.max() > 1.0:          # 8-bit stored as float (0-255)
        arr /= 255.0
    # else already in [0,1]

    return arr


def _auto_detect_layout(root: Path):
    """
    Try multiple common dataset layouts and return (degraded_dir, clean_dir).
    clean_dir is None when running in test/inference-only mode.
    Supports:
      - KLA official:    root/NoisyLR + root/GT
      - Our synthetic:   root/degraded + root/clean
      - Nested train:    root/train/NoisyLR + root/train/GT
      - Single folder:   root/ (no paired GT — inference only)
    """
    candidates = [
        (root,           'NoisyLR', 'GT'),
        (root,           'degraded', 'clean'),
        (root,           'input',   'target'),
        (root,           'LR',      'HR'),
        (root / 'train', 'NoisyLR', 'GT'),
        (root / 'train', 'degraded', 'clean'),
    ]

    for base, deg_name, cln_name in candidates:
        deg_dir = base / deg_name
        cln_dir = base / cln_name
        if deg_dir.exists() and cln_dir.exists():
            return deg_dir, cln_dir

    # Fallback: treat root itself as the degraded folder (inference only)
    if root.exists():
        return root, None

    raise FileNotFoundError(f"No recognisable dataset structure found under: {root}")


class UniversalRestorationDataset(Dataset):
    """
    Auto-configuring dataset for image restoration.

    Automatically handles:
    - Any image format: .npy, .png, .jpg, .tif, 8/16-bit
    - Any value range:  0-1 float, 0-255 uint8, 0-65535 uint16
    - Any channel count: grayscale → kept as 1ch; RGB → kept as 3ch
    - Any resolution: random crop during training, full image during test
    - Any dataset layout: KLA (GT/NoisyLR), generic (clean/degraded), nested

    Args:
        data_dir:    Root directory of the dataset.
        is_train:    If True, applies augmentation and random cropping.
        patch_size:  Random crop size during training (both axes).
        augment:     Apply flip/rotate augmentation during training.
    """

    EXTENSIONS = ('*.npy', '*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp')

    def __init__(self, data_dir, is_train=True, patch_size=128, augment=True):
        super().__init__()
        self.is_train   = is_train
        self.patch_size = patch_size
        self.augment    = augment and is_train

        root = Path(data_dir)
        self.deg_dir, self.cln_dir = _auto_detect_layout(root)

        # Gather all degraded files
        self.deg_files = []
        for ext in self.EXTENSIONS:
            self.deg_files += glob.glob(str(self.deg_dir / ext))
        self.deg_files = sorted(set(self.deg_files))

        if len(self.deg_files) == 0:
            raise RuntimeError(f"No image files found under: {self.deg_dir}")

        # Probe channels from first image
        sample = _load_image_file(self.deg_files[0])
        self.channels = 1 if sample.ndim == 2 or sample.shape[-1] == 1 else 3

        print(f"[Dataset] Found {len(self.deg_files)} images | "
              f"Channels: {self.channels} | "
              f"Mode: {'train (patch_size={})'.format(patch_size) if is_train else 'test (full image)'} | "
              f"Layout: {self.deg_dir}")

    def __len__(self):
        return len(self.deg_files)

    def _to_tensor(self, arr):
        """HxW or HxWxC → CxHxW tensor."""
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]          # 1xHxW
        else:
            arr = arr.transpose(2, 0, 1)        # CxHxW
        return torch.from_numpy(arr.copy())

    def _random_crop(self, deg, cln):
        """Paired random crop with boundary clamping."""
        h_d, w_d = deg.shape[:2]
        h_c, w_c = cln.shape[:2]
        ps = self.patch_size

        # Degrade may be 2x smaller than clean (SR case)
        scale = h_c // h_d
        ps_d  = ps
        ps_c  = ps * scale

        # Random top-left in degraded space
        y = np.random.randint(0, max(1, h_d - ps_d))
        x = np.random.randint(0, max(1, w_d - ps_d))

        deg_patch = deg[y:y+ps_d, x:x+ps_d]
        cln_patch = cln[y*scale:(y+ps_d)*scale, x*scale:(x+ps_d)*scale]
        return deg_patch, cln_patch

    def _augment(self, deg, cln):
        """Paired augmentation: 4 rotations × 2 flips = 8 possibilities."""
        k = np.random.randint(4)
        deg = np.rot90(deg, k)
        cln = np.rot90(cln, k)
        if np.random.rand() > 0.5:
            deg = np.fliplr(deg)
            cln = np.fliplr(cln)
        return deg, cln

    def __getitem__(self, idx):
        deg_path = self.deg_files[idx]
        deg = _load_image_file(deg_path)

        # Load paired clean image if available
        if self.cln_dir is not None:
            fname = Path(deg_path).name
            cln_path = str(self.cln_dir / fname)
            cln = _load_image_file(cln_path)
        else:
            cln = deg.copy()

        # Random crop during training
        if self.is_train:
            deg, cln = self._random_crop(deg, cln)
            if self.augment:
                deg, cln = self._augment(deg, cln)

        return self._to_tensor(deg), self._to_tensor(cln)


# Keep old name as alias for backward compat with train.py
WaferDataset = UniversalRestorationDataset
