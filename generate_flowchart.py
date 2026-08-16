"""
generate_flowchart.py
Generates a clean, readable end-to-end system flowchart for LayerWise NAFNet.
Run: python generate_flowchart.py
Output: assets/system_flowchart.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import os

os.makedirs('assets', exist_ok=True)

# ── Canvas ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 26))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 16)
ax.set_ylim(0, 26)
ax.axis('off')
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')

# ── Palette ─────────────────────────────────────────────────────────────────
BG   = '#0d1117'
P_BLUE   = '#1c3d6e'
P_PURPLE = '#3a1f6e'
P_GREEN  = '#1a3d1a'
P_ORANGE = '#4d2e0e'
P_TEAL   = '#0e3440'
P_GRAY   = '#1c1c2e'

B_BLUE   = '#58a6ff'
B_GREEN  = '#3fb950'
B_ORANGE = '#f0883e'
B_PURPLE = '#bc8cff'
B_RED    = '#ff7b72'
B_TEAL   = '#56d4dd'

TXT_MAIN = '#e6edf3'
TXT_SUB  = '#8b949e'


# ── Helper functions ────────────────────────────────────────────────────────
def draw_box(cx, cy, w, h, face, edge, lw=1.5, radius=0.18):
    rect = FancyBboxPatch((cx - w/2, cy - h/2), w, h,
                          boxstyle=f"round,pad=0.04,rounding_size={radius}",
                          facecolor=face, edgecolor=edge, linewidth=lw, zorder=3)
    ax.add_patch(rect)

def title(cx, cy, text, size=10, color=TXT_MAIN, bold=True):
    ax.text(cx, cy, text, fontsize=size, color=color,
            ha='center', va='center', fontweight='bold' if bold else 'normal', zorder=4)

def sub(cx, cy, text, size=8, color=TXT_SUB):
    ax.text(cx, cy, text, fontsize=size, color=color,
            ha='center', va='center', zorder=4, style='italic')

def arrow_down(cx, y1, y2, color=B_BLUE, lw=1.6):
    ax.annotate('', xy=(cx, y2), xytext=(cx, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw, mutation_scale=12), zorder=2)

def arrow_h(x1, x2, cy, color=B_BLUE, lw=1.4):
    ax.annotate('', xy=(x2, cy), xytext=(x1, cy),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw, mutation_scale=11), zorder=2)

def section_label(x, y, text, color):
    ax.text(x, y, text, fontsize=8, color=color, ha='left', va='center',
            fontweight='bold', alpha=0.75, zorder=4)

def hrule(y, color='#21262d', lw=0.8):
    ax.axhline(y, color=color, linewidth=lw, zorder=1)


# ══════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════
ax.text(8, 25.6, 'End-to-End System Flowchart — LayerWise NAFNet',
        fontsize=14, color=TXT_MAIN, ha='center', va='center', fontweight='bold', zorder=5)
ax.text(8, 25.2, 'SSTP Crusaders  |  SEMICON India Hackathon 2026  |  KLA Track  |  Best PSNR: 75.39 dB',
        fontsize=9, color=TXT_SUB, ha='center', va='center', zorder=5)
hrule(24.9)

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — INPUT
# ══════════════════════════════════════════════════════════════════════════
section_label(0.3, 24.6, '① INPUT', B_BLUE)

draw_box(4.2, 24.0, 6.0, 0.9, P_BLUE, B_BLUE, lw=2)
title(4.2, 24.15, 'Noisy Low-Resolution Wafer Scan', 10, B_BLUE)
sub(4.2, 23.83, '128 × 128 px  |  Grayscale  |  Poisson + Gaussian noise', 8)

draw_box(11.8, 24.0, 6.0, 0.9, P_GRAY, B_BLUE, lw=1.3)
title(11.8, 24.15, 'Ground Truth (Training only)', 10, TXT_MAIN)
sub(11.8, 23.83, '256 × 256 px  |  Clean  |  Paired with each LR image', 8)

ax.annotate('', xy=(10.5, 24.0), xytext=(7.2, 24.0),
            arrowprops=dict(arrowstyle='<->', color=B_ORANGE, lw=1.2, mutation_scale=10), zorder=2)
ax.text(8.85, 24.12, 'paired', fontsize=7.5, color=B_ORANGE, ha='center', zorder=4)

arrow_down(4.2, 23.55, 23.1)
hrule(22.9)

# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — DATA LOADER
# ══════════════════════════════════════════════════════════════════════════
section_label(0.3, 22.65, '② DATA LOADING & AUGMENTATION', B_TEAL)

draw_box(8, 22.3, 12, 0.8, P_TEAL, B_TEAL, lw=1.5)
title(8, 22.46, 'UniversalRestorationDataset', 10, B_TEAL)
sub(8, 22.15, 'Auto-detects folder layout  •  Random 128 px crop  •  8-way augment (4 rotations × 2 flips)  •  Normalise to [0, 1]', 8)

arrow_down(8, 21.9, 21.5)
hrule(21.3)

# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — NETWORK ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════
section_label(0.3, 21.1, '③ LAYERWISE NAFNET ARCHITECTURE  (43.09M params)', B_BLUE)

# --- Intro Conv ---
draw_box(8, 20.75, 8, 0.65, '#162a4a', B_BLUE)
title(8, 20.75, 'Intro Conv  3×3  |  1 ch → 64 ch', 9.5)
arrow_down(8, 20.42, 20.1)

# --- Encoder stages ---
enc = [
    ('ENCODER  Stage 1', '2 × NAFBlock(64)  +  LayerWise Recalibration gate  →  down to 128 ch', 19.75),
    ('ENCODER  Stage 2', '2 × NAFBlock(128)  +  LayerWise Recalibration gate  →  down to 256 ch', 18.95),
    ('ENCODER  Stage 3', '4 × NAFBlock(256)  +  LayerWise Recalibration gate  →  down to 512 ch', 18.15),
    ('ENCODER  Stage 4', '8 × NAFBlock(512)  +  LayerWise Recalibration gate  →  down to 1024 ch', 17.35),
]
for t, s, cy in enc:
    draw_box(8, cy, 12, 0.65, P_BLUE, B_BLUE, lw=1.4)
    title(8, cy + 0.14, t, 9.5, '#79c0ff')
    sub(8, cy - 0.14, s, 7.8)
    if cy > 17.35:
        arrow_down(8, cy - 0.33, cy - 0.62)

# Skip connection bracket
for cy in [19.75, 18.95, 18.15, 17.35]:
    ax.plot([14.15, 14.5, 14.5], [cy + 0.32, cy + 0.32, cy - 0.32],
            color=B_ORANGE, lw=0.9, linestyle='--', zorder=2, alpha=0.7)
ax.text(14.6, 18.55, 'skip\nconn.', fontsize=7, color=B_ORANGE,
        ha='left', va='center', zorder=4, alpha=0.85)

# Annotation callout: LayerWise Recalibration
draw_box(2.2, 18.55, 3.5, 1.6, '#16151f', '#555', lw=0.9, radius=0.12)
ax.text(2.2, 19.3, 'LayerWiseRecalibration', fontsize=8, color=TXT_MAIN,
        ha='center', va='center', fontweight='bold', zorder=4)
for i, line in enumerate([
    'AdaptiveAvgPool2d(1)',
    '→ Conv1×1  →  GELU',
    '→ Conv1×1  →  Sigmoid',
    'Output: X × gate(X)',
]):
    ax.text(2.2, 19.0 - i * 0.22, line, fontsize=7.2, color=TXT_SUB, ha='center', zorder=4)
ax.annotate('', xy=(2.0, 19.75), xytext=(1.95, 19.35),
            arrowprops=dict(arrowstyle='->', color='#555', lw=0.8), zorder=2)

# --- Bottleneck ---
arrow_down(8, 17.02, 16.7)
draw_box(8, 16.37, 12, 0.65, P_PURPLE, B_PURPLE, lw=2)
title(8, 16.52, 'BOTTLENECK', 10.5, B_PURPLE)
sub(8, 16.22, '2 × NAFBlock(1024)  +  LayerWise Recalibration  |  Maximum receptive field — global context', 8)
arrow_down(8, 16.04, 15.72)

# --- Decoder stages ---
dec = [
    ('DECODER  Stage 4', 'PixelShuffle(2) up  +  Skip-add  +  2 × NAFBlock(512)', 15.37),
    ('DECODER  Stage 3', 'PixelShuffle(2) up  +  Skip-add  +  2 × NAFBlock(256)', 14.57),
    ('DECODER  Stage 2', 'PixelShuffle(2) up  +  Skip-add  +  2 × NAFBlock(128)', 13.77),
    ('DECODER  Stage 1', 'PixelShuffle(2) up  +  Skip-add  +  2 × NAFBlock(64)',  12.97),
]
for t, s, cy in dec:
    draw_box(8, cy, 12, 0.65, P_GREEN, B_GREEN, lw=1.4)
    title(8, cy + 0.14, t, 9.5, '#56d364')
    sub(8, cy - 0.14, s, 7.8)
    if cy > 12.97:
        arrow_down(8, cy - 0.33, cy - 0.62, color=B_GREEN)

# --- SR Head ---
arrow_down(8, 12.64, 12.32, color=B_GREEN)
draw_box(8, 11.97, 10, 0.65, '#0e2e14', B_GREEN, lw=2)
title(8, 12.12, 'Super-Resolution Head', 10, B_GREEN)
sub(8, 11.83, 'Conv(64 → 256)  +  PixelShuffle(2)  +  EndingConv(→ 1 ch)   |   128×128 → 256×256', 8)

hrule(11.5)

# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — LOSS FUNCTION (training path)
# ══════════════════════════════════════════════════════════════════════════
section_label(0.3, 11.25, '④ LOSS COMPUTATION  (training only)', B_ORANGE)

arrow_down(8, 11.65, 11.3, color=B_ORANGE)

draw_box(3.2, 10.85, 4.8, 0.75, P_ORANGE, B_ORANGE)
title(3.2, 11.0, 'Charbonnier Loss', 9.5, B_ORANGE)
sub(3.2, 10.72, 'sqrt((pred−gt)² + ε²)\nPixel accuracy → drives PSNR', 7.8)

draw_box(8.0, 10.85, 4.8, 0.75, P_ORANGE, B_ORANGE)
title(8.0, 11.0, 'Sobel Edge Loss  (×0.01)', 9.5, B_ORANGE)
sub(8.0, 10.72, 'L1 on Sobel gradient maps\nEdge sharpness', 7.8)

draw_box(12.8, 10.85, 4.8, 0.75, P_ORANGE, B_ORANGE)
title(12.8, 11.0, 'FFT Frequency Loss  (×0.01)', 9.5, B_ORANGE)
sub(12.8, 10.72, 'L1 on rfft2 magnitude\nHigh-freq texture recovery', 7.8)

arrow_down(8, 10.47, 10.12, color=B_ORANGE)

draw_box(8, 9.80, 13, 0.55, '#2d1a06', B_ORANGE, lw=2)
title(8, 9.80,
      'Total = Charbonnier  +  0.01 × Sobel  +  0.01 × FFT   →   AMP backprop   →   AdamW weight update',
      9, B_ORANGE)

hrule(9.4)

# ══════════════════════════════════════════════════════════════════════════
# STEP 5 — CHECKPOINT
# ══════════════════════════════════════════════════════════════════════════
section_label(0.3, 9.2, '⑤ CHECKPOINT MANAGEMENT', B_GREEN)

arrow_down(8, 9.52, 9.22, color=B_GREEN)

draw_box(4.5, 8.82, 6.5, 0.7, P_GREEN, B_GREEN, lw=1.8)
title(4.5, 8.97, 'Best PSNR Checkpoint', 9.5, B_GREEN)
sub(4.5, 8.68, 'nafnet_layerwise_best.pth\nSaved when avg. epoch PSNR improves', 7.8)

draw_box(11.5, 8.82, 6.5, 0.7, P_GRAY, B_ORANGE, lw=1.4)
title(11.5, 8.97, 'CosineAnnealingWarmRestarts', 9.5, B_ORANGE)
sub(11.5, 8.68, 'T₀=10, T_mult=2\nRestarts at Epoch 11 & 31 → escape local minima', 7.8)

hrule(8.32)

# ══════════════════════════════════════════════════════════════════════════
# STEP 6 — INFERENCE ENGINE
# ══════════════════════════════════════════════════════════════════════════
section_label(0.3, 8.1, '⑥ PRODUCTION INFERENCE ENGINE', B_PURPLE)

arrow_down(8, 8.45, 8.12, color=B_PURPLE)

draw_box(3.0, 7.62, 4.6, 0.75, '#1f0e35', B_PURPLE)
title(3.0, 7.78, 'Auto Format Detection', 9.5, B_PURPLE)
sub(3.0, 7.49, '.npy / .png / .tif\n8-bit or 16-bit auto-norm', 7.8)

draw_box(8.0, 7.62, 4.6, 0.75, '#1f0e35', B_PURPLE)
title(8.0, 7.78, 'Sliding Window Tiling', 9.5, B_PURPLE)
sub(8.0, 7.49, '128 px tiles, 16 px overlap\nHanning cosine blend — no seams', 7.8)

draw_box(13.0, 7.62, 4.6, 0.75, '#1f0e35', B_PURPLE)
title(13.0, 7.78, '8× Test-Time Augment.', 9.5, B_PURPLE)
sub(13.0, 7.49, '4 rotations × 2 flips\nAverage → +0.3 dB PSNR', 7.8)

arrow_down(8, 7.24, 6.92, color=B_PURPLE)

draw_box(8, 6.6, 13, 0.55, '#160e25', B_PURPLE, lw=2)
title(8, 6.6, 'evaluate.py  —  probes model for SR scale  →  tiles image  →  cosine-blends output tiles', 9, B_PURPLE)

hrule(6.22)

# ══════════════════════════════════════════════════════════════════════════
# STEP 7 — OUTPUT
# ══════════════════════════════════════════════════════════════════════════
section_label(0.3, 6.0, '⑦ FINAL OUTPUT', B_GREEN)

arrow_down(8, 6.35, 6.02, color=B_GREEN)

draw_box(4.5, 5.55, 6.0, 0.75, P_GREEN, B_GREEN, lw=2)
title(4.5, 5.70, 'Restored Image  (.npy)', 10, B_GREEN)
sub(4.5, 5.42, '256 × 256 px  |  uint8  |  Hackathon evaluation format', 8)

draw_box(11.5, 5.55, 6.0, 0.75, '#0e2e14', B_GREEN, lw=1.5)
title(11.5, 5.70, 'Visual Preview  (.png)', 10, B_GREEN)
sub(11.5, 5.42, '256 × 256 px  |  Side-by-side noisy vs. clean', 8)

hrule(5.02)

# ══════════════════════════════════════════════════════════════════════════
# KEY METRICS SUMMARY BAR
# ══════════════════════════════════════════════════════════════════════════
draw_box(8, 4.5, 15.4, 0.9, '#161b22', B_BLUE, lw=2)
ax.text(2.0, 4.72, 'Model:', fontsize=8.5, color=TXT_SUB, ha='left', zorder=4)
ax.text(2.0, 4.48, 'LayerWise NAFNet  |  43.09M params', fontsize=8.5, color=TXT_MAIN, ha='left', fontweight='bold', zorder=4)
ax.text(8.0, 4.72, 'Best PSNR:', fontsize=8.5, color=TXT_SUB, ha='center', zorder=4)
ax.text(8.0, 4.48, '75.39 dB  at Epoch 48 / 50', fontsize=8.5, color=B_GREEN, ha='center', fontweight='bold', zorder=4)
ax.text(13.5, 4.72, 'Inference:', fontsize=8.5, color=TXT_SUB, ha='left', zorder=4)
ax.text(13.5, 4.48, '< 5 ms / image  |  GPU: T4 16GB', fontsize=8.5, color=TXT_MAIN, ha='left', fontweight='bold', zorder=4)

# ══════════════════════════════════════════════════════════════════════════
# LEGEND
# ══════════════════════════════════════════════════════════════════════════
legend_items = [
    (P_BLUE, B_BLUE, 'Encoder path'),
    (P_PURPLE, B_PURPLE, 'Bottleneck'),
    (P_GREEN, B_GREEN, 'Decoder / Output'),
    (P_ORANGE, B_ORANGE, 'Loss computation'),
    ('#1f0e35', B_PURPLE, 'Inference engine'),
]
lx = 0.6
for face, edge, label_text in legend_items:
    rect = FancyBboxPatch((lx, 3.7), 0.35, 0.22,
                          boxstyle="round,pad=0.02,rounding_size=0.05",
                          facecolor=face, edgecolor=edge, linewidth=1, zorder=3)
    ax.add_patch(rect)
    ax.text(lx + 0.45, 3.81, label_text, fontsize=7.5, color=TXT_SUB, va='center', zorder=4)
    lx += 2.8

ax.text(8, 3.3,
        'Orange dashed brackets on the right = skip connections fed from each encoder stage to its matching decoder stage.',
        fontsize=7.5, color=TXT_SUB, ha='center', va='center', zorder=4)

plt.savefig('assets/system_flowchart.png', dpi=150, bbox_inches='tight',
            facecolor=BG, pad_inches=0.15)
print("Saved: assets/system_flowchart.png")
