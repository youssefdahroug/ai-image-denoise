"""Build the demo card for Day 13: denoising results, visuals and training curve."""
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data as D
import metrics as M
from model import DenoiseCNN

BG = "#0b0f14"
FG = "#d8e3ea"
ACC = "#3ddc97"
ACC2 = "#5aa9ff"
MUTED = "#7b8b99"
SIGMA = 25
N_DEMO = 40


def predictions(limit=N_DEMO, cache="demo_preds.npz"):
    """Denoise the first `limit` test images once and cache them."""
    if os.path.exists(cache):
        z = np.load(cache)
        return z["clean"], z["noisy"], z["denoised"]
    model = DenoiseCNN()
    model.load_state_dict(torch.load("ckpt.pt"))
    model.eval()
    all_test = D.load_split("test")
    shape = max({im.shape for im in all_test}, key=lambda sh: sum(im.shape == sh for im in all_test))
    test = [im for im in all_test if im.shape == shape][:limit]
    rng = np.random.default_rng(99)
    clean, noisy, den = [], [], []
    with torch.no_grad():
        for im in test:
            n = D.add_gaussian_noise(im, SIGMA, rng)
            x = torch.tensor(n.transpose(2, 0, 1)[None], dtype=torch.float32)
            y = model(x)[0].numpy().transpose(1, 2, 0)
            clean.append(im)
            noisy.append(n)
            den.append(np.clip(y, 0.0, 1.0))
    clean, noisy, den = np.stack(clean), np.stack(noisy), np.stack(den)
    np.savez(cache, clean=clean, noisy=noisy, denoised=den)
    return clean, noisy, den


def main():
    base = json.load(open("results_baselines.json"))
    cnn = json.load(open("results_cnn.json"))
    clean, noisy, den = predictions()

    plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                         "axes.labelcolor": FG, "xtick.color": MUTED, "ytick.color": FG,
                         "axes.edgecolor": "#22303c"})
    fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)

    fig.text(0.055, 0.955, "Removing camera noise with a small CNN",
             fontsize=22, color=FG, weight="bold")
    fig.text(0.055, 0.917, "BSDS500  ·  200 training photos  ·  200 test photos  ·  "
                           "Gaussian noise sigma 25  ·  RGB",
             fontsize=11.5, color=MUTED)
    fig.text(0.055, 0.888, "38,755 parameters trained from scratch on 32x32 crops, "
                           "900 steps, one CPU core",
             fontsize=11.5, color=MUTED)

    # ---- model comparison -------------------------------------------------
    ax = fig.add_axes([0.235, 0.575, 0.31, 0.265])
    ax.set_facecolor(BG)
    rows = [
        ("Noisy input", base["noisy"]["psnr"], MUTED),
        ("Median 5x5", base["median_5x5"]["psnr"], ACC2),
        ("Median 3x3", base["median_3x3"]["psnr"], ACC2),
        ("Gaussian blur 1.0", base["gaussian_blur_1.0"]["psnr"], ACC2),
        ("This CNN", cnn["test"]["psnr"], ACC),
    ]
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    bars = ax.barh(names, vals, color=cols, height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 0.25, b.get_y() + b.get_height() / 2, f"{v:.2f} dB",
                va="center", fontsize=10.5, color=FG)
    ax.set_xlim(18, 32)
    ax.set_title("PSNR on the 200 test photos", fontsize=13, color=FG, loc="left", pad=10)
    ax.grid(axis="x", color="#1b2731", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", labelsize=10.5, length=0)

    # ---- training curve ---------------------------------------------------
    ax2 = fig.add_axes([0.63, 0.575, 0.32, 0.265])
    ax2.set_facecolor(BG)
    hist = cnn["history"]
    steps = [h["step"] for h in hist]
    vp = [h["val_psnr"] for h in hist]
    ax2.plot(steps, vp, color=ACC, linewidth=2.2, marker="o", markersize=4)
    ax2.axhline(base["gaussian_blur_1.0"]["psnr"], color=ACC2, linewidth=1.2, linestyle="--")
    ax2.text(steps[-1], base["gaussian_blur_1.0"]["psnr"] + 0.14, "best classical filter",
             fontsize=9.5, color=ACC2, ha="right")
    ax2.axhline(base["noisy"]["psnr"], color=MUTED, linewidth=1.2, linestyle=":")
    ax2.text(steps[-1], base["noisy"]["psnr"] + 0.6, "noisy input", fontsize=9.5,
             color=MUTED, ha="right")
    ax2.set_xlabel("training step", fontsize=10)
    ax2.set_ylabel("validation PSNR (dB)", fontsize=10)
    ax2.set_title("Validation PSNR while training", fontsize=13,
                  color=FG, loc="left", pad=10)
    ax2.grid(color="#1b2731", linewidth=0.8)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.tick_params(labelsize=9.5, length=0)

    # ---- visual crop ------------------------------------------------------
    idx = 3
    y0, x0, h, w = 74, 148, 122, 176
    crops = [("noisy", noisy[idx, y0:y0 + h, x0:x0 + w], base["noisy"]["psnr"]),
             ("denoised", den[idx, y0:y0 + h, x0:x0 + w],
              M.psnr(den[idx], clean[idx])),
             ("clean", clean[idx, y0:y0 + h, x0:x0 + w], None)]
    for i, (label, crop, p) in enumerate(crops):
        axc = fig.add_axes([0.055 + i * 0.152, 0.155, 0.145, 0.245])
        axc.imshow(np.clip(crop, 0, 1), interpolation="nearest")
        axc.set_xticks([])
        axc.set_yticks([])
        for s in axc.spines.values():
            s.set_color("#22303c")
        title = label if p is None else f"{label}  {p:.1f} dB"
        axc.set_title(title, fontsize=10.5, color=ACC if label == "denoised" else FG, pad=5)
    fig.text(0.055, 0.44, "Same crop of one test photo, sigma 25", fontsize=12.5,
             color=FG)

    # ---- per-image gains --------------------------------------------------
    ax3 = fig.add_axes([0.60, 0.135, 0.35, 0.26])
    ax3.set_facecolor(BG)
    gains = [M.psnr(d, c) - M.psnr(n, c) for d, n, c in zip(den, noisy, clean)]
    ax3.bar(range(len(gains)), gains, color=ACC, width=0.75)
    ax3.set_xlabel(f"test photo ({len(gains)} of the 200)", fontsize=10)
    ax3.set_ylim(0, max(gains) * 1.35)
    ax3.set_ylabel("PSNR gain over noisy (dB)", fontsize=10)
    ax3.set_title("Every photo improves", fontsize=13, color=FG, loc="left", pad=10)
    ax3.grid(axis="y", color="#1b2731", linewidth=0.8)
    ax3.set_axisbelow(True)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)
    ax3.tick_params(labelsize=9.5, length=0)
    ax3.text(0.99, 0.96, f"mean +{np.mean(gains):.1f} dB   min +{np.min(gains):.1f} dB",
             transform=ax3.transAxes, fontsize=10, color=MUTED, ha="right", va="top")

    fig.text(0.055, 0.045,
             f"Test PSNR {cnn['test']['psnr']:.2f} dB / SSIM {cnn['test']['ssim']:.3f}   vs   "
             f"noisy {base['noisy']['psnr']:.2f} dB / {base['noisy']['ssim']:.3f}   and   "
             f"best classical filter {base['gaussian_blur_1.0']['psnr']:.2f} dB / "
             f"{base['gaussian_blur_1.0']['ssim']:.3f}",
             fontsize=10.5, color=MUTED)

    fig.savefig("demo.png", facecolor=BG)
    print("saved demo.png")


if __name__ == "__main__":
    main()
