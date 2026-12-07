"""Denoise one test photo and print the PSNR before and after."""
import argparse

import numpy as np
import torch

import data as D
import metrics as M
from model import DenoiseCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0, help="row of the BSD500 test split")
    ap.add_argument("--sigma", type=int, default=25)
    ap.add_argument("--ckpt", default="ckpt.pt")
    ap.add_argument("--save", default="", help="optional path to write a PNG of the result")
    args = ap.parse_args()

    model = DenoiseCNN()
    model.load_state_dict(torch.load(args.ckpt))
    model.eval()

    clean = D.load_split("test")[args.index]
    noisy = D.add_gaussian_noise(clean, args.sigma, np.random.default_rng(0))
    x = torch.tensor(noisy.transpose(2, 0, 1)[None], dtype=torch.float32)
    with torch.no_grad():
        den = model(x)[0].numpy().transpose(1, 2, 0)

    print(f"test photo {args.index}, sigma {args.sigma}")
    print(f"  noisy    PSNR {M.psnr(noisy, clean):5.2f} dB  SSIM {M.ssim(noisy, clean):.3f}")
    print(f"  denoised PSNR {M.psnr(den, clean):5.2f} dB  SSIM {M.ssim(den, clean):.3f}")

    if args.save:
        from PIL import Image
        Image.fromarray((np.clip(den, 0, 1) * 255).astype(np.uint8)).save(args.save)
        print("  wrote", args.save)


if __name__ == "__main__":
    main()
