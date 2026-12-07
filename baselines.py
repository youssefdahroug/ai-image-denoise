"""Classical denoising baselines on the BSD500 test split, sigma 25."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter

import data as D
import metrics as M

SIGMA = 25


def main():
    rng = np.random.default_rng(1234)
    test = D.load_split("test")
    noisy = [D.add_gaussian_noise(im, SIGMA, rng) for im in test]
    out = {"sigma": SIGMA, "n_test_images": len(test), "channel": "RGB"}

    def record(name, preds):
        p, s = M.evaluate(preds, test)
        out[name] = {"psnr": round(p, 3), "ssim": round(s, 4)}
        print(f"{name:18s} PSNR {p:6.2f} dB  SSIM {s:.4f}")

    record("noisy", noisy)
    for sig in (0.6, 1.0, 1.5):
        record(f"gaussian_blur_{sig}", [gaussian_filter(x, sigma=(sig, sig, 0)) for x in noisy])
    for k in (3, 5):
        record(f"median_{k}x{k}", [median_filter(x, size=(k, k, 1)) for x in noisy])

    with open("results_baselines.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved results_baselines.json")


if __name__ == "__main__":
    main()
