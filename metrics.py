"""PSNR and SSIM, implemented here so the numbers do not depend on a library."""
import numpy as np
from scipy.ndimage import gaussian_filter


def psnr(a, b, data_range=1.0):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10(data_range ** 2 / mse)


def _ssim_channel(a, b, data_range=1.0, sigma=1.5):
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_a = gaussian_filter(a, sigma)
    mu_b = gaussian_filter(b, sigma)
    mu_a2, mu_b2, mu_ab = mu_a ** 2, mu_b ** 2, mu_a * mu_b
    var_a = gaussian_filter(a * a, sigma) - mu_a2
    var_b = gaussian_filter(b * b, sigma) - mu_b2
    cov = gaussian_filter(a * b, sigma) - mu_ab
    s = ((2 * mu_ab + c1) * (2 * cov + c2)) / ((mu_a2 + mu_b2 + c1) * (var_a + var_b + c2))
    return float(s.mean())


def ssim(a, b, data_range=1.0):
    """Mean SSIM over the three colour channels."""
    vals = [_ssim_channel(a[..., c], b[..., c], data_range) for c in range(a.shape[2])]
    return float(np.mean(vals))


def evaluate(preds, clean):
    """preds, clean: lists of images. Returns mean PSNR and mean SSIM."""
    ps = [psnr(p, c) for p, c in zip(preds, clean)]
    ss = [ssim(p, c) for p, c in zip(preds, clean)]
    return float(np.mean(ps)), float(np.mean(ss))
