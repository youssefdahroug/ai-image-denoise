# Image Denoising with a Small CNN

Removing camera noise from photographs: a 38,755-parameter residual CNN trained from scratch on 200 photos, on one CPU core.

The interesting part is the margin over the classical filters. Gaussian blur and a median filter buy back about 5 dB over the noisy image; this network buys back about 9 dB, and unlike a blur it keeps the edges.

## Results (sigma 25, RGB, 200 BSDS500 test photos)

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Noisy input | 20.54 | 0.383 |
| Median 5x5 | 24.48 | 0.599 |
| Median 3x3 | 24.96 | 0.582 |
| Gaussian blur, sigma 1.5 | 25.01 | 0.679 |
| Gaussian blur, sigma 0.6 | 25.40 | 0.593 |
| Gaussian blur, sigma 1.0 (best classical) | 26.01 | 0.691 |
| **Residual CNN, 38,755 params** | **29.18** | **0.806** |

On the 40 test photos shown in the demo card, every single one improves, by +6.3 dB at worst and +8.6 dB on average.

![demo](demo.png)

## Dataset

[BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) — 500 natural photographs, split 200 train / 100 val / 200 test as published. Images are 321x481 or 481x321.

Noise is additive Gaussian with sigma 25 on the 0-255 scale, the standard denoising benchmark setting, applied to the RGB image and clipped to [0, 1].

```bash
curl -L -o bsds500.tgz "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
tar xzf bsds500.tgz
```

## How it works

**Baselines** (`baselines.py`): Gaussian blur at three widths and median filters at two sizes, scored with the same PSNR and SSIM functions the model uses (`metrics.py`, written here so the numbers do not depend on a library).

**Model** (`model.py`): six 3x3 convolutions, 32 channels each, ReLU, and a final layer back to three channels that predicts the *noise* rather than the image. The prediction is subtracted from the input and clipped to [0, 1]. Predicting the residual is what lets a small network work: the noise is roughly zero-mean and local, so the network only has to learn the noise pattern, not reconstruct the photo.

**Training** (`train.py`): random 32x32 crops from the 200 training photos, random flips and 90-degree rotations, batch 16, Adam at 2e-3 with a cosine schedule, MSE loss, 900 steps. That is about 3 minutes on one CPU core. The checkpoint is chosen on the 100 validation photos; the 200 test photos are used once, at the end.

## Files

| File | What it does |
|---|---|
| `data.py` | loads the splits, adds Gaussian noise, cuts training patches |
| `metrics.py` | PSNR and SSIM |
| `baselines.py` | blur and median filters |
| `model.py` | the residual CNN |
| `train.py` | trains it, validates, evaluates on the test split |
| `predict.py` | denoises one test photo and prints PSNR before and after |
| `demo.py` | builds `demo.png` |
| `results.json` | every number, the baselines and the training history |

## Run it

```bash
pip install -r requirements.txt
python baselines.py       # ~1.5 min on one CPU core
python train.py           # ~3 min on one CPU core
python predict.py --index 7 --save out.png
```

`predict.py --index 7` prints:

```
test photo 7, sigma 25
  noisy    PSNR 20.42 dB  SSIM 0.493
  denoised PSNR 28.11 dB  SSIM 0.843
```

`train.py` is resumable: pass `--seconds N` to work for at most N seconds and save the optimiser state, which is how it was trained inside short CPU bursts.

## License

MIT
