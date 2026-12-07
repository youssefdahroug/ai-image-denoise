"""Train the residual denoiser on 32x32 crops from the BSD500 training split.

The run is resumable: pass --seconds N to work for at most N seconds and save the
optimiser state, so a long training job can be spread over several short runs.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

import data as D
import metrics as M
from model import DenoiseCNN

SIGMA = 25
PATCH = 32
BATCH = 16
STEPS = 900
LR = 2e-3
EVAL_EVERY = 150
SEED = 0
STATE = "state.pt"


def evaluate_full(model, images, sigma, rng):
    model.eval()
    preds = []
    with torch.no_grad():
        for im in images:
            noisy = D.add_gaussian_noise(im, sigma, rng)
            x = torch.tensor(noisy.transpose(2, 0, 1)[None], dtype=torch.float32)
            y = model(x)[0].numpy().transpose(1, 2, 0)
            preds.append(np.clip(y, 0.0, 1.0))
    return M.evaluate(preds, images)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=1e9, help="work for at most this long")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + (int(time.time()) % 10000))

    train_imgs = D.load_split("train")
    val_imgs = D.load_split("val")

    model = DenoiseCNN()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    lossf = nn.MSELoss()

    start_step, history = 0, []
    best = {"val_psnr": -1.0}
    elapsed = 0.0
    if os.path.exists(STATE):
        st = torch.load(STATE)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_step, history, best, elapsed = st["step"], st["history"], st["best"], st["elapsed"]
        print(f"resuming from step {start_step}, best val PSNR {best['val_psnr']:.2f}")
    print(f"parameters {n_params}  train images {len(train_imgs)}  val images {len(val_imgs)}",
          flush=True)

    t_start = time.time()
    step = start_step
    while step < STEPS:
        step += 1
        clean = D.random_patches(train_imgs, patch=PATCH, count=BATCH, rng=rng)
        noisy = np.stack([D.add_gaussian_noise(p, SIGMA, rng) for p in clean])
        x = torch.tensor(noisy.transpose(0, 3, 1, 2), dtype=torch.float32)
        y = torch.tensor(clean.transpose(0, 3, 1, 2), dtype=torch.float32)

        model.train()
        opt.zero_grad()
        loss = lossf(model(x), y)
        loss.backward()
        opt.step()
        sched.step()

        if step % EVAL_EVERY == 0:
            val_psnr, val_ssim = evaluate_full(model, val_imgs, SIGMA, np.random.default_rng(7))
            total = elapsed + (time.time() - t_start)
            history.append({"step": step, "loss": round(float(loss.item()), 6),
                            "val_psnr": round(val_psnr, 3), "val_ssim": round(val_ssim, 4),
                            "seconds": round(total, 1)})
            print(f"step {step:4d} loss {loss.item():.5f} val PSNR {val_psnr:6.2f} dB "
                  f"SSIM {val_ssim:.4f} ({total:.0f}s)", flush=True)
            if val_psnr > best["val_psnr"]:
                best = {"val_psnr": val_psnr, "val_ssim": val_ssim, "step": step}
                torch.save(model.state_dict(), "ckpt.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "history": history,
                        "best": best, "elapsed": total}, STATE)
            elapsed = total
            t_start = time.time()
        if time.time() - t_start > args.seconds and step % EVAL_EVERY != 0:
            break

    if step >= STEPS:
        model.load_state_dict(torch.load("ckpt.pt"))
        test = D.load_split("test")
        te_psnr, te_ssim = evaluate_full(model, test, SIGMA, np.random.default_rng(99))
        print(f"TEST sigma {SIGMA}: PSNR {te_psnr:.2f} dB  SSIM {te_ssim:.4f}")
        print("best val:", best)
        with open("results_cnn.json", "w") as f:
            json.dump({"sigma": SIGMA, "patch": PATCH, "batch": BATCH, "steps": STEPS,
                       "params": int(n_params), "best": best, "history": history,
                       "test": {"psnr": round(te_psnr, 3), "ssim": round(te_ssim, 4)},
                       "n_train_images": len(train_imgs), "n_val_images": len(val_imgs),
                       "n_test_images": len(test)}, f, indent=2)
        print("saved results_cnn.json")
    else:
        print(f"paused at step {step}; run again to continue", flush=True)


if __name__ == "__main__":
    main()
