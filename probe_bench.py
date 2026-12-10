#!/usr/bin/env python3
"""Benchmark 5 non-plastic restoration recipes on 3 sample timestamps."""

import argparse
import os
import subprocess
import time
import cv2
import numpy as np


def extract_temporal_clean_frames(input_path: str, timestamps: list[float], out_dir: str) -> list[str]:
    """Extract temporally denoised + deblocked frames around each target timestamp."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for idx, ts in enumerate(timestamps):
        start = max(0.0, ts - 0.5)
        out_png = os.path.join(out_dir, f"clean_{idx}.png")
        cmd = [
            "ffmpeg", "-y", "-ss", f"{start:.2f}", "-t", "1.0", "-i", input_path,
            "-vf", "atadenoise=0a=0.03:0b=0.05:1a=0.03:1b=0.05:2a=0.03:2b=0.05:s=9,deblock=filter=strong:block=4",
            "-vf", "atadenoise=0a=0.03:0b=0.05:1a=0.03:1b=0.05:2a=0.03:2b=0.05:s=9,deblock=filter=strong:block=4,select='eq(n,15)'",
            "-vframes", "1", out_png,
        ]
        # Clean single -vf flag:
        cmd = [
            "ffmpeg", "-y", "-ss", f"{start:.2f}", "-t", "1.0", "-i", input_path,
            "-vf", "atadenoise=0a=0.03:0b=0.05:1a=0.03:1b=0.05:2a=0.03:2b=0.05:s=9,deblock=filter=strong:block=4,select='gte(n\\,12)'",
            "-vframes", "1", out_png,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        paths.append(out_png)
    return paths


def finish_grade_and_grain(img_bgr: np.ndarray, grain_sigma: float = 3.5, cas_amount: float = 0.22) -> np.ndarray:
    """Apply subtle cinema monochrome grade, deband approximation, CAS-style edge polish, and fine film grain."""
    # Ensure pure rich neutral monochrome (or ultra-subtle warm silver)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Gentle S-curve contrast + slightly deeper blacks without crushing
    gray = np.clip((gray - 0.5) * 1.08 + 0.49, 0.0, 1.0)
    gray = np.power(gray, 0.96)

    # Subtle local sharpening (high-pass blend without ringing)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.3)
    gray = np.clip(gray + cas_amount * (gray - blur), 0.0, 1.0)

    # Subtle 35mm organic film grain to replace flat plastic patches
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, grain_sigma / 255.0, size=gray.shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (3, 3), sigmaX=0.6)
    gray = np.clip(gray + noise, 0.0, 1.0)

    # Subtle atmospheric radial vignette (focuses attention toward center)
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    dist2 = ((x - cx) / (w * 0.62)) ** 2 + ((y - cy) / (h * 0.65)) ** 2
    vignette = np.clip(1.0 - 0.18 * dist2, 0.72, 1.0).astype(np.float32)
    gray = gray * vignette

    out_u8 = (gray * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_GRAY2BGR)


def run_spandrel_blend(model_path: str, img_bgr: np.ndarray, ai_weight: float, target_w: int = 2560, target_h: int = 1440) -> tuple[np.ndarray, float]:
    """Run Spandrel SR model and blend with clean Lanczos/Spline upscale to prevent plastic wax artifacts."""
    import spandrel
    import torch

    torch.set_num_threads(4)
    model = spandrel.ModelLoader().load_from_file(model_path)
    model.eval()

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0)

    t0 = time.time()
    with torch.inference_mode():
        out = model(tensor)
    elapsed = time.time() - t0

    out_np = out.squeeze(0).clamp(0.0, 1.0).numpy()
    out_rgb = (np.transpose(out_np, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    ai_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    ai_2k = cv2.resize(ai_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    clean_2k = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)

    blended = cv2.addWeighted(ai_2k, ai_weight, clean_2k, 1.0 - ai_weight, 0.0)
    return blended, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--recipe", required=True, choices=["filmic", "nomos2x_blend", "general4x_blend", "realesrnet_psnr", "swinir_psnr"])
    parser.add_argument("--model", default="")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    timestamps = [15.0, 140.0, 260.0]
    clean_paths = extract_temporal_clean_frames(args.input, timestamps, os.path.join(args.out_dir, "tmp_clean"))

    timings = []
    for i, cpath in enumerate(clean_paths):
        img = cv2.imread(cpath)
        t0 = time.time()
        if args.recipe == "filmic":
            up = cv2.resize(img, (2560, 1440), interpolation=cv2.INTER_CUBIC)
            dt = time.time() - t0
            final = finish_grade_and_grain(up, grain_sigma=4.0, cas_amount=0.35)
        elif args.recipe == "nomos2x_blend":
            up, dt = run_spandrel_blend(args.model, img, ai_weight=0.55)
            final = finish_grade_and_grain(up, grain_sigma=3.5, cas_amount=0.18)
        elif args.recipe == "general4x_blend":
            up, dt = run_spandrel_blend(args.model, img, ai_weight=0.45)
            final = finish_grade_and_grain(up, grain_sigma=3.5, cas_amount=0.18)
        elif args.recipe == "realesrnet_psnr":
            up, dt = run_spandrel_blend(args.model, img, ai_weight=0.65)
            final = finish_grade_and_grain(up, grain_sigma=3.5, cas_amount=0.20)
        elif args.recipe == "swinir_psnr":
            up, dt = run_spandrel_blend(args.model, img, ai_weight=0.65)
            final = finish_grade_and_grain(up, grain_sigma=3.5, cas_amount=0.20)

        timings.append(dt)
        out_file = os.path.join(args.out_dir, f"{args.recipe}_t{int(timestamps[i])}.png")
        cv2.imwrite(out_file, final)
        print(f"{args.recipe} frame {i} (t={timestamps[i]}s): inference={dt:.2f}s -> {out_file}")

    avg_s = sum(timings) / len(timings)
    print(f"SUMMARY {args.recipe}: avg_per_frame={avg_s:.2f}s | est_9300_frames_20workers={avg_s * 465 / 60:.1f} min")


if __name__ == "__main__":
    main()
