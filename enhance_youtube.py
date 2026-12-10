#!/usr/bin/env python3
"""2K YouTube Quran production pipeline: temporal denoise, non-plastic 2x AI blend, cinema grade, and synced 2K typography."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
import spandrel
import torch
from PIL import Image

import make_cards


def get_video_info(input_path: str) -> tuple[int, float]:
    """Return (total_frames, effective_fps) using ffprobe JSON output."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-count_packets",
        "-show_entries", "stream=nb_read_packets,duration",
        "-of", "json",
        input_path,
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    stream = data["streams"][0]
    total_frames = int(stream["nb_read_packets"])
    duration = float(stream["duration"])
    return total_frames, total_frames / duration


def load_overlay_assets(cards_dir: str, chunk_start_t: float, chunk_end_t: float) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Pre-render static chrome and only the verse cards overlapping this chunk."""
    os.makedirs(cards_dir, exist_ok=True)
    chrome_path = os.path.join(cards_dir, "chrome.png")
    make_cards.render_static_chrome(chrome_path)
    chrome_rgba = np.array(Image.open(chrome_path).convert("RGBA"), dtype=np.float32) / 255.0
    chrome_bgr = chrome_rgba[:, :, [2, 1, 0]]
    chrome_a = chrome_rgba[:, :, 3:4]

    active_cards = []
    for c in make_cards.CARDS:
        if c["end"] >= chunk_start_t - 0.5 and c["start"] <= chunk_end_t + 0.5:
            c_path = os.path.join(cards_dir, f"{c['id']}.png")
            make_cards.render_verse_card(c, c_path, arabic_font="Amiri Quran")
            rgba = np.array(Image.open(c_path).convert("RGBA"), dtype=np.float32) / 255.0
            active_cards.append({
                "start": c["start"],
                "end": c["end"],
                "bgr": rgba[:, :, [2, 1, 0]],
                "a": rgba[:, :, 3:4],
            })
    return chrome_bgr, chrome_a, active_cards


def finish_frame(
    ai_bgr: np.ndarray,
    clean_bgr: np.ndarray,
    frame_idx: int,
    total_frames: int,
    eff_fps: float,
    chrome_bgr: np.ndarray,
    chrome_a: np.ndarray,
    active_cards: list[dict],
    vignette: np.ndarray,
    target_w: int = 2560,
    target_h: int = 1440,
) -> np.ndarray:
    """Blend AI + bicubic, apply gentle slow zoom, cinema monochrome grade, animated grain, vignette, and 2K typography."""
    ai_2k = cv2.resize(ai_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    clean_2k = cv2.resize(clean_bgr, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    blended = cv2.addWeighted(ai_2k, 0.55, clean_2k, 0.45, 0.0)

    # Subtle slow breathing zoom (1.000 -> 1.035 across the full video)
    progress = frame_idx / max(1, total_frames - 1)
    zoom = 1.0 + 0.035 * progress
    if zoom > 1.0001:
        cx, cy = target_w * 0.5, target_h * 0.45
        mat = np.array([
            [zoom, 0.0, cx * (1.0 - zoom)],
            [0.0, zoom, cy * (1.0 - zoom)],
        ], dtype=np.float32)
        blended = cv2.warpAffine(blended, mat, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Rich neutral monochrome cinema grade
    gray = cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray = np.clip((gray - 0.5) * 1.08 + 0.49, 0.0, 1.0)
    gray = np.power(gray, 0.96)

    # Subtle edge polish without ringing
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.3)
    gray = np.clip(gray + 0.18 * (gray - blur), 0.0, 1.0)

    # Animated 35mm organic film grain (seeded per frame for natural cinema texture)
    rng = np.random.default_rng(frame_idx)
    noise = rng.normal(0.0, 3.5 / 255.0, size=gray.shape).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (3, 3), sigmaX=0.6)
    gray = np.clip(gray + noise, 0.0, 1.0)

    # Radial vignette
    gray = gray * vignette
    frame_f = np.repeat(gray[:, :, None], 3, axis=2)

    # Composite static chrome (top header + gradient scrims)
    frame_f = frame_f * (1.0 - chrome_a) + chrome_bgr * chrome_a

    # Composite active verse card with smooth 0.35s fade-in / fade-out
    t = frame_idx / eff_fps
    fade = 0.35
    for card in active_cards:
        if card["start"] <= t <= card["end"]:
            alpha_scale = 1.0
            if t - card["start"] < fade:
                alpha_scale = min(alpha_scale, (t - card["start"]) / fade)
            if card["end"] - t < fade:
                alpha_scale = min(alpha_scale, (card["end"] - t) / fade)
            alpha_scale = max(0.0, min(1.0, alpha_scale))
            if alpha_scale > 0.0:
                ca = card["a"] * alpha_scale
                frame_f = frame_f * (1.0 - ca) + card["bgr"] * ca
            break

    return np.clip(frame_f * 255.0, 0.0, 255.0).round().astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--chunk-id", type=int, required=True)
    parser.add_argument("--num-chunks", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-width", type=int, default=2560)
    parser.add_argument("--target-height", type=int, default=1440)
    args = parser.parse_args()

    torch.set_num_threads(4)

    total_frames, eff_fps = get_video_info(args.input)
    chunk_size = math.ceil(total_frames / args.num_chunks)
    start_frame = args.chunk_id * chunk_size
    end_frame = min(total_frames, (args.chunk_id + 1) * chunk_size)

    if start_frame >= total_frames:
        print(f"Chunk {args.chunk_id}: empty range")
        sys.exit(0)

    print(f"Chunk {args.chunk_id}: frames [{start_frame}, {end_frame}) of {total_frames} @ {eff_fps:.6f} fps")

    # Precompute vignette mask once
    y, x = np.ogrid[: args.target_height, : args.target_width]
    cx, cy = args.target_width / 2.0, args.target_height / 2.0
    dist2 = ((x - cx) / (args.target_width * 0.62)) ** 2 + ((y - cy) / (args.target_height * 0.65)) ** 2
    vignette = np.clip(1.0 - 0.18 * dist2, 0.72, 1.0).astype(np.float32)

    chrome_bgr, chrome_a, active_cards = load_overlay_assets(
        f"cards_chunk_{args.chunk_id}",
        start_frame / eff_fps,
        end_frame / eff_fps,
    )

    model = spandrel.ModelLoader().load_from_file(args.model)
    model.eval()

    # Decode video through temporal denoise + strong deblock (zero chunk-boundary seams!)
    probe_wh = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", args.input],
            text=True,
        )
    )["streams"][0]
    src_w, src_h = int(probe_wh["width"]), int(probe_wh["height"])
    frame_bytes = src_w * src_h * 3

    dec_cmd = [
        "ffmpeg", "-v", "error", "-i", args.input,
        "-vf", "atadenoise=0a=0.03:0b=0.05:1a=0.03:1b=0.05:2a=0.03:2b=0.05:s=9,deblock=filter=strong:block=4",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)

    enc_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{args.target_width}x{args.target_height}",
        "-r", f"{eff_fps:.6f}",
        "-i", "-",
        "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p",
        args.output,
    ]
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    idx = 0
    t0 = time.time()
    while idx < end_frame:
        raw = dec_proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        if idx >= start_frame:
            frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((src_h, src_w, 3))
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0)
            with torch.inference_mode():
                out = model(tensor)
            out_np = out.squeeze(0).clamp(0.0, 1.0).numpy()
            out_rgb = (np.transpose(out_np, (1, 2, 0)) * 255.0).round().astype(np.uint8)
            ai_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

            final_bgr = finish_frame(
                ai_bgr, frame_bgr, idx, total_frames, eff_fps,
                chrome_bgr, chrome_a, active_cards, vignette,
                args.target_width, args.target_height,
            )
            enc_proc.stdin.write(final_bgr.tobytes())

            done = idx - start_frame + 1
            if done % 50 == 0 or idx == end_frame - 1:
                elapsed = time.time() - t0
                print(f"Chunk {args.chunk_id}: {done}/{end_frame - start_frame} frames ({elapsed:.1f}s)", flush=True)
        idx += 1

    dec_proc.stdout.close()
    if dec_proc.poll() is None:
        dec_proc.terminate()
    dec_proc.wait()
    enc_proc.stdin.close()
    rc = enc_proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encoder exited with code {rc}")
    print(f"Chunk {args.chunk_id} complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
