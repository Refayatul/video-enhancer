#!/usr/bin/env python3
"""AI video super-resolution and detail enhancement pipeline for chunked execution."""

import argparse
import json
import math
import subprocess
import sys
import time
import cv2
import numpy as np
import spandrel
import torch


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


def enhance_frame_details(img_bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize to exact 2K target and apply multi-scale detail + local contrast enhancement."""
    if img_bgr.shape[1] != target_w or img_bgr.shape[0] != target_h:
        img_bgr = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    # Gentle CLAHE blended at 30% for micro-contrast without crushing shadows
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_chan)
    l_float = (0.70 * l_chan.astype(np.float32) + 0.30 * l_clahe.astype(np.float32))

    # Multi-scale unsharp mask on luminance for crisp edges & textures
    blur_fine = cv2.GaussianBlur(l_float, (0, 0), sigmaX=1.2)
    blur_struct = cv2.GaussianBlur(l_float, (0, 0), sigmaX=2.5)
    l_sharp = l_float + 0.40 * (l_float - blur_fine) + 0.15 * (l_float - blur_struct)
    l_out = np.clip(l_sharp, 0, 255).astype(np.uint8)

    merged = cv2.merge([l_out, a_chan, b_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def upscale_frame(model: torch.nn.Module, frame_bgr: np.ndarray) -> np.ndarray:
    """Run 4x RealESRGAN inference on a single BGR frame."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).unsqueeze(0)
    with torch.inference_mode():
        out = model(tensor)
    out_np = out.squeeze(0).clamp(0.0, 1.0).numpy()
    out_rgb = (np.transpose(out_np, (1, 2, 0)) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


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
        print(f"Chunk {args.chunk_id}: nothing to process (start={start_frame} >= {total_frames})")
        sys.exit(0)

    print(f"Chunk {args.chunk_id}: frames [{start_frame}, {end_frame}) of {total_frames} @ {eff_fps:.6f} fps")

    model = spandrel.ModelLoader().load_from_file(args.model)
    model.eval()

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {args.input}")

    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{args.target_width}x{args.target_height}",
        "-r", f"{eff_fps:.6f}",
        "-i", "-",
        "-c:v", "libx264",
        "-crf", "14",
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        args.output,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    idx = 0
    last_ref_frame = None
    last_upscaled_frame = None
    frames_since_refresh = 0
    ai_calls = 0
    reused = 0
    t0 = time.time()

    while idx < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        if idx >= start_frame:
            need_ai = True
            if last_ref_frame is not None and frames_since_refresh < 60:
                diff = cv2.absdiff(frame, last_ref_frame)
                mean_diff = float(np.mean(diff))
                p99_diff = float(np.percentile(diff, 99))
                if mean_diff < 1.0 and p99_diff < 6.0:
                    need_ai = False

            if need_ai:
                up = upscale_frame(model, frame)
                enhanced = enhance_frame_details(up, args.target_width, args.target_height)
                last_ref_frame = frame.copy()
                last_upscaled_frame = enhanced
                frames_since_refresh = 0
                ai_calls += 1
            else:
                enhanced = last_upscaled_frame
                frames_since_refresh += 1
                reused += 1

            proc.stdin.write(enhanced.tobytes())

            processed = idx - start_frame + 1
            if processed % 50 == 0 or idx == end_frame - 1:
                elapsed = time.time() - t0
                print(
                    f"Chunk {args.chunk_id}: {processed}/{end_frame - start_frame} frames "
                    f"(AI={ai_calls}, reused={reused}, elapsed={elapsed:.1f}s)",
                    flush=True,
                )
        idx += 1

    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    print(f"Chunk {args.chunk_id} complete in {time.time() - t0:.1f}s (AI={ai_calls}, reused={reused})")


if __name__ == "__main__":
    main()
