#!/usr/bin/env python3
"""Transcribe recitation audio with faster-whisper and align Surah Al-Ankabut 29:45-59."""

import argparse
import difflib
import json
import re
import subprocess
import urllib.request
from faster_whisper import WhisperModel


def normalize_arabic(text: str) -> str:
    """Strip diacritics and normalize Arabic letters for alignment."""
    text = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u06DE]", "", text)
    text = re.sub(r"[أإآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    text = re.sub(r"[^\u0621-\u064A\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_surah_verses(surah: int = 29, start_ayah: int = 45, end_ayah: int = 59) -> list[dict]:
    """Fetch Uthmani Arabic and Sahih International English from api.alquran.cloud."""
    ar_data = json.loads(
        urllib.request.urlopen(f"https://api.alquran.cloud/v1/surah/{surah}/quran-uthmani", timeout=20).read()
    )["data"]["ayahs"]
    en_data = json.loads(
        urllib.request.urlopen(f"https://api.alquran.cloud/v1/surah/{surah}/en.sahih", timeout=20).read()
    )["data"]["ayahs"]

    verses = []
    for a, e in zip(ar_data[start_ayah - 1 : end_ayah], en_data[start_ayah - 1 : end_ayah]):
        ar_clean = a["text"].replace("۞", "").strip()
        verses.append({
            "surah": surah,
            "ayah": a["numberInSurah"],
            "arabic_uthmani": ar_clean,
            "arabic_norm": normalize_arabic(ar_clean),
            "english": e["text"].strip(),
        })
    return verses


def detect_silences(audio_path: str) -> list[dict]:
    """Detect pauses via ffmpeg silencedetect."""
    cmd = [
        "ffmpeg", "-i", audio_path,
        "-af", "silencedetect=noise=-34dB:d=0.35",
        "-f", "null", "-",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True).stderr
    silences = []
    cur_start = None
    for line in out.splitlines():
        m1 = re.search(r"silence_start:\s*([0-9.]+)", line)
        m2 = re.search(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", line)
        if m1:
            cur_start = float(m1.group(1))
        elif m2 and cur_start is not None:
            silences.append({"start": cur_start, "end": float(m2.group(1)), "dur": float(m2.group(2))})
            cur_start = None
    return silences


def align_verses_to_words(verses: list[dict], words: list[dict], total_dur: float) -> list[dict]:
    """Align ground-truth verse words against Whisper word timestamps using SequenceMatcher."""
    gt_words = []
    gt_ayah_idx = []
    for v_idx, v in enumerate(verses):
        w_list = v["arabic_norm"].split()
        for w in w_list:
            gt_words.append(w)
            gt_ayah_idx.append(v_idx)

    asr_words = [normalize_arabic(w["word"]) for w in words]
    # Use character-level or word-level SequenceMatcher on normalized tokens
    sm = difflib.SequenceMatcher(None, gt_words, asr_words, autojunk=False)
    gt_to_time: dict[int, tuple[float, float]] = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("equal", "replace") and (j2 - j1) > 0 and (i2 - i1) > 0:
            span_start = words[j1]["start"]
            span_end = words[j2 - 1]["end"]
            n_gt = i2 - i1
            for k in range(n_gt):
                t0 = span_start + (span_end - span_start) * (k / n_gt)
                t1 = span_start + (span_end - span_start) * ((k + 1) / n_gt)
                gt_to_time[i1 + k] = (t0, t1)

    # Interpolate start/end for each verse
    aligned = []
    word_cursor = 0
    for v_idx, v in enumerate(verses):
        n_w = len(v["arabic_norm"].split())
        indices = list(range(word_cursor, word_cursor + n_w))
        word_cursor += n_w
        matched_times = [gt_to_time[idx] for idx in indices if idx in gt_to_time]
        if matched_times:
            start_t = matched_times[0][0]
            end_t = matched_times[-1][1]
        else:
            start_t = None
            end_t = None
        aligned.append({
            "surah": v["surah"],
            "ayah": v["ayah"],
            "arabic_uthmani": v["arabic_uthmani"],
            "english": v["english"],
            "raw_start": start_t,
            "raw_end": end_t,
        })

    # Fill gaps monotonically
    for i, item in enumerate(aligned):
        if item["raw_start"] is None:
            prev_end = aligned[i - 1]["raw_end"] if i > 0 and aligned[i - 1]["raw_end"] is not None else 0.0
            next_start = total_dur
            for j in range(i + 1, len(aligned)):
                if aligned[j]["raw_start"] is not None:
                    next_start = aligned[j]["raw_start"]
                    break
            item["raw_start"] = prev_end
            item["raw_end"] = next_start
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    audio_wav = "audio_16k.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", args.input, "-vn", "-ac", "1", "-ar", "16000", audio_wav],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    dur_str = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", args.input],
        text=True,
    ).strip()
    total_dur = float(dur_str)

    silences = detect_silences(audio_wav)
    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
    segments_gen, info = model.transcribe(audio_wav, language="ar", word_timestamps=True, vad_filter=False)

    segments = []
    all_words = []
    for seg in segments_gen:
        s_dict = {"start": round(seg.start, 2), "end": round(seg.end, 2), "text": seg.text.strip()}
        segments.append(s_dict)
        if seg.words:
            for w in seg.words:
                all_words.append({"start": round(w.start, 2), "end": round(w.end, 2), "word": w.word.strip()})
        print(f"[{seg.start:6.2f} -> {seg.end:6.2f}] {seg.text.strip()}")

    verses = fetch_surah_verses(29, 45, 59)
    aligned = align_verses_to_words(verses, all_words, total_dur)

    result = {
        "duration": total_dur,
        "silences": silences,
        "segments": segments,
        "words": all_words,
        "aligned_verses": aligned,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Saved alignment to {args.output}")


if __name__ == "__main__":
    main()
