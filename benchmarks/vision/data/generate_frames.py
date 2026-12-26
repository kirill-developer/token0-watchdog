#!/usr/bin/env python3
"""Deterministic 1-fps synthetic camera feed generator (120 frames, 640x480).

Schedule (plan section 4A):
  0-49    static desk/room with sensor noise (+-1 px jitter + mild pixel noise)
  50-64   Event 1 "person": dark silhouette walks across the room
  65-104  static room
  105-114 Event 2 "package": red box is slid along the desk
  115-119 static room

Writes data/frames/frame_000.jpg ... frame_119.jpg and data/ground_truth.json.
Only numpy + pillow. You may also drop your own ffmpeg-extracted frames into
data/frames/ instead (ground truth then has to be written by hand).

Usage: python3 data/generate_frames.py [--out data/frames] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 640, 480
TOTAL = 120
FPS = 1.0
EVENTS = [
    {"name": "person", "start": 50, "end": 64},
    {"name": "package", "start": 105, "end": 114},
]
DESK_TOP = 330  # y of desk surface edge


def make_background() -> Image.Image:
    img = Image.new("RGB", (W, H), (200, 196, 186))  # wall
    d = ImageDraw.Draw(img)
    # Subtle vertical wall gradient
    for y in range(DESK_TOP):
        shade = int(205 - 20 * y / DESK_TOP)
        d.line([(0, y), (W, y)], fill=(shade, shade - 4, shade - 14))
    # Window
    d.rectangle([420, 40, 600, 200], fill=(170, 200, 225), outline=(90, 90, 90), width=6)
    d.line([(510, 40), (510, 200)], fill=(90, 90, 90), width=4)
    d.line([(420, 120), (600, 120)], fill=(90, 90, 90), width=4)
    # Picture frame
    d.rectangle([60, 60, 180, 150], fill=(120, 140, 110), outline=(60, 50, 40), width=5)
    # Desk
    d.rectangle([0, DESK_TOP, W, H], fill=(150, 110, 75))
    d.line([(0, DESK_TOP), (W, DESK_TOP)], fill=(100, 70, 45), width=4)
    # Monitor + lamp + mug (static desk clutter)
    d.rectangle([250, 210, 390, 310], fill=(35, 35, 40), outline=(20, 20, 20), width=4)
    d.rectangle([310, 310, 330, 332], fill=(40, 40, 40))
    d.ellipse([60, 300, 110, 335], fill=(230, 230, 220))
    d.rectangle([520, 250, 530, 332], fill=(60, 60, 60))
    d.polygon([(495, 250), (555, 250), (540, 220), (510, 220)], fill=(220, 190, 80))
    return img.filter(ImageFilter.GaussianBlur(0.8))


def draw_person(img: Image.Image, k: int) -> None:
    """k = 0..14 progress through event 1. Silhouette walks left->right."""
    d = ImageDraw.Draw(img)
    cx = 70 + k * 36
    bob = 6 if k % 2 else 0
    color = (40, 38, 45)
    d.ellipse([cx - 32, 70 + bob, cx + 32, 140 + bob], fill=color)  # head
    d.rounded_rectangle([cx - 60, 140 + bob, cx + 60, 360 + bob], radius=30, fill=color)  # torso
    leg = 24 if k % 2 else -24
    d.rectangle([cx - 45 + leg, 350, cx - 8 + leg, H], fill=color)  # legs
    d.rectangle([cx + 8 - leg, 350, cx + 45 - leg, H], fill=color)


def draw_package(img: Image.Image, k: int) -> None:
    """k = 0..9 progress through event 2. Red box slid right->left on the desk."""
    d = ImageDraw.Draw(img)
    x1 = W - 20 - k * 42
    x0 = x1 - 210
    y1 = DESK_TOP + 50
    y0 = y1 - 170
    d.rectangle([x0, y0, x1, y1], fill=(200, 30, 30), outline=(110, 10, 10), width=5)
    d.rectangle([(x0 + x1) // 2 - 12, y0, (x0 + x1) // 2 + 12, y1], fill=(225, 205, 150))  # tape


def in_event(i: int):
    for ev in EVENTS:
        if ev["start"] <= i <= ev["end"]:
            return ev["name"], i - ev["start"]
    return None, 0


def sensor_noise(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.int16)
    dx, dy = rng.integers(-1, 2, size=2)  # +-1 px camera jitter
    arr = np.roll(arr, shift=(int(dy), int(dx)), axis=(0, 1))
    arr = arr + rng.integers(-2, 3, size=arr.shape, dtype=np.int16)  # pixel noise
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def main() -> None:
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(root / "frames"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ground-truth", default=None, help="default: <out>/../ground_truth.json")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    bg = make_background()

    for i in range(TOTAL):
        frame = bg.copy()
        name, k = in_event(i)
        if name == "person":
            draw_person(frame, k)
        elif name == "package":
            draw_package(frame, k)
        frame = sensor_noise(frame, rng)
        frame.save(out / f"frame_{i:03d}.jpg", quality=90)

    gt = {
        "fps": FPS,
        "total_frames": TOTAL,
        "events": EVENTS,
        "event_frames": [i for ev in EVENTS for i in range(ev["start"], ev["end"] + 1)],
    }
    gt_path = Path(args.ground_truth) if args.ground_truth else out.parent / "ground_truth.json"
    gt_path.write_text(json.dumps(gt, indent=2) + "\n")
    print(f"Wrote {TOTAL} frames to {out} and ground truth to {gt_path}")


if __name__ == "__main__":
    main()
