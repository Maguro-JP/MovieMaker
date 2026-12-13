"""Prepare an I2V A/B fixture or independently review its two saved MP4s.

This does not run inference or certify that a GPU generated the files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw

from moviemaker.ai_setup import NATIVE_VIDEO_PROFILE
from moviemaker.comfy_video import verify_changing_video
from moviemaker.pipeline import find_ffmpeg

SOURCE = (277, 213)
OUTPUT = (288, 224)
PROMPT = ("正面から見た2枚の色板。カメラを固定し、左上と右下の色板は元絵の"
          "色と位置のまま動かさない。中央の灰色の球だけが左から右へ移動する。")
BOXES = ((33, 32, 105, 87), (172, 127, 244, 182))
COLORS = {"a": ((222, 45, 43), (31, 175, 144)),
          "b": ((31, 175, 144), (222, 45, 43))}


def fixtures(folder):
    folder.mkdir(exist_ok=False)
    for name, colors in COLORS.items():
        image = Image.new("RGB", SOURCE, (232, 231, 222))
        draw = ImageDraw.Draw(image)
        for box, color in zip(BOXES, colors):
            draw.rectangle(box, fill=color)
        draw.ellipse((90, 93, 138, 141), fill=(76, 78, 84))
        image.save(folder / f"{name}.png")
    (folder / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")


def read_first_middle_last(path, ffmpeg):
    frames, fps = (NATIVE_VIDEO_PROFILE[key] for key in ("frames", "fps"))
    verify_changing_video(path, frames, ffmpeg=ffmpeg, expected_size=OUTPUT, expected_fps=fps)
    decoded = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0",
         "-an", "-frames:v", str(frames + 1), "-fps_mode", "passthrough",
         "-threads:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
        check=True, capture_output=True, timeout=30).stdout
    stride = OUTPUT[0] * OUTPUT[1] * 3
    if len(decoded) != stride * frames:
        raise ValueError("unexpected decoded frame count or dimensions")
    return [Image.frombytes("RGB", OUTPUT, decoded[i * stride:(i + 1) * stride])
            for i in (0, frames // 2, frames - 1)]


def marker_names(image):
    dx = (OUTPUT[0] - SOURCE[0]) // 2
    dy = (OUTPUT[1] - SOURCE[1]) // 2
    names = []
    for x0, y0, x1, y1 in BOXES:
        x, y = (x0 + x1) // 2 + dx, (y0 + y1) // 2 + dy
        patch = image.crop((x - 12, y - 12, x + 12, y + 12)).tobytes()
        patches = tuple(zip(patch[::3], patch[1::3], patch[2::3]))
        red = sum(r - max(g, b) >= 45 for r, g, b in patches)
        teal = sum(min(g, b) - r >= 40 for r, g, b in patches)
        names.append("red" if red >= len(patches) * .65
                     else "teal" if teal >= len(patches) * .65 else "unclear")
    return names


def review(clip_a, clip_b, folder):
    folder.mkdir(exist_ok=False)
    ffmpeg = find_ffmpeg()
    sheet = Image.new("RGB", (3 * OUTPUT[0], 2 * (OUTPUT[1] + 20)), "white")
    draw = ImageDraw.Draw(sheet)
    report = {"scope": "saved MP4 only; GPU provenance and human review required",
              "source_size": SOURCE, "expected_output_size": OUTPUT, "clips": {},
              "release_qualified": False}
    for i, (name, path, expected) in enumerate(
            (("a", clip_a, ["red", "teal"]), ("b", clip_b, ["teal", "red"]))):
        row = report["clips"][name] = {}
        y = i * (OUTPUT[1] + 20)
        draw.text((8, y + 3), f"{name.upper()} / first - middle - last", fill="black")
        try:
            images = read_first_middle_last(path, ffmpeg)
            row["early_markers"] = marker_names(images[0])
            row["expected_markers"] = expected
            with path.open("rb") as file:
                row["sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
            row["matches_input_markers"] = row["early_markers"] == expected
            for j, image in enumerate(images):
                sheet.paste(image, (j * OUTPUT[0], y + 20))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            row.update(matches_input_markers=False, error_type=type(exc).__name__)
    a, b = report["clips"].values()
    passed = (a["matches_input_markers"] and b["matches_input_markers"]
              and a["sha256"] != b["sha256"])
    report["saved_video_checks_passed"] = passed
    sheet.save(folder / "first-middle-last.png")
    (folder / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("fixtures")
    prepare.add_argument("new_folder", type=Path)
    check = commands.add_parser("review")
    for field in ("clip_a", "clip_b", "new_folder"):
        check.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.command == "fixtures":
        fixtures(args.new_folder)
    else:
        raise SystemExit(0 if review(args.clip_a, args.clip_b, args.new_folder) else 1)


if __name__ == "__main__":
    main()
