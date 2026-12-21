"""Re-render recorded HW4 predictions on the original licensed source frames.

This is a replay, not new inference. Source frame indices and coordinates come
from each existing web_tests/<clip>/predictions.csv. Empty frames are included.
Run from the repo: python compose_demo.py --sources /path/to/web_test_videos
Requires opencv-python, numpy and FFmpeg. Original clip sources/licenses:
web_tests/SOURCES.md and web_tests/sources.json.
"""
import argparse
import csv
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, FPS = 1280, 720, 30
# Fixed continuous ranges selected for visible objects, not confidence.
# The last three are deliberately retained as challenge examples.
CLIPS = (
    ("cup", "CUP", 0.0, 6.0, "The wub | CC BY-SA 4.0"),
    ("phone", "CELL PHONE", 0.0, 6.0, "Pittigrilli | CC BY-SA 4.0"),
    ("bottle_flip", "BOTTLE", 3.0, 6.9, "LittleT889 | CC BY-SA 4.0"),
    ("laptop", "LAPTOP", 3.0, 9.0, "NotFromUtrecht | CC BY-SA 3.0"),
    ("scissors", "SCISSORS", 2.5, 8.5, "Aerra Carnicom | CC BY-SA 4.0"),
    ("book", "BOOK", 3.0, 7.0, "Typotheque | CC BY 3.0"),
)
COLORS = {
    "cup": (88, 224, 180), "cell phone": (235, 194, 65),
    "bottle": (60, 180, 255), "laptop": (225, 135, 255),
    "scissors": (120, 240, 95), "book": (255, 175, 120),
}


def label(im, text, x, y, scale=0.62, color=(244, 247, 249), thickness=1):
    cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def paint(frame, rows, scene, credit, source_name, time):
    # Full image, with no blur/crop or selective masking of predicted classes.
    h, w = frame.shape[:2]
    scale = min(WIDTH / w, 558 / h)
    rw, rh = round(w * scale), round(h * scale)
    ox, oy = (WIDTH - rw) // 2, 76 + (558 - rh) // 2
    board = np.full((HEIGHT, WIDTH, 3), (20, 24, 31), np.uint8)
    board[oy:oy+rh, ox:ox+rw] = cv2.resize(frame, (rw, rh))
    label(board, "HW4  |  " + scene, 26, 38, 1.02, thickness=2)
    label(board, "Recorded YOLO predictions  |  Original weights unchanged", 28, 61, .52)
    for r in rows:
        x1, y1, x2, y2 = [float(r[v]) for v in ("x1", "y1", "x2", "y2")]
        lx = max(ox, min(ox+rw-1, ox+round(x1*scale)))
        ly = max(oy, min(oy+rh-1, oy+round(y1*scale)))
        rx = max(ox, min(ox+rw-1, ox+round(x2*scale)))
        ry = max(oy, min(oy+rh-1, oy+round(y2*scale)))
        name = r["class"]
        color = COLORS.get(name, (230, 230, 230))
        cv2.rectangle(board, (lx, ly), (rx, ry), (15, 19, 24), 6)
        cv2.rectangle(board, (lx, ly), (rx, ry), color, 3)
        tag = f"{name}  {float(r['conf']):.2f}"
        (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, .72, 2)
        tx = min(lx, WIDTH-tw-20)
        ty = max(oy+th+14, ly-5)
        cv2.rectangle(board, (tx, ty-th-12), (tx+tw+16, ty+5), color, -1)
        label(board, tag, tx+8, ty-3, .72, (20, 24, 31), 2)
    status = f"{len(rows)} model detection(s)" if rows else "No detection in this frame"
    label(board, f"{status}  |  confidence >= 0.25  |  source {time:.2f}s", 26, 662, .65, thickness=2)
    label(board, f"Wikimedia Commons: {source_name}  |  {credit}", 26, 688, .47)
    label(board, "Edited continuous clip; all recorded detections retained. Not an accuracy measurement.", 26, 709, .44, (170, 180, 190))
    return board


def frames_for(root, sources, clip):
    key, title, start, stop, credit = clip
    folder = ROOT / "web_tests" / key
    report = json.loads((folder / "report.json").read_text())
    item = sources[key]
    source = root / Path(item["path"].replace("\\", "/")).name
    if source.stat().st_size != item["size"]:
        raise ValueError(f"Source file size differs from verified original: {source}")
    data = defaultdict(list)
    with (folder / "predictions.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data[int(row["frame"])].append(row)
    rate, stride = report["input_fps"], report["sampling_stride"]
    assert report["threshold"] == 0.25 and stride > 0
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {source}")
    source_name = item["title"].rsplit(".", 1)[0]
    n = 0
    idx = -1
    previous = None
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            t = idx / rate
            if t >= stop:
                break
            if idx % stride or t < start:
                continue
            if idx >= report["frames"] * stride:
                raise ValueError("Range exceeds recorded inference frames")
            board = paint(frame, data[idx], title, credit, source_name, t)
            # Keep source playback speed while normalizing the output frame rate.
            target = round((t-start)*FPS)
            if previous is not None:
                while n < target:
                    yield previous
                    n += 1
            previous = board
            count += 1
        if previous is None:
            raise ValueError(f"No sampled frames for {key}")
        while n < round((stop-start)*FPS):
            yield previous
            n += 1
        print(f"{key}: {count} source samples / {n} output frames", flush=True)
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True, help="Verified original video directory")
    p.add_argument("--out", type=Path, default=ROOT / "demo.mp4")
    p.add_argument("--ffmpeg", default="ffmpeg")
    a = p.parse_args()
    items = json.loads((ROOT / "web_tests/sources.json").read_text(encoding="utf-8"))
    sources = {item["key"]: item for item in items}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    temp = a.out.with_name(a.out.stem + ".tmp.mp4")
    cmd = [a.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt",
           "yuv420p", "-movflags", "+faststart", str(temp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = 0
    try:
        for clip in CLIPS:
            for frame in frames_for(a.sources, sources, clip):
                proc.stdin.write(frame.tobytes())
                total += 1
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("FFmpeg failed")
        expected = sum(round((c[3]-c[2])*FPS) for c in CLIPS)
        if total != expected:
            raise RuntimeError(f"Unexpected frame count: {total} != {expected}")
        cap = cv2.VideoCapture(str(temp))
        ok, _ = cap.read()
        actual = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if not ok or actual != total:
            raise RuntimeError(f"Encoded video check failed: {actual}/{total}")
        temp.replace(a.out)
        print(f"Verified {a.out}: {total} frames, {total/FPS:.2f}s")
    except BaseException:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
        proc.wait()
        if temp.exists():
            temp.unlink()
        raise


if __name__ == "__main__":
    main()
