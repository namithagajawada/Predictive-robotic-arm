"""Extract MediaPipe hand landmarks from every clip in usable/.

Output: data/real/<clip>.npz  with
  lm        (T, 21, 3) float32, NaN where no hand detected
  detected  (T,) bool
  fps       float
  label     str  (ROCK / PAPER / SCISSORS)
  handed    (T,) str  ("Left"/"Right"/"")
and data/real/summary.csv (one row per clip).
"""
import csv
import re
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "usable"
OUT = BASE / "data" / "real"
OUT.mkdir(parents=True, exist_ok=True)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

MAX_W = 960  # downscale 1080p for speed; landmarks are normalised anyway


def make_landmarker():
    return HandLandmarker.create_from_options(HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(BASE / "models" / "hand_landmarker.task")),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))


def safe_name(p: Path) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", p.name).strip("_")  # keep extension so Paper.mp4 != Paper.mov


def process(path: Path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    lms, det, hand = [], [], []
    with make_landmarker() as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w > MAX_W:
                frame = cv2.resize(frame, (MAX_W, int(h * MAX_W / w)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = lm.detect_for_video(img, int(i * 1000 / fps))
            if res.hand_landmarks:
                pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float32)
                lms.append(pts); det.append(True)
                hand.append(res.handedness[0][0].category_name)
            else:
                lms.append(np.full((21, 3), np.nan, np.float32)); det.append(False); hand.append("")
            i += 1
    cap.release()
    return np.stack(lms), np.array(det), np.array(hand), float(fps)


def main():
    clips = sorted(p for p in SRC.iterdir() if p.suffix.lower() in (".mp4", ".mov"))
    rows = []
    for p in clips:
        label = re.match(r"[A-Za-z]+", p.stem).group(0).upper()
        name = safe_name(p)
        lm, det, hand, fps = process(p)
        np.savez_compressed(OUT / f"{name}.npz", lm=lm, detected=det, fps=fps,
                            label=label, handed=hand)
        rate = det.mean() if len(det) else 0
        rows.append(dict(clip=p.name, label=label, frames=len(det), fps=round(fps, 2),
                         duration_s=round(len(det) / fps, 2), detect_rate=round(rate, 3),
                         hand=max(set(hand), key=list(hand).count) if det.any() else ""))
        print(rows[-1], flush=True)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
