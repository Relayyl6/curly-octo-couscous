#!/usr/bin/env python3
"""
face_detect.py — MediaPipe face detection for the glasses project.

Usage:
    python scripts/face_detect.py [--camera 0] [--model 0|1] [--min-conf 0.5]

Flags:
    --camera    Camera index (default: 0)
    --model     MediaPipe model:  0 = short-range (< 2 m), 1 = full-range (default: 1)
    --min-conf  Minimum detection confidence 0..1 (default: 0.5)
    --save      Write annotated video to  output/face_detect_<timestamp>.avi
    --headless  Don't open a display window (useful for SSH / no-GUI environments)
    --json      Stream JSON detection payloads to stdout (one line per frame)
    --no-panel  Hide the side info panel (camera feed only)

Keyboard shortcuts (when display window is open):
    q / ESC     Quit
    s           Toggle save to output/
    p           Toggle side info panel
    h           Toggle headless mode (hides/restores the window)
"""

# ──────────────────────────────────────────────────────────────────────────────
# 0. Bootstrap — install missing packages without crashing on import
# ──────────────────────────────────────────────────────────────────────────────
import sys
import subprocess
import importlib
import importlib.util

REQUIRED = {
    "cv2":        "opencv-python",
    "mediapipe":  "mediapipe",
    "numpy":      "numpy",
}

def _ensure(module: str, package: str) -> None:
    if importlib.util.find_spec(module) is None:
        print(f"[bootstrap] Installing {package} ...", flush=True)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", package],
            stdout=subprocess.DEVNULL,
        )

for mod, pkg in REQUIRED.items():
    _ensure(mod, pkg)

# ──────────────────────────────────────────────────────────────────────────────
# 1. Imports
# ──────────────────────────────────────────────────────────────────────────────
import argparse
import json
import os
import time
import datetime
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# 2. CLI
# ──────────────────────────────────────────────────────────────────────────────
def build_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MediaPipe face detection — glasses project",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--camera",   type=int,   default=0,   help="Camera device index")
    p.add_argument("--model",    type=int,   default=1,   choices=[0, 1],
                   help="0=short-range(<2 m), 1=full-range")
    p.add_argument("--min-conf", type=float, default=0.5, dest="min_conf",
                   help="Minimum detection confidence [0, 1]")
    p.add_argument("--save",     action="store_true",     help="Save annotated video")
    p.add_argument("--headless", action="store_true",     help="No display window")
    p.add_argument("--json",     action="store_true",     help="Stream JSON to stdout")
    p.add_argument("--no-panel", action="store_true",     help="Hide side info panel")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# 3. Helpers
# ──────────────────────────────────────────────────────────────────────────────
# Colour palette — purple-to-cyan accent matching the Rust project's vibe
PRIMARY   = (255, 180,  50)   # BGR — warm amber
ACCENT    = ( 50, 220, 255)   # BGR — electric cyan
DARK      = ( 20,  20,  30)   # BGR — near-black
TEXT_CLR  = (240, 240, 240)   # BGR — off-white


# MediaPipe Tasks model — auto-downloaded on first run
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "blaze_face.tflite")

KP_NAMES = ["right_eye", "left_eye", "nose_tip",
            "mouth_center", "right_ear_tragion", "left_ear_tragion"]


def ensure_model() -> str:
    """Download the face detector model if not already present."""
    if not os.path.exists(MODEL_PATH):
        print(f"[bootstrap] Downloading face detector model ...", flush=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[bootstrap] Model saved -> {MODEL_PATH}", flush=True)
    return MODEL_PATH


def draw_detection(frame: np.ndarray, det, h: int, w: int) -> dict:
    """
    Render a single mediapipe.tasks Detection onto *frame* in-place.
    det  — mediapipe.tasks.components.containers.Detection
    Returns a dict suitable for JSON streaming / side panel.
    """
    bb   = det.bounding_box          # BoundingBox(origin_x, origin_y, width, height)
    x1   = max(0, bb.origin_x)
    y1   = max(0, bb.origin_y)
    x2   = min(w, bb.origin_x + bb.width)
    y2   = min(h, bb.origin_y + bb.height)
    conf = det.categories[0].score if det.categories else 0.0

    # Bounding box — glowing double-stroke effect
    cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), PRIMARY, 1)
    cv2.rectangle(frame, (x1,     y1    ), (x2,     y2    ), ACCENT,  2)

    # Corner accent ticks
    tick = 14
    for sx, sy, dx, dy in [
        (x1, y1,  1,  1), (x2, y1, -1,  1),
        (x1, y2,  1, -1), (x2, y2, -1, -1),
    ]:
        cv2.line(frame, (sx, sy), (sx + dx * tick, sy), PRIMARY, 3)
        cv2.line(frame, (sx, sy), (sx, sy + dy * tick), PRIMARY, 3)

    # Confidence label
    label = f"{conf:.2f}"
    (lw, lh), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - lh - bl - 6), (x1 + lw + 8, y1), DARK, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - bl - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, ACCENT, 1, cv2.LINE_AA)

    # Key-points
    kp_data = {}
    for i, kp in enumerate(det.keypoints):
        kx, ky = int(kp.x * w), int(kp.y * h)
        cv2.circle(frame, (kx, ky), 4, ACCENT, -1)
        cv2.circle(frame, (kx, ky), 6, PRIMARY,  1)
        name = KP_NAMES[i] if i < len(KP_NAMES) else f"kp_{i}"
        kp_data[name] = {"x": round(kp.x, 4), "y": round(kp.y, 4)}

    return {
        "bbox":            {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "confidence":      round(float(conf), 4),
        "keypoints":       kp_data,
        "_raw_frame_crop": (x1, y1, x2, y2),
    }


PANEL_W = 320  # px — width of the side info panel


def draw_hud(frame: np.ndarray, fps: float, frame_idx: int,
             n_faces: int, model_id: int, headless: bool, saving: bool) -> None:
    """Render a minimal HUD overlay onto the camera frame."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 38), DARK, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    model_name = "SHORT-RANGE" if model_id == 0 else "FULL-RANGE"
    status = []
    if saving:   status.append("● REC")
    if headless: status.append("HEADLESS")

    left  = f"GLASSES | MediaPipe Face  [{model_name}]"
    right = f"{'  '.join(status)}  FPS {fps:5.1f}  F#{frame_idx:06d}  FACES {n_faces}"

    cv2.putText(frame, left,  (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, PRIMARY, 1, cv2.LINE_AA)
    (rw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.putText(frame, right, (w - rw - 10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_CLR, 1, cv2.LINE_AA)

    # Bottom: key-hint bar
    hint = " Q/ESC quit   S save   P panel   H headless "
    (hw, hh), hbl = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - hh - hbl - 10), (w, h), DARK, -1)
    cv2.addWeighted(overlay2, 0.60, frame, 0.40, 0, frame)
    cv2.putText(frame, hint, (8, h - hbl - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_CLR, 1, cv2.LINE_AA)


def _panel_text(panel: np.ndarray, text: str, y: int, *,
                color=None, scale: float = 0.42, bold: bool = False) -> int:
    """Draw one line of text on the panel; return next-y."""
    if color is None:
        color = TEXT_CLR
    thickness = 2 if bold else 1
    cv2.putText(panel, text, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    return y + int(18 * (scale / 0.42))


def build_side_panel(frame: np.ndarray,
                     detections: list[dict],
                     fps: float,
                     frame_idx: int) -> np.ndarray:
    """
    Build a PANEL_W × frame_h side panel with:
      • header bar
      • per-face block: confidence bar + face crop thumbnail + keypoint table
      • footer with global stats
    """
    h = frame.shape[0]
    panel = np.full((h, PANEL_W, 3), DARK, dtype=np.uint8)

    # ── Thin left border ───────────────────────────────────────────────────
    cv2.line(panel, (0, 0), (0, h - 1), PRIMARY, 2)

    # ── Header ─────────────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, 0), (PANEL_W, 42), (30, 30, 44), -1)
    cv2.putText(panel, "DETECTIONS", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, PRIMARY, 2, cv2.LINE_AA)
    n_str = str(len(detections))
    (nw, _), _ = cv2.getTextSize(n_str, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(panel, n_str, (PANEL_W - nw - 12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, ACCENT, 2, cv2.LINE_AA)
    cv2.line(panel, (0, 42), (PANEL_W, 42), PRIMARY, 1)

    y = 52  # cursor
    THUMB_H = 80
    BAR_H   = 10

    for idx, det in enumerate(detections):
        if y > h - 60:
            break  # panel full

        conf  = det["confidence"]
        bbox  = det["bbox"]
        kps   = det["keypoints"]
        crop_coords = det.get("_raw_frame_crop")

        # ── Face label ─────────────────────────────────────────────────────
        label = f"FACE #{idx + 1}"
        y = _panel_text(panel, label, y, color=ACCENT, scale=0.50, bold=True)

        # ── Confidence bar ─────────────────────────────────────────────────
        bar_x0, bar_x1 = 10, PANEL_W - 10
        bar_w_total    = bar_x1 - bar_x0
        filled         = int(bar_w_total * conf)
        conf_color     = (
            (0, 200, 80)   if conf > 0.85 else
            (0, 200, 220)  if conf > 0.65 else
            (0, 120, 255)
        )
        cv2.rectangle(panel, (bar_x0, y), (bar_x1,    y + BAR_H), (50, 50, 60), -1)
        cv2.rectangle(panel, (bar_x0, y), (bar_x0 + filled, y + BAR_H), conf_color, -1)
        cv2.rectangle(panel, (bar_x0, y), (bar_x1,    y + BAR_H), (80, 80, 100), 1)
        conf_lbl = f"{conf * 100:.1f}%"
        (cw, _), _ = cv2.getTextSize(conf_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(panel, conf_lbl, (bar_x1 - cw - 2, y + BAR_H - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_CLR, 1, cv2.LINE_AA)
        y += BAR_H + 6

        # ── Face crop thumbnail ────────────────────────────────────────────
        if crop_coords is not None:
            x1c, y1c, x2c, y2c = crop_coords
            if x2c > x1c and y2c > y1c:
                crop = frame[y1c:y2c, x1c:x2c]
                if crop.size > 0:
                    thumb_w = PANEL_W - 20
                    scale_r = min(thumb_w / crop.shape[1], THUMB_H / crop.shape[0])
                    tw = max(1, int(crop.shape[1] * scale_r))
                    th = max(1, int(crop.shape[0] * scale_r))
                    thumb = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_LINEAR)
                    tx0 = 10 + (thumb_w - tw) // 2
                    ty0 = y
                    if ty0 + th <= h:
                        panel[ty0:ty0 + th, tx0:tx0 + tw] = thumb
                        # border around thumb
                        cv2.rectangle(panel, (tx0 - 1, ty0 - 1),
                                      (tx0 + tw, ty0 + th), ACCENT, 1)
                    y = ty0 + th + 6

        # ── Keypoint table ─────────────────────────────────────────────────
        KP_LABELS = {
            "right_eye":         "R.Eye",
            "left_eye":          "L.Eye",
            "nose_tip":          "Nose",
            "mouth_center":      "Mouth",
            "right_ear_tragion": "R.Ear",
            "left_ear_tragion":  "L.Ear",
        }
        for kname, kcoords in kps.items():
            short = KP_LABELS.get(kname, kname)
            row   = f"  {short:<6}  x={kcoords['x']:.3f}  y={kcoords['y']:.3f}"
            y = _panel_text(panel, row, y, color=(180, 180, 200), scale=0.38)
            if y > h - 60:
                break

        # ── Divider ────────────────────────────────────────────────────────
        y += 4
        cv2.line(panel, (10, y), (PANEL_W - 10, y), (60, 60, 80), 1)
        y += 8

    # ── Footer ─────────────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, h - 36), (PANEL_W, h), (30, 30, 44), -1)
    cv2.line(panel, (0, h - 36), (PANEL_W, h - 36), PRIMARY, 1)
    footer = f"FPS {fps:5.1f}   F#{frame_idx:06d}"
    cv2.putText(panel, footer, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_CLR, 1, cv2.LINE_AA)

    return panel


# ──────────────────────────────────────────────────────────────────────────────
# 4. Main loop
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = build_args()

    print(f"[glasses/face_detect] Starting — camera={args.camera}  "
          f"model={'full-range' if args.model else 'short-range'}  "
          f"min_conf={args.min_conf}", flush=True)

    # Open camera — use DirectShow on Windows for reliable frame delivery
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        # Fallback to default backend
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"[error] Cannot open camera index {args.camera}")

    # Request 720p — camera may negotiate a different size, that's fine
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    cap.set(cv2.CAP_PROP_FPS,            30)

    # Warmup: drain stale frames the driver buffers on open
    print("[glasses/face_detect] Warming up camera ...", flush=True)
    for _ in range(10):
        cap.read()
        time.sleep(0.03)

    # Read back whatever resolution the camera actually settled on
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[glasses/face_detect] Camera ready  {frame_w}x{frame_h}", flush=True)

    # Video writer (optional)
    writer: cv2.VideoWriter | None = None
    saving = args.save

    def open_writer() -> cv2.VideoWriter:
        os.makedirs("output", exist_ok=True)
        ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join("output", f"face_detect_{ts}.avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        vw = cv2.VideoWriter(path, fourcc, 30.0, (frame_w, frame_h))
        print(f"[glasses/face_detect] Recording -> {path}", flush=True)
        return vw

    if saving:
        writer = open_writer()

    # MediaPipe Tasks setup (v0.10+ API)
    model_path = ensure_model()
    fd_opts = mp_vision.FaceDetectorOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.IMAGE,
        min_detection_confidence=args.min_conf,
    )
    face_detector = mp_vision.FaceDetector.create_from_options(fd_opts)

    headless    = args.headless
    show_panel  = not args.no_panel
    frame_idx   = 0
    fps         = 0.0
    t_prev      = time.perf_counter()

    WINDOW = "glasses — face detection"
    if not headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        win_w = frame_w + (PANEL_W if show_panel else 0)
        cv2.resizeWindow(WINDOW, win_w, frame_h)

    print("[glasses/face_detect] Running — press Q or ESC to quit", flush=True)

    consecutive_failures = 0
    MAX_FAILURES = 30

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                consecutive_failures += 1
                if consecutive_failures >= MAX_FAILURES:
                    print(f"[error] Camera stopped delivering frames after "
                          f"{MAX_FAILURES} attempts. Is another app using it?", flush=True)
                    break
                time.sleep(0.05)
                continue
            consecutive_failures = 0  # reset on success

            frame_idx += 1

            # ── Inference ──────────────────────────────────────────────────
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = face_detector.detect(mp_img)

            detections_payload = []
            for det in (result.detections or []):
                payload = draw_detection(frame, det, frame_h, frame_w)
                detections_payload.append(payload)

            # ── FPS ────────────────────────────────────────────────────────
            t_now = time.perf_counter()
            dt    = t_now - t_prev
            t_prev = t_now
            fps   = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else fps)

            # ── HUD ────────────────────────────────────────────────────────
            draw_hud(frame, fps, frame_idx,
                     len(detections_payload), args.model, headless, saving)

            # ── JSON output ────────────────────────────────────────────────
            if args.json:
                record = {
                    "frame":      frame_idx,
                    "ts":         round(time.time(), 4),
                    "fps":        round(fps, 2),
                    "n_faces":    len(detections_payload),
                    "detections": detections_payload,
                }
                print(json.dumps(record), flush=True)

            # ── Save ───────────────────────────────────────────────────────
            if saving:
                if writer is None:
                    writer = open_writer()
                writer.write(frame)

            # ── Display ────────────────────────────────────────────────────
            if not headless:
                if show_panel:
                    panel   = build_side_panel(frame, detections_payload, fps, frame_idx)
                    display = np.concatenate([frame, panel], axis=1)
                else:
                    display = frame

                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):   # q or ESC
                    break
                elif key == ord("s"):
                    saving = not saving
                    if not saving and writer:
                        writer.release()
                        writer = None
                        print("[glasses/face_detect] Recording stopped", flush=True)
                elif key == ord("p"):
                    show_panel = not show_panel
                    win_w = frame_w + (PANEL_W if show_panel else 0)
                    cv2.resizeWindow(WINDOW, win_w, frame_h)
                    print(f"[glasses/face_detect] Panel {'on' if show_panel else 'off'}",
                          flush=True)
                elif key == ord("h"):
                    headless = True
                    cv2.destroyAllWindows()
                    print("[glasses/face_detect] Headless ON  (press H in terminal... re-run without --headless to get window back)", flush=True)

            # ── Headless -> re-open window on 'h' keypress via stdin? ──────
            # When headless, poll stdin for a single 'h' + Enter to restore.
            # (Non-blocking; only matters when no window exists.)
            if headless:
                import msvcrt
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch.lower() == 'h':
                        headless = False
                        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                        win_w = frame_w + (PANEL_W if show_panel else 0)
                        cv2.resizeWindow(WINDOW, win_w, frame_h)
                        print("[glasses/face_detect] Headless OFF — window restored", flush=True)

    except KeyboardInterrupt:
        print("\n[glasses/face_detect] Interrupted by user", flush=True)

    finally:
        face_detector.close()  # tasks API also uses .close()
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print(f"[glasses/face_detect] Done — processed {frame_idx} frames", flush=True)


if __name__ == "__main__":
    main()
