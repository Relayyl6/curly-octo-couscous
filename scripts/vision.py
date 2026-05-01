#!/usr/bin/env python3
"""
vision.py -- Face + Hand detection with snap gesture drawing for the glasses project.

Modes (changed by snapping fingers):
  NORMAL     -- face + hand overlay only
  DRAW_2D    -- 1 snap  : draw on screen with index finger
  DRAW_3D    -- 2 snaps : pseudo-3D drawing using hand Z-depth

Keyboard:
  Q / ESC   quit          C   clear canvas
  Z         undo stroke   S   save screenshot
  P         toggle panel  H   toggle headless
  1/2/3     brush colour  +/- brush size
"""

# ── 0. Bootstrap ──────────────────────────────────────────────────────────────
import sys, subprocess, importlib, importlib.util

REQUIRED = {"cv2": "opencv-python", "mediapipe": "mediapipe", "numpy": "numpy"}

def _ensure(mod, pkg):
    if importlib.util.find_spec(mod) is None:
        print(f"[bootstrap] Installing {pkg}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg],
                              stdout=subprocess.DEVNULL)

for m, p in REQUIRED.items():
    _ensure(m, p)

# ── 1. Imports ────────────────────────────────────────────────────────────────
import argparse, json, os, time, datetime, urllib.request, math
import cv2, numpy as np, mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ── 2. CLI ────────────────────────────────────────────────────────────────────
def build_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--camera",    type=int,   default=0)
    p.add_argument("--min-conf",  type=float, default=0.5, dest="min_conf")
    p.add_argument("--headless",  action="store_true")
    p.add_argument("--no-panel",  action="store_true")
    p.add_argument("--json",      action="store_true")
    return p.parse_args()

# ── 3. Palette ────────────────────────────────────────────────────────────────
PRIMARY  = (255, 180,  50)
ACCENT   = ( 50, 220, 255)
DARK     = ( 20,  20,  30)
TXTCLR   = (240, 240, 240)
PANEL_W  = 320

MODE_COLORS = {
    "NORMAL":  (180, 180, 180),
    "DRAW_2D": ( 50, 255, 120),
    "DRAW_3D": (255, 100, 200),
}
BRUSH_COLORS = [(50, 220, 255), (50, 255, 120), (255, 100, 200), (255, 200, 50)]

# ── 4. Model management ───────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(__file__)

MODELS = {
    "face": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        os.path.join(SCRIPT_DIR, "blaze_face.tflite"),
    ),
    "hand": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
        os.path.join(SCRIPT_DIR, "hand_landmarker.task"),
    ),
}

def ensure_model(key):
    url, path = MODELS[key]
    if not os.path.exists(path):
        print(f"[bootstrap] Downloading {key} model...", flush=True)
        urllib.request.urlretrieve(url, path)
        print(f"[bootstrap] Saved -> {path}", flush=True)
    return path

# ── 5. Snap detector ──────────────────────────────────────────────────────────
class SnapDetector:
    """
    State machine tracking thumb-tip / middle-finger-tip distance.
    IDLE -> COCKED (fingers close) -> FIRED (rapid separation) -> COOLDOWN
    Returns snap events; counts consecutive snaps within a time window.
    """
    CLOSE_THRESH = 0.07   # normalised distance to arm snap
    FIRE_THRESH  = 0.14   # distance jump that counts as fired
    COOLDOWN_S   = 0.4    # seconds between snaps
    DOUBLE_WIN_S = 1.2    # window to collect a double-snap

    def __init__(self):
        self._state    = "IDLE"
        self._last_ts  = 0.0
        self._snaps    = []   # timestamps of recent snaps

    def update(self, hand_landmarks, w, h):
        """Call once per frame. Returns 'single', 'double', or None."""
        if hand_landmarks is None:
            self._state = "IDLE"
            return None

        # Thumb tip = 4, Middle tip = 12
        th = hand_landmarks[4]
        md = hand_landmarks[12]
        dist = math.hypot(th.x - md.x, th.y - md.y)

        now = time.perf_counter()
        event = None

        if self._state == "IDLE":
            if dist < self.CLOSE_THRESH:
                self._state = "COCKED"

        elif self._state == "COCKED":
            if dist > self.FIRE_THRESH:
                if now - self._last_ts > self.COOLDOWN_S:
                    self._state = "COOLDOWN"
                    self._last_ts = now
                    self._snaps.append(now)
                    # purge old snaps outside double-window
                    self._snaps = [t for t in self._snaps if now - t < self.DOUBLE_WIN_S]
                    if len(self._snaps) >= 2:
                        self._snaps.clear()
                        event = "double"
                    else:
                        event = "single"
                else:
                    self._state = "COOLDOWN"
            elif dist > self.CLOSE_THRESH * 1.5:
                self._state = "IDLE"  # uncocked without firing

        elif self._state == "COOLDOWN":
            if now - self._last_ts > self.COOLDOWN_S:
                self._state = "IDLE"

        return event

    @property
    def state(self):
        return self._state

# ── 6. Drawing canvas ─────────────────────────────────────────────────────────
class DrawCanvas:
    """Alpha-blended overlay supporting 2-D and pseudo-3-D strokes."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self._canvas   = np.zeros((h, w, 4), dtype=np.uint8)  # BGRA
        self._strokes  = []   # list of completed strokes
        self._current  = []   # points in current stroke
        self._3d_pts   = []   # (x, y, z) world points for 3-D mode
        self.brush_idx = 0
        self.brush_sz  = 4
        self._pen_down = False

    @property
    def color_bgr(self):
        return BRUSH_COLORS[self.brush_idx % len(BRUSH_COLORS)]

    def begin_stroke(self, pt):
        self._pen_down = True
        self._current  = [pt]

    def continue_stroke(self, pt, mode, z=0.0):
        if not self._pen_down:
            return
        self._current.append(pt)
        if len(self._current) >= 2:
            a, b = self._current[-2], self._current[-1]
            # stroke width modulated by z in 3-D mode
            sz = max(1, int(self.brush_sz * (1.0 + z * 2))) if mode == "DRAW_3D" else self.brush_sz
            cv2.line(self._canvas, a, b, (*self.color_bgr, 220), sz * 2, cv2.LINE_AA)
        if mode == "DRAW_3D":
            self._3d_pts.append((*pt, z))

    def lift_pen(self):
        if self._pen_down and self._current:
            self._strokes.append((list(self._current), self.color_bgr, self.brush_sz))
        self._pen_down = False
        self._current  = []

    def undo(self):
        if self._strokes:
            self._strokes.pop()
        self._redraw()

    def clear(self):
        self._strokes.clear()
        self._3d_pts.clear()
        self._current.clear()
        self._canvas[:] = 0
        self._pen_down  = False

    def _redraw(self):
        self._canvas[:] = 0
        for pts, col, sz in self._strokes:
            for i in range(1, len(pts)):
                cv2.line(self._canvas, pts[i-1], pts[i], (*col, 220), sz * 2, cv2.LINE_AA)

    def composite(self, frame):
        """Blend canvas over frame in-place."""
        alpha = self._canvas[:, :, 3:4].astype(np.float32) / 255.0
        bgr   = self._canvas[:, :, :3].astype(np.float32)
        frame[:] = np.clip(frame * (1 - alpha) + bgr * alpha, 0, 255).astype(np.uint8)

# ── 7. Draw helpers ───────────────────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def draw_face(frame, det, h, w):
    bb   = det.bounding_box
    x1,y1 = max(0, bb.origin_x), max(0, bb.origin_y)
    x2,y2 = min(w, bb.origin_x+bb.width), min(h, bb.origin_y+bb.height)
    conf  = det.categories[0].score if det.categories else 0.0
    cv2.rectangle(frame, (x1-2,y1-2), (x2+2,y2+2), PRIMARY, 1)
    cv2.rectangle(frame, (x1,  y1  ), (x2,  y2  ), ACCENT,  2)
    tick = 14
    for sx,sy,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(sx,sy),(sx+dx*tick,sy),PRIMARY,3)
        cv2.line(frame,(sx,sy),(sx,sy+dy*tick),PRIMARY,3)
    lbl = f"{conf:.2f}"
    (lw,lh),bl = cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
    cv2.rectangle(frame,(x1,y1-lh-bl-6),(x1+lw+8,y1),DARK,-1)
    cv2.putText(frame,lbl,(x1+4,y1-bl-2),cv2.FONT_HERSHEY_SIMPLEX,0.55,ACCENT,1,cv2.LINE_AA)
    for kp in det.keypoints:
        cv2.circle(frame,(int(kp.x*w),int(kp.y*h)),4,ACCENT,-1)
    return {"bbox":{"x1":x1,"y1":y1,"x2":x2,"y2":y2},"confidence":round(float(conf),4)}


def draw_hand(frame, hand_lms, h, w, mode, snap_state):
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in hand_lms]
    col = MODE_COLORS.get(mode, ACCENT)
    for a,b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], col, 1, cv2.LINE_AA)
    for i,pt in enumerate(pts):
        r = 5 if i in (4,8,12) else 3
        cv2.circle(frame, pt, r, ACCENT, -1)
        cv2.circle(frame, pt, r+1, col, 1)
    # snap indicator near thumb tip
    if snap_state == "COCKED":
        cv2.circle(frame, pts[4], 12, (0,200,255), 2)
    return pts


def hud(frame, fps, fidx, n_faces, n_hands, mode, saving):
    h,w = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(w,44),DARK,-1)
    cv2.addWeighted(ov,0.7,frame,0.3,0,frame)
    mode_col = MODE_COLORS.get(mode, TXTCLR)
    cv2.putText(frame,f"GLASSES | {mode}",(10,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.6,mode_col,2,cv2.LINE_AA)
    right = f"{'REC  ' if saving else ''}FPS {fps:5.1f}  F#{fidx:06d}  FACES {n_faces}  HANDS {n_hands}"
    (rw,_),_ = cv2.getTextSize(right,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)
    cv2.putText(frame,right,(w-rw-10,30),cv2.FONT_HERSHEY_SIMPLEX,0.45,TXTCLR,1,cv2.LINE_AA)
    hint = " Q quit  C clear  Z undo  S shot  P panel  1/2/3 colour  +/- size "
    (_,hh),hbl = cv2.getTextSize(hint,cv2.FONT_HERSHEY_SIMPLEX,0.38,1)
    ov2 = frame.copy()
    cv2.rectangle(ov2,(0,h-hh-hbl-10),(w,h),DARK,-1)
    cv2.addWeighted(ov2,0.6,frame,0.4,0,frame)
    cv2.putText(frame,hint,(8,h-hbl-4),cv2.FONT_HERSHEY_SIMPLEX,0.38,TXTCLR,1,cv2.LINE_AA)


def _ptxt(panel, text, y, *, color=None, scale=0.42, bold=False):
    cv2.putText(panel, text, (10,y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color or TXTCLR, 2 if bold else 1, cv2.LINE_AA)
    return y + int(18*(scale/0.42))


def build_panel(frame, mode, snap_det, canvas, fps, fidx, n_faces, hands_lms, h, w):
    ph = frame.shape[0]
    panel = np.full((ph, PANEL_W, 3), DARK, dtype=np.uint8)
    cv2.line(panel,(0,0),(0,ph-1),PRIMARY,2)
    cv2.rectangle(panel,(0,0),(PANEL_W,44),(30,30,44),-1)
    mode_col = MODE_COLORS.get(mode, PRIMARY)
    cv2.putText(panel,mode,(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.65,mode_col,2,cv2.LINE_AA)
    cv2.line(panel,(0,44),(PANEL_W,44),PRIMARY,1)
    y = 54

    # snap indicator
    sstate = snap_det.state
    scol   = (0,200,255) if sstate=="COCKED" else (0,255,100) if sstate=="COOLDOWN" else (80,80,100)
    y = _ptxt(panel, f"SNAP: {sstate}", y, color=scol, bold=True)
    y += 4

    # brush info
    if mode != "NORMAL":
        bcol = canvas.color_bgr
        cv2.circle(panel,(PANEL_W//2, y+12), canvas.brush_sz+2, bcol, -1)
        cv2.circle(panel,(PANEL_W//2, y+12), canvas.brush_sz+4, TXTCLR, 1)
        y += 30
        y = _ptxt(panel, f"Brush sz: {canvas.brush_sz}", y)
        y = _ptxt(panel, f"Strokes:  {len(canvas._strokes)}", y)
        y += 6
        cv2.line(panel,(10,y),(PANEL_W-10,y),(60,60,80),1); y+=8

    # faces
    y = _ptxt(panel, f"FACES: {n_faces}", y, color=ACCENT, bold=True)
    y += 4

    # hands
    y = _ptxt(panel, f"HANDS: {len(hands_lms)}", y, color=PRIMARY, bold=True)
    for hi, lms in enumerate(hands_lms):
        if y > ph-60: break
        tip = lms[8]
        y = _ptxt(panel, f"  #{hi+1} idx ({int(tip.x*w)},{int(tip.y*h)})", y, scale=0.38)

    # footer
    cv2.rectangle(panel,(0,ph-36),(PANEL_W,ph),(30,30,44),-1)
    cv2.line(panel,(0,ph-36),(PANEL_W,ph-36),PRIMARY,1)
    cv2.putText(panel,f"FPS {fps:5.1f}  F#{fidx:06d}",(10,ph-12),
                cv2.FONT_HERSHEY_SIMPLEX,0.42,TXTCLR,1,cv2.LINE_AA)
    return panel

# ── 8. Main ───────────────────────────────────────────────────────────────────
MODES = ["NORMAL", "DRAW_2D", "DRAW_3D"]

def main():
    args = build_args()

    # Download models
    face_model = ensure_model("face")
    hand_model = ensure_model("hand")

    # Open camera (DirectShow on Windows)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"[error] Cannot open camera {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    cap.set(cv2.CAP_PROP_FPS,            30)

    print("[vision] Warming up camera...", flush=True)
    for _ in range(15):
        cap.read(); time.sleep(0.02)

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[vision] Camera ready {fw}x{fh}", flush=True)

    # MediaPipe detectors
    face_det = mp_vision.FaceDetector.create_from_options(
        mp_vision.FaceDetectorOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=face_model),
            running_mode=mp_vision.RunningMode.IMAGE,
            min_detection_confidence=args.min_conf,
        )
    )
    hand_lmk = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=hand_model),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )

    snap   = SnapDetector()
    canvas = DrawCanvas(fw, fh)
    mode   = "NORMAL"
    mode_announce_until = 0.0  # timestamp to show mode banner

    headless   = args.headless
    show_panel = not args.no_panel
    saving     = False
    writer     = None
    frame_idx  = 0
    fps        = 0.0
    t_prev     = time.perf_counter()
    fail_count = 0

    WINDOW = "glasses -- vision"
    if not headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, fw + (PANEL_W if show_panel else 0), fh)

    print("[vision] Running -- Q/ESC to quit", flush=True)

    def open_writer():
        os.makedirs("output", exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join("output", f"vision_{ts}.avi")
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"XVID"), 30.0, (fw, fh))
        print(f"[vision] Recording -> {path}", flush=True)
        return vw

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                fail_count += 1
                if fail_count >= 30:
                    print("[error] Camera stopped. Is another app using it?", flush=True)
                    break
                time.sleep(0.04)
                continue
            fail_count = 0
            frame_idx += 1

            # FPS
            now   = time.perf_counter()
            dt    = now - t_prev; t_prev = now
            fps   = 0.9*fps + 0.1*(1.0/dt if dt>0 else fps)

            # Inference
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            face_res = face_det.detect(mp_img)
            hand_res = hand_lmk.detect(mp_img)

            # ── Face overlay ───────────────────────────────────────────────
            face_payloads = []
            for det in (face_res.detections or []):
                face_payloads.append(draw_face(frame, det, fh, fw))

            # ── Hand overlay + snap ────────────────────────────────────────
            hands_lms_list = []
            snap_event     = None
            pen_was_down   = canvas._pen_down

            for hi, hand in enumerate(hand_res.hand_landmarks or []):
                pts = draw_hand(frame, hand, fh, fw, mode, snap.state)
                hands_lms_list.append(hand)
                if hi == 0:
                    snap_event = snap.update(hand, fw, fh)

                # Drawing: use index finger tip (landmark 8)
                tip = hand[8]
                tx, ty = int(tip.x*fw), int(tip.y*fh)
                tz     = float(hand[8].z)  # negative = closer

                # Pen: index finger extended = tip above MCP (landmark 5)
                mcp   = hand[5]
                pen_extended = tip.y < mcp.y  # index tip above knuckle

                if mode in ("DRAW_2D", "DRAW_3D"):
                    if pen_extended:
                        if not canvas._pen_down:
                            canvas.begin_stroke((tx, ty))
                        else:
                            canvas.continue_stroke((tx, ty), mode, z=-tz)
                        # draw cursor dot
                        cv2.circle(frame, (tx, ty), canvas.brush_sz+3, canvas.color_bgr, -1)
                        cv2.circle(frame, (tx, ty), canvas.brush_sz+5, TXTCLR, 1)
                    else:
                        canvas.lift_pen()

            if not hand_res.hand_landmarks:
                snap.update(None, fw, fh)
                canvas.lift_pen()

            # ── Handle snap event ──────────────────────────────────────────
            if snap_event == "single":
                idx = (MODES.index(mode) + 1) % len(MODES)
                mode = MODES[idx]
                mode_announce_until = now + 2.0
                canvas.lift_pen()
                print(f"[vision] Mode -> {mode}", flush=True)
            elif snap_event == "double":
                mode = "DRAW_3D"
                mode_announce_until = now + 2.0
                canvas.lift_pen()
                print("[vision] Mode -> DRAW_3D (double snap)", flush=True)

            # ── Composite canvas ───────────────────────────────────────────
            if mode != "NORMAL":
                canvas.composite(frame)

            # ── HUD ────────────────────────────────────────────────────────
            hud(frame, fps, frame_idx, len(face_payloads), len(hands_lms_list), mode, saving)

            # Mode banner
            if now < mode_announce_until:
                bcol = MODE_COLORS.get(mode, PRIMARY)
                txt  = f">> {mode} <<"
                (bw,bh),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
                bx = (fw - bw)//2; by = fh//2
                cv2.rectangle(frame,(bx-16,by-bh-12),(bx+bw+16,by+12),DARK,-1)
                cv2.putText(frame,txt,(bx,by),cv2.FONT_HERSHEY_SIMPLEX,1.4,bcol,3,cv2.LINE_AA)

            # ── JSON ───────────────────────────────────────────────────────
            if args.json:
                print(json.dumps({"frame":frame_idx,"fps":round(fps,1),
                                  "mode":mode,"faces":face_payloads,
                                  "hands":len(hands_lms_list)}), flush=True)

            # ── Record ─────────────────────────────────────────────────────
            if saving:
                if writer is None: writer = open_writer()
                writer.write(frame)

            # ── Display ────────────────────────────────────────────────────
            if not headless:
                if show_panel:
                    panel   = build_panel(frame, mode, snap, canvas, fps, frame_idx,
                                          len(face_payloads), hands_lms_list, fh, fw)
                    display = np.concatenate([frame, panel], axis=1)
                else:
                    display = frame
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("c"):
                    canvas.clear()
                elif key == ord("z"):
                    canvas.undo()
                elif key == ord("s"):
                    os.makedirs("output", exist_ok=True)
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = os.path.join("output", f"shot_{ts}.png")
                    cv2.imwrite(path, frame)
                    print(f"[vision] Screenshot -> {path}", flush=True)
                elif key == ord("p"):
                    show_panel = not show_panel
                    cv2.resizeWindow(WINDOW, fw+(PANEL_W if show_panel else 0), fh)
                elif key == ord("h"):
                    headless = True
                    cv2.destroyAllWindows()
                elif key in (ord("1"),ord("2"),ord("3")):
                    canvas.brush_idx = key - ord("1")
                elif key == ord("+") or key == 43:
                    canvas.brush_sz = min(30, canvas.brush_sz+1)
                elif key == ord("-") or key == 45:
                    canvas.brush_sz = max(1, canvas.brush_sz-1)
            else:
                import msvcrt
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch.lower() == "h":
                        headless = False
                        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(WINDOW, fw+(PANEL_W if show_panel else 0), fh)
                    elif ch.lower() == "q":
                        break

    except KeyboardInterrupt:
        print("\n[vision] Interrupted.", flush=True)
    finally:
        face_det.close()
        hand_lmk.close()
        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()
        print(f"[vision] Done -- {frame_idx} frames", flush=True)


if __name__ == "__main__":
    main()
