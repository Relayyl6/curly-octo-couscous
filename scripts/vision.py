#!/usr/bin/env python3
"""
vision.py  --  glasses project multi-modal vision pipeline

Modes  (snap finger to cycle):
  NORMAL    live face + hand overlay
  DRAW_2D   draw with index finger (2-D canvas)
  DRAW_3D   draw with depth-modulated strokes

Keyboard:
  Q/ESC quit | C clear | Z undo | S screenshot | P panel | H headless
  1/2/3 colour | +/- brush size | L label-mode (then 0-9)

Action log -> output/actions_<ts>.jsonl
"""

# ── bootstrap ─────────────────────────────────────────────────────────────────
import sys, subprocess, importlib.util

PKGS = {"cv2":"opencv-python","mediapipe":"mediapipe",
        "numpy":"numpy","sklearn":"scikit-learn"}

for mod, pkg in PKGS.items():
    if importlib.util.find_spec(mod) is None:
        print(f"[boot] installing {pkg}...", flush=True)
        subprocess.check_call([sys.executable,"-m","pip","install","-q",pkg],
                              stdout=subprocess.DEVNULL)

# kill other python procs holding the camera (Windows)
try:
    import psutil
    me = psutil.Process()
    for p in psutil.process_iter(["pid","name"]):
        if "python" in p.info["name"].lower() and p.pid != me.pid:
            try: p.kill()
            except Exception: pass
except ImportError:
    subprocess.run("taskkill /F /FI \"IMAGENAME eq python.exe\" /FI "
                   f"\"PID ne {psutil.Process().pid}\" >NUL 2>&1",
                   shell=True) if False else None

import sys, os, time, math, json, datetime, argparse, urllib.request, threading
import cv2, numpy as np, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision as mpv
from sklearn.neighbors import KNeighborsClassifier

# ── constants ─────────────────────────────────────────────────────────────────
PRIMARY  = (255,180, 50)
ACCENT   = ( 50,220,255)
DARK     = ( 20, 20, 30)
TXTCLR   = (240,240,240)
PANEL_W  = 300
MODES    = ["NORMAL","DRAW_2D","DRAW_3D"]
BCOLORS  = [(50,220,255),(80,255,120),(220,80,255),(255,200,50)]
MODE_COL = {"NORMAL":(180,180,180),"DRAW_2D":(50,255,120),"DRAW_3D":(220,80,255)}

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS = {
    "face": (
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        os.path.join(SCRIPT_DIR,"blaze_face.tflite"),
    ),
    "gesture": (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/1/gesture_recognizer.task",
        os.path.join(SCRIPT_DIR,"gesture_recognizer.task"),
    ),
}

def dl_model(key):
    url, path = MODELS[key]
    if not os.path.exists(path):
        print(f"[boot] downloading {key} model...", flush=True)
        urllib.request.urlretrieve(url, path)
    return path

# ── snap detector ─────────────────────────────────────────────────────────────
class SnapDetector:
    CLOSE=0.07; FIRE=0.13; COOLDOWN=0.45; WIN=1.2

    def __init__(self):
        self._st="IDLE"; self._last=0.0; self._buf=[]

    def update(self, lms):
        if lms is None:
            self._st="IDLE"; return None
        th=lms[4]; md=lms[12]
        d=math.hypot(th.x-md.x, th.y-md.y)
        now=time.perf_counter(); ev=None
        if self._st=="IDLE":
            if d<self.CLOSE: self._st="COCKED"
        elif self._st=="COCKED":
            if d>self.FIRE and now-self._last>self.COOLDOWN:
                self._st="COOLDOWN"; self._last=now
                self._buf=[t for t in self._buf if now-t<self.WIN]
                self._buf.append(now)
                ev="double" if len(self._buf)>=2 else "single"
                if ev=="double": self._buf.clear()
            elif d>self.CLOSE*1.5:
                self._st="IDLE"
        elif self._st=="COOLDOWN":
            if now-self._last>self.COOLDOWN: self._st="IDLE"
        return ev

    @property
    def state(self): return self._st

# ── drawing canvas ────────────────────────────────────────────────────────────
class Canvas:
    def __init__(self, w, h):
        self.w=w; self.h=h
        self._surf=np.zeros((h,w,4),np.uint8)
        self._strokes=[]; self._cur=[]; self._down=False
        self.cidx=0; self.sz=5

    @property
    def col(self): return BCOLORS[self.cidx%len(BCOLORS)]

    def begin(self, pt):
        self._down=True; self._cur=[pt]

    def move(self, pt, z=0.0, mode="DRAW_2D"):
        if not self._down: return
        self._cur.append(pt)
        if len(self._cur)>=2:
            thick=max(1,int(self.sz*(1+abs(z)*3))) if mode=="DRAW_3D" else self.sz
            cv2.line(self._surf,self._cur[-2],self._cur[-1],(*self.col,210),thick*2,cv2.LINE_AA)

    def lift(self):
        if self._down and self._cur:
            self._strokes.append((list(self._cur),self.col,self.sz))
        self._down=False; self._cur=[]

    def undo(self):
        if self._strokes: self._strokes.pop()
        self._surf[:]=0
        for pts,c,s in self._strokes:
            for i in range(1,len(pts)):
                cv2.line(self._surf,pts[i-1],pts[i],(*c,210),s*2,cv2.LINE_AA)

    def clear(self):
        self._strokes.clear(); self._cur.clear()
        self._surf[:]=0; self._down=False

    def blit(self, frame):
        a=self._surf[:,:,3:].astype(np.float32)/255
        frame[:]=np.clip(frame*(1-a)+self._surf[:,:,:3].astype(np.float32)*a,0,255).astype(np.uint8)

# ── action classifier (KNN on hand landmarks) ─────────────────────────────────
class ActionClassifier:
    LABELS={0:"idle",1:"pointing",2:"open_palm",3:"fist",
            4:"thumbs_up",5:"peace",6:"pinch",7:"custom_a",8:"custom_b",9:"custom_c"}

    def __init__(self):
        self._clf=KNeighborsClassifier(n_neighbors=3)
        self._X=[]; self._y=[]; self._trained=False

    def _features(self, lms):
        # 21 landmarks relative to wrist, flattened
        if lms is None: return np.zeros(63)
        wx,wy,wz=lms[0].x,lms[0].y,lms[0].z
        return np.array([(l.x-wx,l.y-wy,l.z-wz) for l in lms]).flatten()

    def add(self, lms, label_id):
        self._X.append(self._features(lms)); self._y.append(label_id)
        if len(self._X)>=5:
            self._clf.fit(self._X,self._y); self._trained=True

    def predict(self, lms, gesture_name):
        # Rule-based fallback + KNN if trained
        feat=self._features(lms) if lms else None
        if self._trained and feat is not None:
            label_id=self._clf.predict([feat])[0]
            return self.LABELS.get(label_id,"unknown")
        # Rule-based
        if gesture_name:
            return gesture_name.lower().replace("_"," ")
        return "idle"

# ── action logger ─────────────────────────────────────────────────────────────
class ActionLogger:
    def __init__(self):
        os.makedirs("output",exist_ok=True)
        ts=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._f=open(os.path.join("output",f"actions_{ts}.jsonl"),"w",encoding="utf-8")

    def log(self, record: dict):
        self._f.write(json.dumps(record)+"\n")
        self._f.flush()

    def close(self): self._f.close()

# ── draw helpers ──────────────────────────────────────────────────────────────
HCONN=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
       (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
       (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]

def draw_face(f, det, H, W):
    bb=det.bounding_box
    x1,y1=max(0,bb.origin_x),max(0,bb.origin_y)
    x2,y2=min(W,bb.origin_x+bb.width),min(H,bb.origin_y+bb.height)
    sc=det.categories[0].score if det.categories else 0.0
    cv2.rectangle(f,(x1-1,y1-1),(x2+1,y2+1),PRIMARY,1)
    cv2.rectangle(f,(x1,y1),(x2,y2),ACCENT,2)
    t=12
    for sx,sy,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(f,(sx,sy),(sx+dx*t,sy),PRIMARY,3)
        cv2.line(f,(sx,sy),(sx,sy+dy*t),PRIMARY,3)
    lbl=f"{sc:.2f}"
    (lw,lh),bl=cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.5,1)
    cv2.rectangle(f,(x1,y1-lh-bl-4),(x1+lw+6,y1),DARK,-1)
    cv2.putText(f,lbl,(x1+3,y1-bl-1),cv2.FONT_HERSHEY_SIMPLEX,0.5,ACCENT,1,cv2.LINE_AA)
    for kp in det.keypoints:
        cv2.circle(f,(int(kp.x*W),int(kp.y*H)),3,ACCENT,-1)
    return {"bbox":{"x1":x1,"y1":y1,"x2":x2,"y2":y2},"conf":round(float(sc),3)}

def draw_hands(f, lms_list, H, W, mode, snap_state):
    all_pts=[]
    for lms in lms_list:
        pts=[(int(l.x*W),int(l.y*H)) for l in lms]
        all_pts.append(pts)
        col=MODE_COL.get(mode,ACCENT)
        for a,b in HCONN:
            cv2.line(f,pts[a],pts[b],col,1,cv2.LINE_AA)
        for i,pt in enumerate(pts):
            r=6 if i in (4,8,12) else 3
            cv2.circle(f,pt,r,ACCENT,-1)
            cv2.circle(f,pt,r+1,col,1)
        if snap_state=="COCKED":
            cv2.circle(f,pts[4],14,(0,200,255),2)
    return all_pts

def draw_hud(f, fps, fidx, mode, n_faces, n_hands, saving, action):
    H,W=f.shape[:2]
    ov=f.copy()
    cv2.rectangle(ov,(0,0),(W,46),DARK,-1)
    cv2.addWeighted(ov,0.7,f,0.3,0,f)
    mc=MODE_COL.get(mode,(180,180,180))
    cv2.putText(f,f"[{mode}]",(10,32),cv2.FONT_HERSHEY_SIMPLEX,0.65,mc,2,cv2.LINE_AA)
    info=f"{'REC ' if saving else ''}FPS {fps:5.1f}  F#{fidx:05d}  face:{n_faces} hand:{n_hands}"
    (iw,_),_=cv2.getTextSize(info,cv2.FONT_HERSHEY_SIMPLEX,0.42,1)
    cv2.putText(f,info,(W-iw-8,28),cv2.FONT_HERSHEY_SIMPLEX,0.42,TXTCLR,1,cv2.LINE_AA)
    act=f"action: {action}"
    cv2.putText(f,act,(W-iw-8,44),cv2.FONT_HERSHEY_SIMPLEX,0.38,(100,255,180),1,cv2.LINE_AA)
    hint=" Q quit | C clear | Z undo | S shot | P panel | 1/2/3 col | +/- sz | L label"
    (_,hh),hbl=cv2.getTextSize(hint,cv2.FONT_HERSHEY_SIMPLEX,0.36,1)
    ov2=f.copy()
    cv2.rectangle(ov2,(0,H-hh-hbl-8),(W,H),DARK,-1)
    cv2.addWeighted(ov2,0.6,f,0.4,0,f)
    cv2.putText(f,hint,(6,H-hbl-3),cv2.FONT_HERSHEY_SIMPLEX,0.36,TXTCLR,1,cv2.LINE_AA)

def build_panel(frame, mode, snap_st, canvas, fps, fidx, n_faces,
                lms_list, gesture_names, action, label_mode, clf):
    ph=frame.shape[0]
    p=np.full((ph,PANEL_W,3),DARK,np.uint8)
    cv2.line(p,(0,0),(0,ph-1),PRIMARY,2)
    cv2.rectangle(p,(0,0),(PANEL_W,46),(30,30,44),-1)
    mc=MODE_COL.get(mode,PRIMARY)
    cv2.putText(p,mode,(8,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,mc,2,cv2.LINE_AA)
    cv2.line(p,(0,46),(PANEL_W,46),PRIMARY,1)
    y=56

    def tx(txt,yy,col=None,sc=0.40,bold=False):
        cv2.putText(p,txt,(10,yy),cv2.FONT_HERSHEY_SIMPLEX,sc,
                    col or TXTCLR,2 if bold else 1,cv2.LINE_AA)
        return yy+int(18*(sc/0.40))

    scol=(0,200,255) if snap_st=="COCKED" else (0,255,100) if snap_st=="COOLDOWN" else (80,80,120)
    y=tx(f"SNAP: {snap_st}",y,col=scol,bold=True)
    y+=4

    if label_mode:
        y=tx("LABEL MODE (0-9)",y,col=(255,100,100),bold=True)
        y=tx(f"training samples: {len(clf._X)}",y)
        y+=4

    # action
    y=tx(f"ACTION: {action}",y,col=(100,255,180),bold=True); y+=4

    # canvas info
    if mode!="NORMAL":
        y=tx(f"strokes: {len(canvas._strokes)}",y)
        bsz=canvas.sz; bcol=canvas.col
        cv2.circle(p,(PANEL_W//2,y+10),bsz+2,bcol,-1)
        cv2.circle(p,(PANEL_W//2,y+10),bsz+4,TXTCLR,1)
        y+=26; y+=6
    cv2.line(p,(10,y),(PANEL_W-10,y),(60,60,80),1); y+=8

    # faces / hands
    y=tx(f"faces: {n_faces}",y,col=ACCENT)
    for hi,(lms,gname) in enumerate(zip(lms_list,gesture_names)):
        if y>ph-40: break
        tip=lms[8]; y=tx(f"hand#{hi+1} {gname or '?'} idx({int(tip.x*1000)},{int(tip.y*1000)})",y,sc=0.36)

    # footer
    cv2.rectangle(p,(0,ph-34),(PANEL_W,ph),(30,30,44),-1)
    cv2.line(p,(0,ph-34),(PANEL_W,ph-34),PRIMARY,1)
    cv2.putText(p,f"fps {fps:5.1f}  f#{fidx:05d}",(10,ph-10),
                cv2.FONT_HERSHEY_SIMPLEX,0.40,TXTCLR,1,cv2.LINE_AA)
    return p

# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--camera",type=int,default=0)
    ap.add_argument("--min-conf",type=float,default=0.5,dest="min_conf")
    ap.add_argument("--headless",action="store_true")
    ap.add_argument("--no-panel",action="store_true")
    ap.add_argument("--json",action="store_true")
    args=ap.parse_args()

    face_path=dl_model("face")
    gest_path=dl_model("gesture")

    # camera
    cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
    if not cap.isOpened(): cap=cv2.VideoCapture(args.camera)
    if not cap.isOpened(): sys.exit("[error] cannot open camera")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    cap.set(cv2.CAP_PROP_FPS,30)

    print("[vision] warming up...",flush=True)
    for _ in range(20): cap.read(); time.sleep(0.02)
    fw=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[vision] camera {fw}x{fh}",flush=True)

    # detectors
    face_det=mpv.FaceDetector.create_from_options(
        mpv.FaceDetectorOptions(
            base_options=mpt.BaseOptions(model_asset_path=face_path),
            running_mode=mpv.RunningMode.IMAGE,
            min_detection_confidence=args.min_conf))

    gest_rec=mpv.GestureRecognizer.create_from_options(
        mpv.GestureRecognizerOptions(
            base_options=mpt.BaseOptions(model_asset_path=gest_path),
            running_mode=mpv.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5))

    snap=SnapDetector()
    canvas=Canvas(fw,fh)
    clf=ActionClassifier()
    logger=ActionLogger()
    mode="NORMAL"
    mode_until=0.0

    headless=args.headless
    show_panel=not args.no_panel
    saving=False; writer=None
    label_mode=False
    fidx=0; fps=0.0; t_prev=time.perf_counter()
    fails=0; action="idle"

    WIN="glasses -- vision"
    if not headless:
        cv2.namedWindow(WIN,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN,fw+(PANEL_W if show_panel else 0),fh)

    def mk_writer():
        os.makedirs("output",exist_ok=True)
        ts=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path=os.path.join("output",f"vision_{ts}.avi")
        vw=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*"XVID"),30.0,(fw,fh))
        print(f"[vision] recording -> {path}",flush=True)
        return vw

    print("[vision] running -- Q/ESC to quit",flush=True)

    try:
        while True:
            ok,frame=cap.read()
            if not ok:
                fails+=1
                if fails>=30:
                    print("[error] camera dead. Is something else using it?",flush=True); break
                time.sleep(0.04); continue
            fails=0; fidx+=1

            now=time.perf_counter()
            dt=now-t_prev; t_prev=now
            fps=0.9*fps+(0.1/dt if dt>0 else 0)

            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)

            # face detection
            fres=face_det.detect(mp_img)
            face_data=[draw_face(frame,d,fh,fw) for d in (fres.detections or [])]

            # gesture recognition (includes hand landmarks)
            gres=gest_rec.recognize(mp_img)
            hands_lms=gres.hand_landmarks or []
            gesture_names=[]
            for gi,g_list in enumerate(gres.gestures or []):
                gesture_names.append(g_list[0].category_name if g_list else "")

            # snap + mode
            snap_ev=snap.update(hands_lms[0] if hands_lms else None)
            if snap_ev=="single":
                mode=MODES[(MODES.index(mode)+1)%len(MODES)]
                mode_until=now+2.0; canvas.lift()
                print(f"[vision] mode -> {mode}",flush=True)
            elif snap_ev=="double":
                mode="DRAW_3D"; mode_until=now+2.0; canvas.lift()
                print("[vision] mode -> DRAW_3D",flush=True)

            # classify action
            first_lms=hands_lms[0] if hands_lms else None
            gname=gesture_names[0] if gesture_names else ""
            action=clf.predict(first_lms, gname)

            # drawing
            if mode in ("DRAW_2D","DRAW_3D") and first_lms:
                tip=first_lms[8]; mcp=first_lms[5]
                tx_,ty_=int(tip.x*fw),int(tip.y*fh)
                pen_down=tip.y<mcp.y
                if pen_down:
                    if not canvas._down: canvas.begin((tx_,ty_))
                    else: canvas.move((tx_,ty_),z=float(tip.z),mode=mode)
                    cv2.circle(frame,(tx_,ty_),canvas.sz+3,canvas.col,-1)
                    cv2.circle(frame,(tx_,ty_),canvas.sz+5,TXTCLR,1)
                else:
                    canvas.lift()
            else:
                canvas.lift()

            # draw overlays
            draw_hands(frame, hands_lms, fh, fw, mode, snap.state)
            if mode!="NORMAL": canvas.blit(frame)
            draw_hud(frame,fps,fidx,mode,len(face_data),len(hands_lms),saving,action)

            if now<mode_until:
                mc=MODE_COL.get(mode,PRIMARY)
                txt=f">> {mode} <<"
                (bw,bh),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,1.4,3)
                bx=(fw-bw)//2; by=fh//2
                cv2.rectangle(frame,(bx-14,by-bh-10),(bx+bw+14,by+10),DARK,-1)
                cv2.putText(frame,txt,(bx,by),cv2.FONT_HERSHEY_SIMPLEX,1.4,mc,3,cv2.LINE_AA)

            # log
            hand_log=[]
            for hi,lms in enumerate(hands_lms):
                tip=lms[8]
                hand_log.append({"hand":hi,"gesture":gesture_names[hi] if hi<len(gesture_names) else "","index_tip":{"x":round(tip.x,3),"y":round(tip.y,3),"z":round(tip.z,4)}})
            record={"ts":round(now,4),"frame":fidx,"fps":round(fps,1),"mode":mode,
                    "action":action,"snap":snap.state,"faces":len(face_data),
                    "hands":hand_log,"drawing":canvas._down,"strokes":len(canvas._strokes)}
            logger.log(record)
            if args.json: print(json.dumps(record),flush=True)

            if saving:
                if writer is None: writer=mk_writer()
                writer.write(frame)

            if not headless:
                if show_panel:
                    panel=build_panel(frame,mode,snap.state,canvas,fps,fidx,
                                      len(face_data),hands_lms,gesture_names,
                                      action,label_mode,clf)
                    display=np.concatenate([frame,panel],axis=1)
                else:
                    display=frame
                cv2.imshow(WIN,display)
                key=cv2.waitKey(1)&0xFF
                if key in (ord("q"),27): break
                elif key==ord("c"): canvas.clear()
                elif key==ord("z"): canvas.undo()
                elif key==ord("s"):
                    os.makedirs("output",exist_ok=True)
                    ts=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    pth=os.path.join("output",f"shot_{ts}.png")
                    cv2.imwrite(pth,frame); print(f"[vision] shot -> {pth}",flush=True)
                elif key==ord("p"):
                    show_panel=not show_panel
                    cv2.resizeWindow(WIN,fw+(PANEL_W if show_panel else 0),fh)
                elif key==ord("r"):
                    saving=not saving
                    if not saving and writer: writer.release(); writer=None
                elif key==ord("l"):
                    label_mode=not label_mode
                    print(f"[vision] label mode {'ON' if label_mode else 'OFF'}",flush=True)
                elif label_mode and ord("0")<=key<=ord("9"):
                    lid=key-ord("0")
                    clf.add(first_lms,lid)
                    print(f"[vision] labeled sample as {clf.LABELS.get(lid,'?')} (total {len(clf._X)})",flush=True)
                elif key in (ord("1"),ord("2"),ord("3")):
                    canvas.cidx=key-ord("1")
                elif key==ord("+") or key==43:
                    canvas.sz=min(30,canvas.sz+1)
                elif key==ord("-") or key==45:
                    canvas.sz=max(1,canvas.sz-1)
                elif key==ord("h"):
                    headless=True; cv2.destroyAllWindows()
            else:
                import msvcrt
                if msvcrt.kbhit():
                    ch=msvcrt.getwch()
                    if ch.lower()=="h":
                        headless=False
                        cv2.namedWindow(WIN,cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(WIN,fw+(PANEL_W if show_panel else 0),fh)
                    elif ch.lower()=="q": break

    except KeyboardInterrupt:
        print("\n[vision] stopped",flush=True)
    finally:
        face_det.close(); gest_rec.close()
        cap.release()
        if writer: writer.release()
        logger.close()
        cv2.destroyAllWindows()
        print(f"[vision] done -- {fidx} frames processed",flush=True)

if __name__=="__main__":
    main()
