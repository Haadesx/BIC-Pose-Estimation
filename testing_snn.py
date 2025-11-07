# mp_pose_bridge_hands_snnsmooth.py
import cv2, mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

POSE_MODEL = r"I:\BIC\models\pose_landmarker_heavy.task"
HAND_MODEL = r"I:\BIC\models\hand_landmarker.task"
VIDEO = r"I:\BIC\Dataset\MoCA\MoCA\data\video\scenes\SCENE2_1.avi"

BaseOptions = python.BaseOptions
VisionRunningMode = vision.RunningMode
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions

# Pose indices (MediaPipe 33):
L_ELBOW, L_WRIST = 13, 15
R_ELBOW, R_WRIST = 14, 16

# ---------- Simple LIF smoother (spiking membrane used as low-pass) ----------
import math
class LIF1D:
    def __init__(self, tau_ms=80.0, dt_ms=33.3):  # ~30 FPS default
        self.alpha = math.exp(-dt_ms / max(1e-6, tau_ms))
        self.v = None
    def __call__(self, x):
        if self.v is None: 
            self.v = float(x); 
        else:
            self.v = self.alpha * self.v + (1 - self.alpha) * float(x)
        return self.v

class KeypointSmoother:
    """Per-kp (x,y) LIF filters for body (33) and hands (21 each)."""
    def __init__(self, fps, tau_body=80.0, tau_hand=60.0):
        dt = 1000.0 / max(1.0, fps)
        self.body_x = [LIF1D(tau_body, dt) for _ in range(33)]
        self.body_y = [LIF1D(tau_body, dt) for _ in range(33)]
        self.hand_x = [LIF1D(tau_hand, dt) for _ in range(21)]
        self.hand_y = [LIF1D(tau_hand, dt) for _ in range(21)]
    def smooth_body(self, lmks, W, H):
        # lmks: list of normalized landmarks
        out = []
        for i,p in enumerate(lmks):
            x = self.body_x[i](p.x * W)
            y = self.body_y[i](p.y * H)
            out.append((int(x), int(y)))
        return out
    def smooth_hand(self, lmks, W, H):
        out = []
        for i,p in enumerate(lmks):
            x = self.hand_x[i](p.x * W)
            y = self.hand_y[i](p.y * H)
            out.append((int(x), int(y)))
        return out

def draw_bridge(vis, p1, p2, color=(0,255,255), thick=3):
    cv2.line(vis, p1, p2, color, thick, cv2.LINE_AA)

# ---------- Models ----------
pose = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1, min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5, min_tracking_confidence=0.5
))
hands = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2, min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6, min_tracking_confidence=0.6
))

from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
POSE_STYLE = solutions.drawing_styles.get_default_pose_landmarks_style()
HAND_CONNECTIONS = solutions.hands.HAND_CONNECTIONS

cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("mp_pose_hands_snnsmooth.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W,H))
ts = 0.0

# init SNN smoother
smoother = KeypointSmoother(fps=fps, tau_body=90.0, tau_hand=70.0)  # tune taus if needed

while True:
    ok, bgr = cap.read()
    if not ok: break
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    pose_res = pose.detect_for_video(mp_img, int(ts))
    vis = bgr.copy()

    pose_px = None
    if pose_res.pose_landmarks:
        lm = pose_res.pose_landmarks[0]
        # draw thin body
        proto = landmark_pb2.NormalizedLandmarkList()
        proto.landmark.extend([landmark_pb2.NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in lm])
        solutions.drawing_utils.draw_landmarks(vis, proto, solutions.pose.POSE_CONNECTIONS, POSE_STYLE)
        # smoothed elbow/wrist pixels
        B = smoother.smooth_body(lm, W, H)
        # left arm
        cv2.line(vis, B[L_ELBOW], B[L_WRIST], (0,255,0), 4, cv2.LINE_AA)
        # right arm
        cv2.line(vis, B[R_ELBOW], B[R_WRIST], (0,255,0), 4, cv2.LINE_AA)
        pose_px = B

    hand_res = hands.detect_for_video(mp_img, int(ts))
    if hand_res and hand_res.hand_landmarks:
        for i, hlm in enumerate(hand_res.hand_landmarks):
            # get side
            side = None
            if i < len(hand_res.handedness) and hand_res.handedness[i]:
                side = hand_res.handedness[i][0].category_name  # "Left"/"Right"
            Hpx = smoother.smooth_hand(hlm, W, H)  # 21 smoothed hand pts
            # draw hand skeleton (smoothed)
            for a,b in HAND_CONNECTIONS:
                cv2.line(vis, Hpx[a], Hpx[b], (0,165,255), 2, cv2.LINE_AA)
            for (x,y) in Hpx:
                cv2.circle(vis, (x,y), 2, (50,220,220), -1, cv2.LINE_AA)
            # bridge pose wrist -> hand wrist (LM0)
            if pose_px and side in ("Left","Right"):
                wr = L_WRIST if side=="Left" else R_WRIST
                draw_bridge(vis, pose_px[wr], Hpx[0], (0,255,255), 3)
                cv2.putText(vis, side, (Hpx[0][0]+6, Hpx[0][1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2, cv2.LINE_AA)

    out.write(vis)
    ts += 1000.0 / fps

cap.release(); out.release()
print("Wrote mp_pose_hands_snnsmooth.mp4")
