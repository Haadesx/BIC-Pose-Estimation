# # mp_pose_video_tasks.py
# import cv2, mediapipe as mp
# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision

# MODEL = r"I:\BIC\models\pose_landmarker_heavy.task"
# VIDEO = r"I:\BIC\Dataset\MoCA\MoCA\data\video\scenes\SCENE2_1.avi"  # frontal first

# BaseOptions = python.BaseOptions
# VisionRunningMode = vision.RunningMode
# PoseLandmarker = vision.PoseLandmarker
# PoseLandmarkerOptions = vision.PoseLandmarkerOptions

# opts = PoseLandmarkerOptions(
#     base_options=BaseOptions(model_asset_path=MODEL),
#     running_mode=VisionRunningMode.VIDEO,
#     num_poses=1,
#     min_pose_detection_confidence=0.5,
#     min_pose_presence_confidence=0.5,
#     min_tracking_confidence=0.5,
#     output_segmentation_masks=False
# )
# landmarker = PoseLandmarker.create_from_options(opts)

# cap = cv2.VideoCapture(VIDEO)
# fps = cap.get(cv2.CAP_PROP_FPS) or 30
# w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
# h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# out = cv2.VideoWriter("mp_pose_out.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))

# ts = 0  # ms
# # Use MP drawing utils for the **correct** skeleton connections
# from mediapipe import solutions
# from mediapipe.framework.formats import landmark_pb2
# while True:
#     ok, bgr = cap.read()
#     if not ok: break
#     rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
#     mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
#     result = landmarker.detect_for_video(mp_image, int(ts))

#     vis = bgr.copy()
#     if result.pose_landmarks:
#         lm = result.pose_landmarks[0]  # 33 landmarks
#         proto = landmark_pb2.NormalizedLandmarkList()
#         proto.landmark.extend([landmark_pb2.NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in lm])
#         solutions.drawing_utils.draw_landmarks(
#             vis, proto, solutions.pose.POSE_CONNECTIONS,
#             solutions.drawing_styles.get_default_pose_landmarks_style()
#         )
#     out.write(vis)
#     ts += 1000.0 / fps

# cap.release(); out.release()













































## NEW EDIT
# mp_pose_bridge_hands.py
import cv2, mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# === MODELS (you already downloaded these) ===
POSE_MODEL = r"I:\BIC\models\pose_landmarker_heavy.task"
HAND_MODEL = r"I:\BIC\models\hand_landmarker.task"

# === INPUT ===
VIDEO = r"I:\BIC\Dataset\MoCA\MoCA\data\video\scenes\SCENE2_1.avi"

# Aliases
BaseOptions = python.BaseOptions
VisionRunningMode = vision.RunningMode
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions

# Pose indices we care about (MediaPipe Pose 33 kp)
# Left: 13 = elbow, 15 = wrist. Right: 14 = elbow, 16 = wrist.
L_ELBOW, L_WRIST = 13, 15
R_ELBOW, R_WRIST = 14, 16

# Setup models
pose = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_segmentation_masks=False
))
hands = HandLandmarker.create_from_options(HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
))

# Drawing utils
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
POSE_STYLE = solutions.drawing_styles.get_default_pose_landmarks_style()
HAND_CONNECTIONS = solutions.hands.HAND_CONNECTIONS

def to_px(nlm, w, h):
    """Normalized landmark -> pixel tuple (x,y)."""
    return int(nlm.x * w), int(nlm.y * h)

def draw_bridge(vis, p1, p2, color=(0, 255, 255), thick=3):
    """Draws a thick line between two pixel points."""
    cv2.line(vis, p1, p2, color, thick, cv2.LINE_AA)

def draw_arm_chain(vis, pose_lmks, side: str, w: int, h: int):
    """Draw ELBOW→WRIST from pose for 'Left' or 'Right'."""
    if side == "Left":
        e_idx, w_idx = L_ELBOW, L_WRIST
    else:
        e_idx, w_idx = R_ELBOW, R_WRIST
    e = pose_lmks[e_idx]; wlm = pose_lmks[w_idx]
    # Optional: visibility gate (MediaPipe Pose gives 'visibility' field sometimes; Tasks API may omit → skip gate)
    pE, pW = to_px(e, w, h), to_px(wlm, w, h)
    draw_bridge(vis, pE, pW, color=(0, 255, 0), thick=4)
    return pW  # return pose-wrist pixel for bridging to hand

# IO
cap = cv2.VideoCapture(VIDEO)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("mp_pose_hands_out.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

ts = 0.0  # ms timestamp

while True:
    ok, bgr = cap.read()
    if not ok:
        break
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # --- Pose pass ---
    pose_res = pose.detect_for_video(mp_img, int(ts))
    vis = bgr.copy()
    pose_lm = None
    if pose_res.pose_landmarks:
        pose_lm = pose_res.pose_landmarks[0]
        proto = landmark_pb2.NormalizedLandmarkList()
        proto.landmark.extend([landmark_pb2.NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in pose_lm])
        # Draw the full body skeleton (thin), we'll reinforce arm separately
        solutions.drawing_utils.draw_landmarks(
            vis, proto, solutions.pose.POSE_CONNECTIONS, POSE_STYLE
        )

    # --- Hands pass ---
    hand_res = hands.detect_for_video(mp_img, int(ts))

    # Draw per-hand skeleton + ELBOW→WRIST and WRIST(pose)→WRIST(hand) bridge
    if pose_lm and hand_res and hand_res.hand_landmarks:
        for i, hlm in enumerate(hand_res.hand_landmarks):
            # Determine side from handedness (MediaPipe returns "Left"/"Right" from subject's POV)
            side = None
            if i < len(hand_res.handedness) and len(hand_res.handedness[i]) > 0:
                side = hand_res.handedness[i][0].category_name  # "Left" or "Right"
            # 1) Draw ELBOW→WRIST (pose)
            if side in ("Left", "Right"):
                pose_wrist_px = draw_arm_chain(vis, pose_lm, side, W, H)
            else:
                # fallback: just draw hand without bridge
                pose_wrist_px = None

            # 2) Draw the hand skeleton
            hand_proto = landmark_pb2.NormalizedLandmarkList()
            hand_proto.landmark.extend([landmark_pb2.NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in hlm])
            solutions.drawing_utils.draw_landmarks(
                vis, hand_proto, HAND_CONNECTIONS,
                # tweak thickness for clearer fingers
                solutions.drawing_utils.DrawingSpec(color=(50, 220, 220), thickness=2, circle_radius=2),
                solutions.drawing_utils.DrawingSpec(color=(0, 165, 255), thickness=2)  # connections
            )

            # 3) WRIST(pose) → WRIST(hand) bridge (landmark 0 in hand)
            if pose_wrist_px is not None:
                hand_wrist_px = to_px(hlm[0], W, H)
                draw_bridge(vis, pose_wrist_px, hand_wrist_px, color=(0, 255, 255), thick=3)

            # 4) (Optional) emphasize fingers by drawing wrist→each fingertip line
            #    (tips: 4=thumb, 8=index, 12=middle, 16=ring, 20=pinky)
            tips = [4, 8, 12, 16, 20]
            hw = to_px(hlm[0], W, H)
            for t in tips:
                tp = to_px(hlm[t], W, H)
                draw_bridge(vis, hw, tp, color=(255, 200, 0), thick=2)

            # Label side at wrist
            if side:
                x, y = to_px(hlm[0], W, H)
                cv2.putText(vis, side, (x+6, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

    elif hand_res and hand_res.hand_landmarks:
        # If pose missing, still draw hands
        for hlm in hand_res.hand_landmarks:
            hand_proto = landmark_pb2.NormalizedLandmarkList()
            hand_proto.landmark.extend([landmark_pb2.NormalizedLandmark(x=p.x, y=p.y, z=p.z) for p in hlm])
            solutions.drawing_utils.draw_landmarks(vis, hand_proto, HAND_CONNECTIONS)

    out.write(vis)
    ts += 1000.0 / fps

cap.release(); out.release()
print("Wrote mp_pose_hands_out.mp4")

