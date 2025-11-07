# tv_keypoint_video.py
import cv2, torch
import torchvision
from torchvision.transforms.functional import to_tensor

device = "cuda" if torch.cuda.is_available() else "cpu"
weights = torchvision.models.detection.KeypointRCNN_ResNet50_FPN_Weights.COCO_V1
model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights=weights).to(device).eval()

def draw(img, kps):
    EDGES=[(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(0,5),(0,6),(0,1),(1,3),(0,2),(2,4)]
    for a,b in EDGES:
        xa,ya,va = kps[a]
        xb,yb,vb = kps[b]
        if va>0 and vb>0: cv2.line(img,(int(xa),int(ya)),(int(xb),int(yb)),(0,255,0),2)
    for x,y,v in kps:
        if v>0: cv2.circle(img,(int(x),int(y)),3,(255,0,0),-1)

cap=cv2.VideoCapture(r"I:\BIC\Dataset\MoCA\MoCA\data\video\scenes\SCENE1_2.avi")
fourcc=cv2.VideoWriter_fourcc(*"mp4v")
ret,frame=cap.read()
if not ret: raise SystemExit("could not open video")
h,w=frame.shape[:2]
out=cv2.VideoWriter("tv_out.mp4",fourcc,30,(w,h))
cap.set(cv2.CAP_PROP_POS_FRAMES,0)

while True:
    ret,frame=cap.read()
    if not ret: break
    with torch.no_grad():
        pred=model([to_tensor(frame).to(device)])[0]
    # take best person
    kps = pred["keypoints"][pred["scores"].argmax()].detach().cpu().numpy()  # [17,3]
    draw(frame, kps)
    out.write(frame)

cap.release(); out.release()
