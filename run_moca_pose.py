import argparse, json, os, sys
from pathlib import Path
from tqdm import tqdm

# ultralytics >=8.1
from ultralytics import YOLO

# COCO-17 skeleton (for anyone who wants to postproc/visualize later)
COCO17_EDGES = [
    (0,1),(0,2),(1,3),(2,4),(3,5),(4,6),(5,7),(6,8),
    (7,9),(8,10),(5,11),(6,12),(11,13),(12,14),(13,15),(14,16)
]

def find_videos(root: Path, glob_pattern: str):
    # MoCA uses *_0.avi (lateral), *_1.avi (ego), *_2.avi (frontal).  :contentReference[oaicite:2]{index=2}
    return sorted(root.rglob(glob_pattern))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moca_root", required=True,
                    help=r"Root folder that contains MoCA\data (e.g. I:\BIC\Dataset\MoCA\MoCA)")
    ap.add_argument("--out_dir", required=True,
                    help=r"Where to write results")
    ap.add_argument("--pattern", default="*.avi",
                    help="Glob for videos. Use *_2.avi for frontal only, *_0.avi for lateral, *_1.avi for ego.")
    ap.add_argument("--model", default="yolo11n-pose.pt",
                    help="Ultralytics pose model. Try yolo11m-pose.pt for better accuracy.")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default=None, help="cuda:0 | cpu")
    ap.add_argument("--save_vid", action="store_true", help="Also save rendered video with keypoints")
    args = ap.parse_args()

    root = Path(args.moca_root)
    # MoCA layout contains data/video/* with train/test/scenes per the paper/README.  :contentReference[oaicite:3]{index=3}
    video_root = root / "data" / "video"
    if not video_root.exists():
        # fallback if user points directly to ...\data
        video_root = root if (root / "video").exists() else root

    vids = find_videos(video_root, args.pattern)
    if not vids:
        sys.exit(f"No videos found under {video_root} with pattern {args.pattern}")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)
    # Ultralytics will draw and optionally save videos automatically if save=True.
    # We'll separately dump JSON predictions we control.  :contentReference[oaicite:4]{index=4}

    for vpath in vids:
        rel = vpath.relative_to(video_root)
        stem = rel.as_posix().replace("/", "__").replace("\\", "__")
        v_out_dir = out_root / stem
        v_out_dir.mkdir(parents=True, exist_ok=True)

        json_path = v_out_dir / "pred_keypoints.json"
        if json_path.exists():
            print(f"[skip] {rel} (already done)")
            continue

        print(f"[infer] {rel}")
        # stream=True yields per-frame Results. save=args.save_vid draws overlays.
        results = model.predict(
            source=str(vpath),
            stream=True,
            conf=args.conf,
            device=args.device,
            save=args.save_vid,
            project=str(v_out_dir),
            name="rendered"  # rendered/video.mp4 if save_vid
        )

        # Frame-wise store
        # Schema:
        # { "video": "<relative path>", "frames": [
        #     {"frame_idx": i, "width": W, "height": H,
        #      "instances": [{"id": k, "conf": conf, "box": [x1,y1,x2,y2],
        #                     "keypoints": [[x,y,score], *17]}] }
        # ]}
        out = {"video": rel.as_posix(), "frames": []}
        for i, r in enumerate(tqdm(results, desc=f"frames {rel}")):
            # r.orig_shape: (H, W); r.boxes.xyxy, r.boxes.conf; r.keypoints.xy, r.keypoints.conf
            H, W = int(r.orig_shape[0]), int(r.orig_shape[1])
            frame = {"frame_idx": i, "width": W, "height": H, "instances": []}
            if r.boxes is not None and r.keypoints is not None:
                xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes.xyxy is not None else []
                bconf = r.boxes.conf.cpu().numpy() if r.boxes.conf is not None else []
                kxy = r.keypoints.xy.cpu().numpy() if r.keypoints.xy is not None else []
                ksc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else []
                n = len(xyxy)
                for k in range(n):
                    kp = []
                    if k < len(kxy):
                        for j in range(kxy[k].shape[0]):  # 17
                            x, y = float(kxy[k][j,0]), float(kxy[k][j,1])
                            s = float(ksc[k][j]) if k < len(ksc) else 0.0
                            kp.append([x, y, s])
                    inst = {
                        "id": int(k),
                        "conf": float(bconf[k]) if k < len(bconf) else 0.0,
                        "box": [float(x) for x in xyxy[k].tolist()],
                        "keypoints": kp
                    }
                    frame["instances"].append(inst)
            out["frames"].append(frame)

        json_path.write_text(json.dumps(out), encoding="utf-8")
        print(f"[done] {json_path}")

if __name__ == "__main__":
    main()
