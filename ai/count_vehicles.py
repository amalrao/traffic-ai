"""
Step 1B: Baseline vehicle detection + ByteTrack tracking + line-crossing counter.

Examples (run from project root):
    python ai/count_vehicles.py --source videos/traffic.mp4
    python ai/count_vehicles.py --source videos/traffic.mp4 --skip 2 --save videos/out.mp4
    python ai/count_vehicles.py --source http://192.168.1.5:8080/video      # phone "IP Webcam" app
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26n.pt   # PyTorch fallback

Keys: q = quit
"""
import argparse
import time
from collections import defaultdict

import cv2
from ultralytics import YOLO

# COCO class ids -> our labels (pretrained model). Week 1 fine-tune will replace this.
VEHICLE_CLASSES = {2: "car", 3: "bike", 5: "bus", 7: "truck"}

COLORS = {
    "car": (255, 170, 0),
    "bike": (0, 200, 255),
    "bus": (0, 120, 255),
    "truck": (180, 80, 255),
}


def parse_args():
    p = argparse.ArgumentParser(description="Vehicle counting baseline")
    p.add_argument("--source", required=True, help="video path, stream URL, or 0 for webcam")
    p.add_argument("--model", default="models/yolo26n_openvino_model")
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--line", type=float, default=0.6, help="counting line position, 0-1 of frame height")
    p.add_argument("--skip", type=int, default=1, help="process every Nth frame (2-3 helps on old CPUs)")
    p.add_argument("--width", type=int, default=960, help="resize frames to this width (0 = keep)")
    p.add_argument("--save", default="", help="optional output video path")
    p.add_argument("--no-show", action="store_true", help="don't open a window")
    return p.parse_args()


def draw_panel(frame, counts, total, fps):
    lines = [f"FPS: {fps:.1f}", f"TOTAL: {total}"] + [f"{k}: {counts[k]}" for k in VEHICLE_CLASSES.values()]
    h = 24 * len(lines) + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (190, 10 + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (20, 36 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    args = parse_args()
    model = YOLO(args.model, task="detect")

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = None

    last_y = {}            # track_id -> previous center y
    counted = set()        # track_ids already counted
    counts = defaultdict(int)
    frame_idx = 0
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if frame_idx % args.skip:
            continue

        if args.width and frame.shape[1] > args.width:
            scale = args.width / frame.shape[1]
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        h, w = frame.shape[:2]
        line_y = int(h * args.line)

        t0 = time.perf_counter()
        result = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=args.imgsz,
            conf=args.conf,
            classes=list(VEHICLE_CLASSES),
            verbose=False,
        )[0]
        dt = time.perf_counter() - t0
        fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 * (1 / dt)

        if result.boxes.id is not None:
            boxes = result.boxes.xyxy.int().cpu().tolist()
            ids = result.boxes.id.int().cpu().tolist()
            clss = result.boxes.cls.int().cpu().tolist()

            for (x1, y1, x2, y2), tid, cls in zip(boxes, ids, clss):
                name = VEHICLE_CLASSES.get(cls, "other")
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                prev = last_y.get(tid)
                if prev is not None and tid not in counted:
                    if (prev < line_y <= cy) or (prev > line_y >= cy):
                        counted.add(tid)
                        counts[name] += 1
                last_y[tid] = cy

                color = COLORS.get(name, (200, 200, 200))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} #{tid}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 3, color, -1)

        line_color = (0, 255, 0)
        cv2.line(frame, (0, line_y), (w, line_y), line_color, 2)
        draw_panel(frame, counts, len(counted), fps)

        if args.save:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.save, fourcc, src_fps / args.skip, (w, h))
            writer.write(frame)

        if not args.no_show:
            cv2.imshow("Traffic AI - Step 1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print("\n=== Final counts ===")
    print(f"Total: {len(counted)}")
    for k in VEHICLE_CLASSES.values():
        print(f"{k}: {counts[k]}")
    print(f"Avg inference FPS (smoothed): {fps:.1f}")


if __name__ == "__main__":
    main()
