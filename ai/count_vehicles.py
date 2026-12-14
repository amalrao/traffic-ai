"""
Vehicle detection / segmentation + ByteTrack tracking + line-crossing counter.

Works with both detection and segmentation models:
    # detection (boxes)
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26n_640_openvino_model
    # segmentation (coloured masks, like the SAM demo)
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26n-seg_640_openvino_model --save videos/out_seg.mp4

    # better bike detection (small two-wheelers need a bigger input size)
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26n_960_openvino_model --imgsz 960
    # play at real-time speed (drops frames the CPU can't keep up with)
    python ai/count_vehicles.py --source videos/traffic.mp4 --realtime

Other sources: 0 (webcam), http://192.168.1.5:8080/video (phone "IP Webcam" app)
Keys: q = quit
"""

import argparse
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class ids -> our labels (pretrained model). Step 2 fine-tune will replace this.
VEHICLE_CLASSES = {1: "bike", 2: "car", 3: "bike", 5: "bus", 7: "truck"}
BIKE_CLASSES = {1, 3}
LABELS = list(dict.fromkeys(VEHICLE_CLASSES.values()))  # unique, ordered
TRACKER_CFG = str(Path(__file__).with_name("bytetrack_traffic.yaml"))

CLASS_COLORS = {
    "car": (255, 170, 0),
    "bike": (0, 200, 255),
    "bus": (0, 120, 255),
    "truck": (180, 80, 255),
}

# Bright palette (BGR) for per-ID colouring
PALETTE = [
    (80, 200, 80),
    (60, 60, 230),
    (230, 80, 200),
    (40, 160, 240),
    (220, 120, 120),
    (60, 220, 220),
    (200, 60, 140),
    (120, 220, 60),
    (240, 160, 60),
    (160, 80, 230),
    (60, 140, 255),
    (200, 200, 60),
    (100, 100, 255),
    (255, 100, 160),
    (80, 230, 160),
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Vehicle counting with optional segmentation masks"
    )
    p.add_argument(
        "--source", required=True, help="video path, stream URL, or 0 for webcam"
    )
    p.add_argument("--model", default="models/yolo26n_640_openvino_model")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument(
        "--conf", type=float, default=0.25, help="min confidence for car/bus/truck"
    )
    p.add_argument(
        "--bike-conf",
        type=float,
        default=0.12,
        help="min confidence for bikes (lower: two-wheelers score low)",
    )
    p.add_argument("--tracker", default=TRACKER_CFG, help="tracker yaml")
    p.add_argument(
        "--realtime",
        action="store_true",
        help="for video files: play at real speed, dropping frames if the CPU is slower",
    )
    p.add_argument(
        "--line",
        type=float,
        default=0.6,
        help="counting line position, 0-1 of frame height",
    )
    p.add_argument("--skip", type=int, default=1, help="process every Nth frame")
    p.add_argument(
        "--width", type=int, default=960, help="resize frames to this width (0 = keep)"
    )
    p.add_argument(
        "--color-by",
        choices=["id", "class"],
        default="id",
        help="colour each vehicle by track ID or class",
    )
    p.add_argument(
        "--alpha", type=float, default=0.5, help="mask opacity (segmentation models)"
    )
    p.add_argument("--save", default="", help="optional output video path")
    p.add_argument("--no-show", action="store_true", help="don't open a window")
    return p.parse_args()


def pick_color(name, tid, color_by):
    if color_by == "class":
        return CLASS_COLORS.get(name, (200, 200, 200))
    return PALETTE[tid % len(PALETTE)]


class FrameReader:
    """Decodes frames in a background thread so decoding overlaps with inference.

    latest=True keeps only the newest frame (live cameras, --realtime): the
    display never lags behind; frames the CPU can't process are dropped.
    For files in realtime mode, reading is paced to the video's own FPS.
    """

    def __init__(self, cap, latest, pace_fps=0.0):
        self.cap, self.latest, self.pace_fps = cap, latest, pace_fps
        self.q = queue.Queue(maxsize=1 if latest else 8)
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        idx, t_start = 0, time.perf_counter()
        while not self.stopped:
            ok, frame = self.cap.read()
            if not ok:
                break
            idx += 1
            if self.pace_fps:
                wait = t_start + idx / self.pace_fps - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            if self.latest:
                try:
                    self.q.get_nowait()  # drop the stale frame
                except queue.Empty:
                    pass
                self.q.put((idx, frame))
            else:
                while not self.stopped:
                    try:
                        self.q.put((idx, frame), timeout=0.1)
                        break
                    except queue.Full:
                        pass
        while not self.stopped:  # end-of-stream marker
            try:
                self.q.put(None, timeout=0.1)
                break
            except queue.Full:
                pass

    def read(self):
        return self.q.get()

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=2)  # let it finish before cap.release()


def draw_panel(frame, counts, total, fps, frame_idx, n_frames):
    lines = [f"Vehicles: {total}", f"FPS: {fps:.1f}"] + [
        f"{k}: {counts[k]}" for k in LABELS
    ]
    if n_frames > 0:
        lines.append(f"Frame: {frame_idx}/{n_frames}")
    h = 24 * len(lines) + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (210, 10 + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, text in enumerate(lines):
        color = (0, 255, 255) if i == 0 else (255, 255, 255)
        cv2.putText(
            frame,
            text,
            (20, 36 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            1,
            cv2.LINE_AA,
        )


def main():
    args = parse_args()
    model = YOLO(args.model, task="segment" if "seg" in args.model else "detect")

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    live = isinstance(src, int) or str(src).lower().startswith(("http", "rtsp"))
    reader = FrameReader(
        cap,
        latest=live or args.realtime,
        pace_fps=src_fps if (args.realtime and not live) else 0.0,
    )
    writer = None

    last_y = {}
    best_conf = {}  # track id -> highest confidence seen
    counted = set()
    counts = defaultdict(int)
    fps = 0.0
    infer_times = []
    n_processed = 0
    t_prev = t_begin = time.perf_counter()

    while True:
        item = reader.read()
        if item is None:
            break
        frame_idx, frame = item
        if frame_idx % args.skip:
            continue

        if args.width and frame.shape[1] > args.width:
            scale = args.width / frame.shape[1]
            frame = cv2.resize(
                frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )

        h, w = frame.shape[:2]
        line_y = int(h * args.line)

        t0 = time.perf_counter()
        result = model.track(
            frame,
            persist=True,
            tracker=args.tracker,
            imgsz=args.imgsz,
            conf=min(args.conf, args.bike_conf),
            classes=list(VEHICLE_CLASSES),
            verbose=False,
        )[0]
        now = time.perf_counter()
        n_processed += 1
        if n_processed > 10:  # ignore warm-up frames
            infer_times.append(now - t0)
        # displayed FPS = whole loop (decode + inference + drawing), not just the model
        loop_dt = now - t_prev
        t_prev = now
        fps = 1 / loop_dt if fps == 0 else 0.9 * fps + 0.1 * (1 / loop_dt)

        if result.boxes.id is not None:
            boxes = result.boxes.xyxy.int().cpu().tolist()
            ids = result.boxes.id.int().cpu().tolist()
            clss = result.boxes.cls.int().cpu().tolist()
            confs = result.boxes.conf.cpu().tolist()
            polys = result.masks.xy if result.masks is not None else [None] * len(ids)

            # Per-class confidence: a track is shown/counted once its best score
            # reaches its class threshold (bikes have a lower bar than cars).
            keep = []
            for i, (tid, cls, c) in enumerate(zip(ids, clss, confs)):
                best_conf[tid] = max(best_conf.get(tid, 0.0), c)
                need = args.bike_conf if cls in BIKE_CLASSES else args.conf
                if best_conf[tid] >= need:
                    keep.append(i)
            boxes = [boxes[i] for i in keep]
            ids = [ids[i] for i in keep]
            clss = [clss[i] for i in keep]
            polys = [polys[i] for i in keep]

            # 1) masks first (one blended layer)
            if result.masks is not None:
                mask_layer = frame.copy()
                for poly, tid, cls in zip(polys, ids, clss):
                    if poly is not None and len(poly) >= 3:
                        name = VEHICLE_CLASSES.get(cls, "other")
                        cv2.fillPoly(
                            mask_layer,
                            [poly.astype(np.int32)],
                            pick_color(name, tid, args.color_by),
                        )
                cv2.addWeighted(mask_layer, args.alpha, frame, 1 - args.alpha, 0, frame)

            # 2) boxes, labels, counting
            for (x1, y1, x2, y2), tid, cls in zip(boxes, ids, clss):
                name = VEHICLE_CLASSES.get(cls, "other")
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                prev = last_y.get(tid)
                if prev is not None and tid not in counted:
                    if (prev < line_y <= cy) or (prev > line_y >= cy):
                        counted.add(tid)
                        counts[name] += 1
                last_y[tid] = cy

                color = pick_color(name, tid, args.color_by)
                thickness = 1 if result.masks is not None else 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                cv2.putText(
                    frame,
                    f"ID:{tid} {name}",
                    (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

        cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 0), 2)
        draw_panel(frame, counts, len(counted), fps, frame_idx, n_frames)

        if args.save:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.save, fourcc, src_fps / args.skip, (w, h))
            writer.write(frame)

        if not args.no_show:
            cv2.imshow("Traffic AI", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    reader.stop()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_begin
    print("\n=== Final counts ===")
    print(f"Total: {len(counted)}")
    for k in LABELS:
        print(f"{k}: {counts[k]}")
    if infer_times:
        print(f"Avg inference FPS: {len(infer_times) / sum(infer_times):.1f}")
    print(f"Overall FPS (decode+infer+draw): {n_processed / elapsed:.1f}")


if __name__ == "__main__":
    main()
