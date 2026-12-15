"""
Vehicle detection / segmentation + ByteTrack tracking + line-crossing counter.

Works with both detection and segmentation models:
    # detection (boxes)
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26n_640_openvino_model
    # segmentation (coloured masks, like the SAM demo)
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26n-seg_640_openvino_model --save videos/out_seg.mp4

    # better bike detection (small two-wheelers need a bigger input size)
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26n_960_openvino_model --imgsz 960
    # Indian-traffic model (UVH-26, see README Step 2): best bike/auto detection
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/UVH-26-MV-YOLOv11-S_544x960_int8_openvino_model --imgsz 544 960 --line 0.8
    # best quality (catches far more bikes/cars; ~3 FPS on a laptop CPU, so save to a file)
    python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26s-seg_544x960_int8_openvino_model --imgsz 544 960 --line 0.8 --save videos/out_best.mp4
    # play at real-time speed (drops frames the CPU can't keep up with)
    python ai/count_vehicles.py --source videos/traffic.mp4 --realtime

Other sources: 0 (webcam), http://192.168.1.5:8080/video (phone "IP Webcam" app)
Keys: q = quit
"""

import argparse
import queue
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Model class name -> our label. Covers COCO (pretrained) and Indian-traffic
# models such as UVH-26 (IISc); names are matched case-insensitively.
NAME_TO_LABEL = {
    # two-wheelers
    "motorcycle": "bike", "bicycle": "bike", "bike": "bike",
    "two-wheeler": "bike", "two wheeler": "bike", "motorbike": "bike", "scooter": "bike",
    # three-wheelers
    "three-wheeler": "auto", "three wheeler": "auto", "auto": "auto",
    "autorickshaw": "auto", "auto-rickshaw": "auto", "auto rickshaw": "auto",
    # cars
    "car": "car", "hatchback": "car", "sedan": "car", "suv": "car", "muv": "car", "van": "car",
    # buses
    "bus": "bus", "mini-bus": "bus", "minibus": "bus", "tempo-traveller": "bus",
    # trucks / goods
    "truck": "truck", "lcv": "truck",
}
LABEL_ORDER = ["bike", "auto", "car", "bus", "truck"]


def class_map(model_names):
    """Map this model's class ids to our labels; also find bikes and persons."""
    vehicle, person = {}, None
    for cid, n in model_names.items():
        key = n.strip().lower()
        if key in NAME_TO_LABEL:
            vehicle[cid] = NAME_TO_LABEL[key]
        elif key == "person":
            person = cid
    if not vehicle:
        raise SystemExit(f"No known vehicle classes in model: {model_names}")
    bikes = {c for c, lab in vehicle.items() if lab == "bike"}
    labels = [lab for lab in LABEL_ORDER if lab in vehicle.values()]
    return vehicle, bikes, labels, person

TRACKER_CFG = str(Path(__file__).with_name("bytetrack_traffic.yaml"))

CLASS_COLORS = {
    "car": (255, 170, 0),
    "bike": (0, 200, 255),
    "auto": (0, 230, 120),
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
    p.add_argument(
        "--imgsz",
        type=int,
        nargs="+",
        default=[640],
        help="model input size, or height width for rectangular models (544 960)",
    )
    p.add_argument(
        "--conf", type=float, default=0.25, help="min confidence for car/bus/truck"
    )
    p.add_argument(
        "--bike-conf",
        type=float,
        default=0.12,
        help="min confidence for bikes (lower: two-wheelers score low)",
    )
    p.add_argument(
        "--rider-conf",
        type=float,
        default=0.25,
        help="min confidence for a person to be used as a bike rider",
    )
    p.add_argument(
        "--no-riders",
        action="store_true",
        help="don't use detected riders to recover missed bikes",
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
        "--roi-top",
        type=float,
        default=0.0,
        help="only run the model below this fraction of frame height (0.5 = bottom "
        "half): less work, faster; keep the counting line well inside it",
    )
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


class Groups:
    """Union-find over track IDs: a bike and its rider(s) become one vehicle."""

    def __init__(self):
        self.parent = {}

    def find(self, t):
        self.parent.setdefault(t, t)
        while self.parent[t] != t:
            self.parent[t] = self.parent[self.parent[t]]
            t = self.parent[t]
        return t

    def union(self, a, b, counted):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        root, child = min(ra, rb), max(ra, rb)  # keep the older (smaller) ID
        self.parent[child] = root
        if child in counted:  # already counted -> the merged vehicle is too
            counted.discard(child)
            counted.add(root)


def overlap(a, b):
    """Intersection over the smaller box's area."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / max(small, 1)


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


def draw_panel(frame, counts, labels, total, fps, frame_idx, n_frames):
    lines = [f"Vehicles: {total}", f"FPS: {fps:.1f}"] + [
        f"{k}: {counts[k]}" for k in labels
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
    args.imgsz = args.imgsz[0] if len(args.imgsz) == 1 else args.imgsz[:2]
    model = YOLO(args.model, task="segment" if "seg" in args.model else "detect")
    VEHICLE_CLASSES, BIKE_CLASSES, LABELS, PERSON = class_map(model.names)
    if PERSON is None:  # Indian-traffic models label the whole two-wheeler incl. rider
        args.no_riders = True
    bike_id = min(BIKE_CLASSES) if BIKE_CLASSES else None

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
    groups = Groups()  # bike + rider track IDs -> one vehicle
    rider_ids = set()  # person tracks that were ever seen on a bike
    counted = set()  # group roots already counted
    votes = defaultdict(Counter)  # group root -> label votes over its lifetime
    det_classes = list(VEHICLE_CLASSES) + ([] if args.no_riders else [PERSON])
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
        y0 = int(h * args.roi_top)
        result = model.track(
            frame[y0:] if y0 else frame,
            persist=True,
            tracker=args.tracker,
            imgsz=args.imgsz,
            conf=min(args.conf, args.bike_conf),
            classes=det_classes,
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
            if y0:  # back to full-frame coordinates
                boxes = [[x1, y1 + y0, x2, y2 + y0] for x1, y1, x2, y2 in boxes]
            ids = result.boxes.id.int().cpu().tolist()
            clss = result.boxes.cls.int().cpu().tolist()
            confs = result.boxes.conf.cpu().tolist()
            polys = result.masks.xy if result.masks is not None else [None] * len(ids)
            if y0 and result.masks is not None:
                polys = [p + np.array([0, y0], dtype=p.dtype) for p in polys]

            # Per-class confidence: a track is shown/counted once its best score
            # reaches its class threshold (bikes have a lower bar than cars).
            keep = []
            for i, (tid, cls, c) in enumerate(zip(ids, clss, confs)):
                best_conf[tid] = max(best_conf.get(tid, 0.0), c)
                if cls == PERSON:
                    need = args.rider_conf
                elif cls in BIKE_CLASSES:
                    need = args.bike_conf
                else:
                    need = args.conf
                if best_conf[tid] >= need:
                    keep.append(i)

            # Riders: link each person to the bike under them. A person on a
            # bike in this frame is hidden (the bike box is drawn); a person
            # that was on a bike earlier stands in for the bike when the
            # model misses it. Plain pedestrians are ignored.
            bike_idx = [i for i in keep if clss[i] in BIKE_CLASSES]
            drop = set()
            for i in keep:
                if clss[i] != PERSON:
                    continue
                best, j_best = 0.3, None
                for j in bike_idx:
                    o = overlap(boxes[i], boxes[j])
                    if o > best:
                        best, j_best = o, j
                if j_best is not None:
                    groups.union(ids[i], ids[j_best], counted)
                    rider_ids.add(ids[i])
                    x1, y1, x2, y2 = boxes[j_best]
                    a1, b1, a2, b2 = boxes[i]
                    boxes[j_best] = [min(x1, a1), min(y1, b1), max(x2, a2), max(y2, b2)]
                    drop.add(i)
                elif ids[i] in rider_ids:
                    clss[i] = bike_id  # rider without its bike this frame -> bike
                else:
                    drop.add(i)  # pedestrian
            keep = [i for i in keep if i not in drop]
            # two riders (pillion) on a bike whose box we lost: show it once
            seen_groups = set()
            dedup = []
            for i in keep:
                g = groups.find(ids[i])
                if g in seen_groups:
                    continue
                seen_groups.add(g)
                dedup.append(i)
            keep = dedup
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

                gid = groups.find(tid)
                # the model's class flickers (e.g. LCV/Bus/Truck on one tempo):
                # label = the class seen most often over the track's life
                votes[gid][name] += 1
                name = votes[gid].most_common(1)[0][0]
                prev = last_y.get(gid)
                if prev is not None and gid not in counted:
                    if (prev < line_y <= cy) or (prev > line_y >= cy):
                        counted.add(gid)
                        counts[name] += 1
                last_y[gid] = cy
                tid = gid  # show the vehicle's (group) ID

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
        if y0:
            cv2.line(frame, (0, y0), (w, y0), (120, 120, 120), 1)  # ROI edge
        draw_panel(frame, counts, LABELS, len(counted), fps, frame_idx, n_frames)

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
