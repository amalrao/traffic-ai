"""
Export a YOLO model to OpenVINO (fast on Intel CPUs).

Usage (from project root):
    python ai/export_model.py --imgsz 640                          # detection  -> models/yolo26n_640_openvino_model
    python ai/export_model.py --weights yolo26n-seg.pt --imgsz 640 # segmentation -> models/yolo26n-seg_640_openvino_model
    python ai/export_model.py --weights models/best.pt --imgsz 640 # your trained model
    # wide video (16:9): export a rectangular model, ~40% less work than 960x960
    python ai/export_model.py --weights yolo26s-seg.pt --imgsz 544 960   # -> yolo26s-seg_544x960_openvino_model
    python ai/export_model.py --weights yolo26s-seg.pt --imgsz 544 960 --int8   # quantized, faster on CPU
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument(
    "--weights", default="yolo26n.pt", help="model name (auto-downloads) or path to .pt"
)
p.add_argument(
    "--imgsz", type=int, nargs="+", default=[640], help="size, or height width"
)
p.add_argument("--int8", action="store_true", help="INT8 quantization (faster on CPU)")
args = p.parse_args()

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Prefer a copy already in models/, else use as given (official names auto-download)
w = Path(args.weights)
if not w.exists() and (MODELS_DIR / w.name).exists():
    w = MODELS_DIR / w.name

model = YOLO(str(w))
imgsz = args.imgsz[0] if len(args.imgsz) == 1 else args.imgsz[:2]
out = Path(model.export(format="openvino", imgsz=imgsz, int8=args.int8))

size_tag = "x".join(map(str, args.imgsz[:2]))
target = MODELS_DIR / f"{w.stem}_{size_tag}{'_int8' if args.int8 else ''}_openvino_model"
if target.exists():
    shutil.rmtree(target)
shutil.move(str(out), str(target))

# Keep downloaded .pt files inside models/
downloaded = Path(w.name)
if downloaded.exists() and downloaded.parent == Path("."):
    shutil.move(str(downloaded), str(MODELS_DIR / downloaded.name))

print(f"\nDone. OpenVINO model saved to: {target}")
