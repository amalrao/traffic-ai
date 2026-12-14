"""
Export YOLO26n to OpenVINO at a chosen image size.

Usage (from project root):
    python ai/export_model.py --imgsz 640
Output: models/yolo26n_640_openvino_model/
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--weights", default="models/yolo26n.pt")
args = p.parse_args()

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

weights = args.weights if Path(args.weights).exists() else "yolo26n.pt"
model = YOLO(weights)
out = Path(model.export(format="openvino", imgsz=args.imgsz))

name = Path(weights).stem
target = MODELS_DIR / f"{name}_{args.imgsz}_openvino_model"
if target.exists():
    shutil.rmtree(target)
shutil.move(str(out), str(target))

if Path("yolo26n.pt").exists():
    shutil.move("yolo26n.pt", str(MODELS_DIR / "yolo26n.pt"))

print(f"\nDone. OpenVINO model saved to: {target}")
