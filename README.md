# Traffic AI — Indian Traffic Analytics System

Real-time vehicle detection, tracking, counting and traffic analytics on CPU.

**Stack:** YOLO26n (OpenVINO) · ByteTrack · OpenCV · FastAPI · PostgreSQL · Redis · React

## Folder structure

```
traffic-ai/
├── ai/            # detection, tracking, analytics
├── backend/       # FastAPI (Week 2)
├── frontend/      # React dashboard (Week 3)
├── models/        # exported models (git-ignored)
└── videos/        # input/output videos (git-ignored)
```

## Step 1 — Baseline (pretrained model)

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux: source venv/bin/activate)

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python ai/export_model.py
python ai/count_vehicles.py --source videos/traffic.mp4
```

Useful flags: `--skip 2` (faster), `--imgsz 320` (faster, less accurate), `--line 0.5`, `--save videos/out.mp4`.

## Results

| Model | Format | imgsz | FPS (ThinkPad T420, CPU) |
|---|---|---|---|
| yolo26n | PyTorch | 416 | _fill in_ |
| yolo26n | OpenVINO FP32 | 416 | _fill in_ |

## Step 2 — Indian-traffic model (UVH-26)

The COCO-pretrained model misses most two-wheelers and has no auto-rickshaw class.
We use the YOLOv11-S model released with **UVH-26** (IISc Bangalore), trained on
26,646 Indian CCTV frames with 14 India-specific classes (Two-wheeler, Three-wheeler,
Hatchback, Sedan, SUV, Bus, Truck, LCV, ...). `count_vehicles.py` maps them to
bike / auto / car / bus / truck by class name, so any model with these names works.

```bash
# download (57 MB) into models/uvh26/
curl -L -o models/uvh26/UVH-26-MV-YOLOv11-S.pt https://huggingface.co/iisc-aim/UVH-26/resolve/main/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt
# export: rectangular 544x960 (16:9 video) + INT8 for CPU speed
python ai/export_model.py --weights models/uvh26/UVH-26-MV-YOLOv11-S.pt --imgsz 544 960 --int8
python ai/count_vehicles.py --source videos/traffic.mp4 --model models/UVH-26-MV-YOLOv11-S_544x960_int8_openvino_model --imgsz 544 960 --line 0.8
```

Results on `videos/traffic.mp4` (counting line 0.8, Intel i5-7300U CPU):

| Model | bike | auto | car | bus | truck | total | FPS |
|---|---|---|---|---|---|---|---|
| yolo26n COCO, 640 | 0 | – | 35 | 3 | 1 | 39 | 7.7 |
| yolo26s-seg COCO, 544x960 INT8 | 14 | – | 47 | 3 | 5 | 69 | 2.0 |
| **UVH-26 YOLOv11-S, 544x960 INT8** | **19** | 0 | **52** | 0 | **9** | **80** | 2.2 |
| **Our yolo26n UVH-26, 544x960 INT8** (Step 3) | **22** | 1 | 46 | 2 | 4 | 75 | **4.6** |

(First row uses line 0.6. The last two rows were measured in the same session. FPS is the whole loop
(decode + infer + draw). Counts are model output, not yet checked against a manual count.)

## Step 3 — Our own nano model, fine-tuned on UVH-26

The S model is accurate but too slow for real time on a laptop CPU. We fine-tuned the
COCO-pretrained **yolo26n** (2.5 M params, 5.9 GFLOPs) on a 4000 train / 800 val subset of UVH-26
with 5 classes, on a free Colab T4: 60 epochs at 960 px, 2.05 h
(`ai/train/prepare_uvh26.py`, `ai/train/train_nano_colab.ipynb`).

Validation (800 UVH-26 val images, `best.pt`):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| bike | 0.899 | 0.811 | 0.913 | 0.709 |
| auto | 0.904 | 0.857 | 0.925 | 0.791 |
| car | 0.869 | 0.909 | 0.941 | 0.838 |
| bus | 0.839 | 0.762 | 0.866 | 0.751 |
| truck | 0.806 | 0.771 | 0.841 | 0.698 |
| **all** | **0.863** | **0.822** | **0.897** | **0.757** |

```bash
# put best.pt at models/yolo26n_uvh26.pt, then:
python ai/export_model.py --weights models/yolo26n_uvh26.pt --imgsz 544 960 --int8
python ai/count_vehicles.py --source videos/traffic.mp4 --model models/yolo26n_uvh26_544x960_int8_openvino_model --imgsz 544 960 --line 0.8
```

On traffic.mp4 it runs **2x faster** than the S model (4.6 vs 2.2 FPS) and finds more bikes (22 vs 19).
FP32 gives the same counts (74) as INT8, so quantization costs no accuracy here. Car/truck/bus
differ from the S model (the nano maps tempo-traveller to bus); a manual count will settle which is right.

**Credit:** UVH-26 dataset (CC BY 4.0) and models (Apache-2.0) by AIM @ IISc —
https://huggingface.co/datasets/iisc-aim/UVH-26 , arXiv:2511.02563.
