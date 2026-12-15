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
| **UVH-26 YOLOv11-S, 544x960 INT8** | **19** | **1** | **52** | 0 | **8** | **80** | 2.7 |

(First row uses line 0.6. Counts are model output, not yet checked against a manual count.)

**Credit:** UVH-26 dataset (CC BY 4.0) and models (Apache-2.0) by AIM @ IISc —
https://huggingface.co/datasets/iisc-aim/UVH-26 , arXiv:2511.02563.
