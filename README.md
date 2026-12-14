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
