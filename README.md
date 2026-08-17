# ADV-Face_Detections

[Project badges — CI] [Model card] [License]

Advanced Face Detection & Pipeline
==================================

A complete end-to-end repository for advanced face detection: data preparation, model training, evaluation, inference (CLI & REST API), model export, and production deployment. This README documents technologies used, architecture, setup, and operational guidelines so you can reproduce, extend, and deploy accurate and performant face detection systems.

Table of contents
-----------------
- [Project overview](#project-overview)
- [Features](#features)
- [Technologies & Frameworks](#technologies--frameworks)
- [Architecture](#architecture)
- [Getting started (Quickstart)](#getting-started-quickstart)
- [Installation (local)](#installation-local)
- [Docker setup](#docker-setup)
- [Configuration](#configuration)
- [Data & Datasets](#data--datasets)
- [Preprocessing pipeline](#preprocessing-pipeline)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference (examples)](#inference-examples)
- [Serving (API)](#serving-api)
- [Model export & deployment](#model-export--deployment)
- [Performance & optimization](#performance--optimization)
- [Testing & CI/CD](#testing--cicd)
- [Security, privacy & ethics](#security-privacy--ethics)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements & references](#acknowledgements--references)
- [FAQ & troubleshooting](#faq--troubleshooting)

Project overview
----------------
This repository provides a modular pipeline for face detection research and production use-cases. It separates concerns into:
- Data ingestion and augmentation
- Model definitions and training scripts (PyTorch recommended)
- Evaluation suite for detection metrics (mAP, AP @ IoU thresholds)
- Inference utilities (batch, video, webcam)
- Serving: lightweight API (FastAPI) + optional Web UI
- Deployment tooling: ONNX/TensorRT/TF-Lite conversion, Docker images

Use cases:
- Real-time face detection on edge devices
- Batch processing of large image/video datasets
- Research to production experiments (model comparison & reproducible training)

Features
--------
- Support for state-of-the-art detectors: RetinaFace, YOLOv5/YOLOv8, MTCNN, CenterFace, RetinaNet/Detectron2 backbones
- Training recipes with PyTorch (transfer learning & custom heads)
- Augmentations with albumentations and imgaug
- Inference utilities: image, batch, video, webcam streams, and asynchronous REST API
- Export to ONNX and TensorRT for low-latency inference
- Evaluation scripts for WIDER FACE / FDDB datasets
- Dockerized reproducible environment and CI templates

Technologies & frameworks
-------------------------
- Languages: Python 3.8+ (primary), Bash
- ML frameworks: PyTorch (recommended), optionally TensorFlow/Keras
- Detection backbones & libs:
  - torchvision, detectron2 (optional)
  - YOLOv5 / YOLOv8 (Ultralytics) or custom PyTorch models
  - RetinaFace implementations, MTCNN (for face landmarking)
- Computer vision: OpenCV, Pillow
- Data augmentation: albumentations, imgaug
- Model conversion & acceleration:
  - ONNX, onnxruntime
  - TensorRT (NVIDIA), torchscript
  - TFLite (optional for mobile)
- REST API & serving: FastAPI / Uvicorn, Gunicorn (WSGI)
- Containerization & orchestration: Docker, docker-compose, optional Kubernetes manifests
- CI/CD: GitHub Actions templates (lint, unit tests, model integration tests, Docker build)
- Testing: pytest, flake8/black, type hints (mypy)
- Monitoring: Prometheus + Grafana instrumentation tips (optional)
- Packaging: pip requirements, optional Conda environment

Architecture
------------
High-level components:
- /data: raw, processed, splits
- /src
  - /src/models: model definitions & utilities
  - /src/train: training scripts & schedulers
  - /src/eval: evaluation tools & metrics
  - /src/infer: inference scripts for images/videos/live
  - /src/api: FastAPI server for inference
  - /src/utils: common utilities (IO, NMS, transforms)
- /notebooks: EDA & demo notebooks
- /deploy: Dockerfiles, k8s manifests, conversion scripts

ASCII diagram:
```
[Raw Images/Videos] -> [Preprocessing/Augmentation] -> [Training (PyTorch)] -> [Checkpoint]
                      \-> [Evaluation]                  -> [Export (ONNX/TorchScript)]
                                                           -> [Serving (FastAPI/Docker/Triton)]
```

Getting started (Quickstart)
---------------------------
1. Clone repository:
   git clone https://github.com/SOHAR-18/ADV-Face_Detections.git
2. Create a Python environment:
   python -m venv .venv && source .venv/bin/activate
3. Install dependencies:
   pip install -r requirements.txt
4. Download sample dataset (WIDER FACE subset) and place in `data/raw/wider/`
5. Run a quick inference demo:
   python src/infer/image_infer.py --weights checkpoints/best.pt --input examples/images/sample.jpg --output out.jpg

Installation (local)
--------------------
Recommended Python versions: 3.8, 3.9, 3.10.

Example steps:
- Create virtualenv:
  python -m venv .venv
  source .venv/bin/activate
- Install:
  pip install -U pip setuptools wheel
  pip install -r requirements.txt

Example requirements.txt (high level)
```
numpy
opencv-python
torch>=1.12
torchvision
onnx
onnxruntime
albumentations
fastapi
uvicorn[standard]
pillow
tqdm
pytest
```

Docker setup
------------
A Dockerfile is provided in `/deploy/Dockerfile`. Build and run:
- Build:
  docker build -t adv-face-detection:latest -f deploy/Dockerfile .
- Run (local API):
  docker run --gpus all -p 8000:8000 -v /models:/app/models adv-face-detection:latest

Use docker-compose for multi-service (API + model store + redis, etc).

Configuration
-------------
Central config file: `configs/default.yaml` (example). Use environment variables for secrets.

Example config keys:
- model:
  - name: yolov5
  - input_size: 640
  - score_thresh: 0.25
  - nms_thresh: 0.45
- training:
  - batch_size: 32
  - lr: 1e-3
  - num_epochs: 50
- data:
  - dataset_path: /data/wider
  - num_workers: 8

You can override with CLI flags or env vars:
export DATASET_PATH=/mnt/data/wider
python src/train/train.py --config configs/exp1.yaml

Data & Datasets
---------------
Supported/Recommended datasets:
- WIDER FACE (train/val/test) — good for diverse face detection
- FDDB — circle-based face annotations (conversion scripts included)
- Custom datasets — follow COCO format or provided conversion utilities

Dataset layout (COCO style recommended):
data/
  raw/
    wider/
  processed/
    train.json
    val.json
    images/

Preprocessing pipeline
----------------------
- Resize with aspect-ratio-preserving padding
- Augmentations: random crop, horizontal flip, color jitter, blur, photometric distortions, mosaic (for YOLO)
- Normalization to model's expected mean/std
- Bounding-box clipping & minimum size filter
- Landmark extraction (optional) for face alignment

Training
--------
General recommendations:
- Use mixed precision training (torch.cuda.amp) for speed and memory savings.
- Warmup LR for first few epochs.
- Use pretrained backbones when available.
- Checkpoint every N epochs and save best by validation mAP.

Example PyTorch training command:
```
python src/train/train.py \
  --config configs/yolov5_wider.yaml \
  --dataset data/processed/train.json \
  --val_dataset data/processed/val.json \
  --weights pretrained/backbone.pth \
  --epochs 50 \
  --batch-size 16 \
  --device 0
```

Key training knobs:
- optimizer: SGD with momentum or AdamW
- learning rate schedule: cosine or step LR
- augmentations: mosaic & mixup help detectors like YOLO

Evaluation
----------
Metrics:
- mAP (mean Average Precision) at IoU thresholds (0.5, 0.75, and 0.5:0.95)
- Precision, Recall, F1
- FPS for inference speed

Example:
```
python src/eval/eval.py --weights checkpoints/best.pt --dataset data/processed/val.json --iou-thres 0.5
```

Inference (examples)
--------------------
Image inference CLI:
```
python src/infer/image_infer.py --weights checkpoints/best.pt --input examples/images/img1.jpg --output out.jpg --score-thres 0.5
```

Batch folder inference:
```
python src/infer/batch_infer.py --weights checkpoints/best.pt --input-dir examples/images --output-dir out/
```

Video / webcam inference:
```
python src/infer/video_infer.py --weights checkpoints/best.pt --source 0
```

Sample minimal inference snippet (PyTorch + OpenCV):
```python
import cv2
import torch
from src.models.detector import Detector

model = Detector.load_from_checkpoint("checkpoints/best.pt").eval().to("cuda")
img = cv2.imread("examples/images/sample.jpg")
bboxes, scores = model.infer(img, conf_thresh=0.5)
# Draw boxes
for (x1,y1,x2,y2), s in zip(bboxes, scores):
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
cv2.imwrite("out.jpg", img)
```

Serving (API)
-------------
A production-ready FastAPI app is included in `src/api`. Example endpoints:
- POST /infer/image — accepts image file, returns JSON with bboxes and scores
- POST /infer/url — accept image URL
- POST /infer/batch — asynchronous batch job using Redis/Celery (optional)

Run locally:
```
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Example request (curl):
```
curl -X POST "http://localhost:8000/infer/image" -F "file=@examples/images/sample.jpg"
```

Model export & deployment
-------------------------
Export steps:
- Export PyTorch model to TorchScript or ONNX:
  - TorchScript: torch.jit.trace or scripted module
  - ONNX: torch.onnx.export with dynamic axes for variable batch size
- Validate ONNX model with onnxruntime (compare outputs)
- For NVIDIA servers, build TensorRT engine from ONNX using trtexec or python bindings
- For CPU inference, use onnxruntime with OpenVINO (optional)

Sample ONNX export:
```
python src/export/export_onnx.py --weights checkpoints/best.pt --out models/model.onnx --input-size 640
```

Performance & optimization
--------------------------
- Mixed precision (FP16) for training & inference
- Batch size tuning for throughput vs latency
- Quantization:
  - Post-training static quantization (int8) with calibration
  - Quantization-aware training (QAT) for better accuracy retention
- Pruning and knowledge distillation to compress models
- Use TensorRT (FP16/INT8) for GPU inference
- Use NMS param tuning (score threshold & IoU) to adjust precision/recall tradeoff

Testing & CI/CD
---------------
- Unit tests with pytest: `tests/test_utils.py`, `tests/test_infer.py`
- Integration tests: smoke tests that run a small model on a sample image
- GitHub Actions workflow:
  - on: [push, pull_request]
  - jobs: lint (flake8/black), tests (pytest), build-docker (optional)
- Add model artifact checks to ensure checkpoints are stored in Releases or an artifact store

Security, privacy & ethics
--------------------------
Face detection systems involve privacy-sensitive data. Follow these guidelines:
- Only use datasets you have permission to use; follow dataset licenses.
- When storing images, consider encryption at rest and access control.
- Mask or redact identifiable faces when sharing data publicly.
- Document and apply retention policies for data and logs.
- Consider bias and fairness evaluations across demographic groups.
- Provide a model card / datasheet explaining intended use, limitations, and performance.

Contributing
------------
We welcome contributions. Steps:
1. Fork the repo and create a feature branch.
2. Run tests and linting locally.
3. Open a pull request with a clear description & reference an issue when applicable.

Repository conventions:
- Use type hints and keep functions small
- Tests for new functionality
- Follow commit message conventions (Conventional Commits recommended)

License
-------
This project is licensed under the MIT License. See LICENSE file for details.

Acknowledgements & references
-----------------------------
- WIDER FACE dataset — Yang et al.
- RetinaFace paper, YOLO family (Ultralytics)
- albumentations, onnxruntime, TensorRT

FAQ & troubleshooting
---------------------
Q: My model gives few detections on small faces.
A: Increase input resolution, use multi-scale testing, or a detector trained for small faces (e.g., RetinaFace).

Q: Inference is slow on GPU.
A: Try batching, FP16 inference, or convert to TensorRT.

Q: How to reproduce results?
A: Use the provided `configs/` and `train` scripts. Ensure deterministic flags and seed are set. Save full training logs and checkpoints.

Contact
-------
Maintainer: SOHAR-18 (GitHub)
For questions or help, open an issue.

---

Replace placeholders (model names, dataset paths, and script names) with your project's exact file names and commands. If you want, I can:
- Create this README.md file in the repository for you,
- Or customize it to match exact scripts, model names, and dataset paths already in your codebase.
