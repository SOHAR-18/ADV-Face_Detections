# Adv-Face_detection

Comprehensive README and run instructions for the Adv-Face_detection project.

## Project overview

This repository contains a small face-detection project. The code's entry point is `main.py`. The project uses OpenCV (for image/video capture and processing) and NumPy for array operations. The repository stores detection outputs and runtime logs in the `detections/`, `logs/`, and `snapshots/` folders.

This README explains how to set up a Python virtual environment on Windows (PowerShell), install dependencies, run the project, and troubleshoot common issues.

## Repository layout

- `main.py` - application entry point (run this to start detection)
- `requirements.txt` - Python dependencies
- `detections/` - (existing) folder for detection data or output images
- `logs/` - (existing) folder for runtime logs
- `snapshots/` - (existing) folder where face snapshots are stored

If any of these directories are empty, they are likely created and populated at runtime by the application.

## Prerequisites

- OS: Windows (PowerShell). Commands below assume the default shell is PowerShell (pwsh.exe).
- Python 3.8–3.11 recommended. Make sure `python` on PATH refers to the intended interpreter.
- 200+ MB free disk for snapshots/logs.

Optional system dependencies:
- FFmpeg (optional) — helpful for reading/writing a wide range of video formats. If OpenCV cannot open your video files, install FFmpeg and add it to PATH.
- GPU acceleration: the `opencv-python` wheel from PyPI does not include CUDA; enabling GPU processing requires building OpenCV with CUDA or using frameworks like PyTorch/TensorRT. See "Next steps".

## Exact Python dependencies

The project includes the following packages (taken from `requirements.txt`):

```
opencv-python>=4.5.0
numpy>=1.19.0
```

These will be installed by the instructions below.

## Quick setup (PowerShell)

Open PowerShell (pwsh) in the project root (`c:\Users\rosha\Desktop\Adv-Face_detection`) and run the commands below.

1. Create and activate a virtual environment

```powershell
python -m venv .venv
# Activate the venv in PowerShell
.\.venv\Scripts\Activate.ps1
```

2. Upgrade pip and install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

3. Run the project

```powershell
python main.py
```

Notes:
- If `main.py` accepts CLI options (for example `--source` or `--video`), inspect the file header or run `python main.py --help` to see available arguments. The project entrypoint may support reading from a webcam or a video file; check the code for the precise argument names.
- Example (common pattern, may vary):

```powershell
python main.py --source 0            # run using webcam index 0
python main.py --source video.mp4    # run using a video file
```

If those options don't exist, simply running `python main.py` will run the default behavior implemented by the script.

## Where outputs go

- `detections/` — may contain JSON or CSV records of detections or annotated frames.
- `snapshots/` — typically where cropped faces or example frames are saved.
- `logs/` — application logs; check here if the program writes runtime information or errors.

If you don't see these directories populated, check `main.py` for the code paths that write files and ensure the process has write permission to the project folder.

## Troubleshooting

- OpenCV can't open video/camera:
  - Ensure the camera is not used by another application.
  - For video files: install FFmpeg and add it to PATH if OpenCV cannot decode the file.
  - Try a simple OpenCV test to open the camera or a video file.

- ImportError for packages:
  - Verify you're running inside the activated virtual environment.
  - Re-run `pip install -r requirements.txt`.

- If you need GPU acceleration:
  - `opencv-python` from PyPI doesn't include CUDA. Use either a custom build of OpenCV with CUDA enabled or use a GPU-enabled detection pipeline (PyTorch + pretrained model) and adapt `main.py` accordingly.

## Next steps / Recommendations

- Inspect `main.py` to discover CLI options and tweak input sources, output paths, detection thresholds, or model files.
- Add a `--output` or `--config` CLI option if you want more flexible control over where snapshots/logs are written.
- If you plan to deploy this in production or on large inputs, consider adding unit tests and a small Dockerfile that pins OS-level dependencies (FFmpeg) and Python versions.

## Example: verifying installation

After installing requirements, run a quick check to ensure OpenCV and NumPy are available:

```powershell
python -c "import cv2, numpy as np; print('cv2', cv2.__version__, 'numpy', np.__version__)"
```

If that prints versions without errors, your environment is set up.

## Contact / attribution

This README was generated to help you run the project locally. If you want, I can also:

- Open `main.py` and add a short usage section (exact CLI options and examples).
- Add a minimal `run.ps1` script that encapsulates the venv creation and run steps.
- Create a `requirements-dev.txt` and a tiny test script that verifies basic functionality.

If you'd like any of the above, tell me which item(s) to do next.
