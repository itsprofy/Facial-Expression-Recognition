# Facial Expression Recognition — MIDTERM Project

This repository contains code, pretrained models, and data layout for a facial expression recognition (FER) project used in the midterm assignment.

Contents

- `best/` — pretrained model and inference scripts (DNN-based face detection + Keras emotion model)
- `best2/` — second copy of pretrained model and an alternate `run_model.py` (same usage)
- `best.pt` — (binary) model checkpoint (PyTorch? — keep as-is)
- `data.yaml` — dataset paths and class names
- `images/` — training and validation image folders organized by emotion class
- `notebooke076098c44.ipynb` — notebook used during development/analysis

Quick description
This project uses a Keras model (`best_fer_model.keras`) to predict one of seven emotions: angry, disgust, fear, happy, neutral, sad, surprise. Face detection for inference uses OpenCV's DNN face detector (`deploy.prototxt` + `res10_300x300_ssd_iter_140000.caffemodel`) or Haar cascades in some scripts.

Getting started

1. Prerequisites

- Python 3.8+ recommended
- Install dependencies into a virtual environment. Example (Windows cmd.exe):

```
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install tensorflow opencv-python numpy
```

If you use conda, create and activate an environment and install the same packages.

2. Project structure (important paths)

- `best/best_fer_model.keras` — Keras model to load for inference
- `best/deploy.prototxt` and `best/res10_300x300_ssd_iter_140000.caffemodel` — DNN face detector files required by `best/run_model.py`
- `best/run_model.py` — real-time webcam inference using the DNN face detector
- `best/run_fer_on_image.py` — single-image inference example using a Haar cascade
- `data.yaml` — paths used for training/validation/test; check and update before training
- `images/` — contains `train`, `validation` folders organized by emotion

Usage examples

- Real-time webcam inference (uses `best_fer_model.keras` and the DNN face detector):

```
cd best
python run_model.py
```

- Single-image inference (edit `image_path` inside the script or pass a path) and run:

```
cd best
python run_fer_on_image.py
```

Notes

- The scripts expect model and detector files in the same folder as the script — ensure `best_fer_model.keras`, `deploy.prototxt`, and `res10_300x300_ssd_iter_140000.caffemodel` are all present.
- `data.yaml` currently references relative paths; update them if you move dataset folders.

How to add this project to GitHub and push (Windows cmd.exe examples)

If you want me to push to a GitHub repository, I need either:

- the remote repository URL (HTTPS or SSH) and that your local environment has valid credentials, or
- that you are already authenticated with the GitHub CLI (`gh`) on this machine.

Commands to run (or that I can run if you give permission / remote URL):

```
cd "d:\\University\\third year\\second semester\\neural\\MIDTERM"
git init
echo "*.keras" >> .gitignore
echo "*.caffemodel" >> .gitignore
echo "*.pt" >> .gitignore
git add --all
git commit -m "Initial commit — MIDTERM FER project and README"
# set remote (replace with your repo URL):
git remote add origin <YOUR_GIT_REMOTE_URL>
git branch -M main
git push -u origin main
```

If you prefer to create a repository from the GitHub website, create it there, then replace `<YOUR_GIT_REMOTE_URL>` above and run the last three commands.

Security & large files

- This repo has model binaries (`.keras`, `.pt`, `.caffemodel`) — consider using Git LFS for large files if you plan to push them to GitHub. Example:

```
git lfs install
git lfs track "*.caffemodel"
git add .gitattributes
```

Next steps I can take for you

- Initialize a git repo and make a local commit (I can do this now).
- If you provide a GitHub remote URL (or authenticate GH CLI), I can add the remote and push.
- Add a `requirements.txt` or a small script to run inference with a CLI argument for image path.

If you'd like me to proceed and push, please either provide the repository remote URL or confirm you want me to initialize the repo and stop before pushing so you can add the remote yourself.

---

Generated on: 2025-11-13
