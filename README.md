# PCB Anomaly Detection

A computer-vision application for detecting PCB defects by comparing a test board against multiple defect-free reference images.

The inspector combines:

- DINOv2 patch embeddings for structural differences
- SIFT feature matching and RANSAC homography alignment
- CIE-LAB color and texture differences
- Per-location variance-scaled Z-scores
- A Tkinter interface for selecting reference and test images

## Requirements

- Windows, macOS, or Linux with Python 3.11+
- At least two defect-free reference PCB images
- A CPU or CUDA-capable PyTorch installation

The current `requirements.txt` installs the CPU-compatible PyTorch package by default. The application automatically uses CUDA when it is available.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Run

From the repository root:

```powershell
python -m src.pcb_inspector
```

You can also run the file directly:

```powershell
python src/pcb_inspector.py
```

On first launch, PyTorch Hub downloads the DINOv2 `dinov2_vitb14` model. Internet access is required for that first model download.

The program asks you to select clean reference images first, then lets you select PCB images for inspection. It displays the classification and anomaly heatmap, and writes the leave-one-out diagnostic image to `loo_diagnostic.png`.

## Testing data: VisA PCB4

Testing was performed using the `PCB4` subset of the [Visual Anomaly (VisA) dataset](https://github.com/amazon-science/spot-diff). PCB4 contains normal and anomalous printed-circuit-board images; the dataset is not included in this repository.

Download the official VisA archive from Amazon S3:

```powershell
New-Item -ItemType Directory -Force .\data | Out-Null
Invoke-WebRequest `
  -Uri "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar" `
  -OutFile ".\data\VisA_20220922.tar"
tar -xf .\data\VisA_20220922.tar -C .\data
```

The extracted dataset contains the `pcb4` directory. Use images from its `Data/Images/Normal` and `Data/Images/Anomaly` folders as clean references and test inputs. The official dataset is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); follow the dataset repository for citation details.

## Project structure

```text
src/
├── backbones.py       # DINOv2 and torchvision model wrappers
├── pcb_inspector.py   # Main GUI and anomaly-detection pipeline
├── utils.py           # Shared utilities
└── __init__.py
requirements.txt       # Runtime dependencies
```

Copyright (c) 2026 Helitha
This software is completely free to use, modify, copy, and share however you like, for both personal and commercial projects.
You don't have to include any copyright notices, though feel free to give credit if you find this useful!
This software is provided "as is", without any warranties or guarantees. The author is not liable for any issues or damages that may come from using it.
## Notes

- Use several clean reference boards when possible; five to eight references are recommended by the application.
- Reference images should show the same PCB type and be captured under reasonably similar conditions.
- The repository intentionally excludes virtual environments, caches, generated diagnostics, and image datasets.

