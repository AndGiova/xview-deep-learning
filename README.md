# Deep Learning for Satellite Imagery (xView)

Final project for the **Deep Learning** course at Universidad Politécnica de Madrid (UPM), developed by Andrea Giovanelli and Rasmus Solvang.

## Project Overview
This project tackles two core computer vision tasks using subsets of the **xView** satellite imagery dataset:
1. **Image Recognition (13 classes):** 18,746 training / 2,365 test crops (224×224).
2. **Object Detection (4 classes):** 7,606 training / 852 test tiles (640×640).

## Models & Key Results
- **Image Recognition:** Evaluated custom ffNNs (with class weighting, BatchNorm, L2, Dropout), custom CNNs (Data Augmentation, Label Smoothing, GAP, MixUp/CutMix), and Transfer Learning with pretrained backbones (`ResNet50`, `EfficientNetB0`, `ResNet50V2`).
  - **Best Model (`ResNet50V2`):** `78.99%` val accuracy | **`74.97%` hidden test accuracy** (Codabench).
- **Object Detection:** Compared single-stage (`YOLOv8` with tile-level oversampling) vs. two-stage (`Faster R-CNN` with ResNet50-FPN in PyTorch) detectors.
  - **Best Model (`Faster R-CNN`):** `32.06%` val mAP | **`25.32%` hidden test mAP** (Codabench).

## Tech Stack
- **Frameworks:** TensorFlow / Keras, PyTorch (`torchvision`), Ultralytics (YOLOv8)
- **Compute Environments:** Kaggle GPUs, Cesvima (UPM HPC)

## Repository Structure
- `FinalReport.pdf` — Complete technical report with architectures, training curves, confusion matrices, and analysis.
- `cnn_custom.ipynb` — notebook for the best custom cnn model.
- `cnn_transfer_learning.ipynb` — notebook for the best pre-trained cnn model.
- `detector_2_stages.ipynb` — notebook for the best detector model.


