# Project 18: CutMix Semantic Injector

## Objective
A Staff-Level semantic segmentation project implementing a highly efficient SegFormer architecture. To prevent late-stage overfitting and specifically improve performance on rare classes, we implement a custom semantic CutMix augmentation that injects patches of Rare classes (Flowers, Rocks) into dominant classes (Landscape).

## Environment Setup
It is recommended to use a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers albumentations opencv-python tqdm scikit-learn
```
*Note: `transformers` is required to leverage the pre-trained HuggingFace SegFormer architecture.*

## Dataset Structure
Place your dataset in the `data/` directory following this exact format:
```text
data/
├── train/
│   ├── images/  (RGB Images)
│   └── masks/   (1-Channel Grayscale Label Maps, indices 0-9)
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

## Training
To begin training the SegFormer model:
```bash
python train.py --epochs 50
```
This script incorporates the **Custom CutMix** logic directly in the training loop. It leverages PyTorch AMP to maintain high throughput during the heavy transformer forward passes.

## Inference & Evaluation
To test the inference speed and metrics:
```bash
python test.py
```
This verifies whether the `Segformer-b0` baseline meets the strict `< 50ms` per image constraint, while outputting a detailed confusion matrix to analyze the recall on the targeted "Flowers" and "Rocks" classes.
