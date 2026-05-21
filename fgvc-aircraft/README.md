# FGVC-Aircraft Family Classification

Fine-grained visual classification of aircraft **families** (70 classes) using the [FGVC-Aircraft benchmark](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/).

---

## Project Overview

This project trains and evaluates four deep learning architectures for aircraft family classification:

| Model         | Params (M) | Type              |
|---------------|-----------|-------------------|
| SimpleCNN     | ~1.5      | Custom baseline   |
| ResNet-50     | ~25       | Pretrained        |
| EfficientNet-B0 | ~5.3    | Pretrained        |
| MobileNet-V2  | ~3.4      | Pretrained        |

Each image is **cropped to its bounding box** before being fed to the model, using the provided `images_box.txt` annotations.

---

## Dataset

**FGVC-Aircraft 2013b** — 10,000 images of 100 aircraft variants, grouped into 70 families.

| Split    | Samples |
|----------|---------|
| Train    | 3,334   |
| Val      | 3,333   |
| Test     | 3,333   |

Data files used:
- `data/images/` — JPEG images
- `data/images_box.txt` — bounding boxes (`image_id x1 y1 x2 y2`)
- `data/families.txt` — 70 class names
- `data/images_family_{train,val,test}.txt` — split files

---

## Architecture

```
fgvc-aircraft/
├── data/
│   ├── images/               ← 10,000 JPEGs (junction to dataset)
│   ├── processed/            ← pre-cropped images (optional cache)
│   └── *.txt                 ← annotation files
├── notebooks/
│   ├── 01_eda.ipynb          ← exploratory data analysis
│   ├── 02_draft_cnn.ipynb    ← SimpleCNN training
│   ├── 03_draft_resnet.ipynb ← ResNet-50 training
│   ├── 04_draft_efficientnet.ipynb
│   ├── 05_draft_mobilenet.ipynb
│   └── 06_final_notebook.ipynb ← full pipeline & comparison
├── src/
│   ├── dataset.py            ← AircraftFamilyDataset + get_dataloaders()
│   ├── transforms.py         ← train / val / test augmentations
│   ├── models.py             ← SimpleCNN, ResNet50, EfficientNetB0, MobileNetV2
│   ├── train.py              ← train_model() with early stopping
│   ├── evaluate.py           ← metrics, confusion matrix, ROC, learning curves
│   └── gradcam.py            ← GradCAM class + visualize_gradcam()
├── outputs/
│   ├── checkpoints/          ← saved .pth files (git-ignored)
│   └── figures/              ← saved plots (git-ignored)
├── app/
│   └── app.py                ← Streamlit demo app
├── requirements.txt
└── README.md
```

---

## Results

*(Placeholder — fill in after running notebooks 02–05)*

| Model           | Top-1 Acc | Top-5 Acc | F1 (weighted) |
|-----------------|-----------|-----------|---------------|
| SimpleCNN       | —         | —         | —             |
| ResNet-50       | —         | —         | —             |
| EfficientNet-B0 | —         | —         | —             |
| MobileNet-V2    | —         | —         | —             |

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify dataset loading

```bash
cd fgvc-aircraft
python -c "from src.dataset import get_dataloaders; tl,vl,tel,c,_ = get_dataloaders('data'); print(len(c), 'classes,', len(tl.dataset), 'train')"
```

Expected output: `70 classes, 3334 train`

### 3. Run notebooks in order

```bash
jupyter notebook notebooks/
```

Open and run `01_eda.ipynb` through `06_final_notebook.ipynb` in sequence.

### 4. Launch the Streamlit app

```bash
streamlit run app/app.py
```

---

## Requirements

- Python 3.10+
- PyTorch 2.0+ with CUDA (optional, CPU also works)
- See `requirements.txt` for full list
