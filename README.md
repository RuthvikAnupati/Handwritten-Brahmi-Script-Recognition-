# Handwritten Brahmi Character Recognition using Deep Learning

A comparative study of deep learning architectures for recognizing handwritten Brahmi script characters, achieving **97% accuracy** using MobileNetV2.

---

## 📌 Project Overview

This project classifies **344 distinct handwritten Indic script characters** (transliterated Kannada/Sanskrit syllables such as `ka`, `kaa`, `ki`, `kee`, `ṭa`, `ṇa`, etc.) using transfer learning and deep learning models.

- **Total Images:** 7,880 PNG images
- **Number of Classes:** 344
- **Best Accuracy:** 97.00% (MobileNetV2)
- **Frameworks:** TensorFlow/Keras, PyTorch

---

## 📁 Project Structure

```
proj/
│
├── dlsip-vit (1) (1).ipynb         # Vision Transformer (ViT) - PyTorch
├── mobilenet-final-96.ipynb        # MobileNetV2 - Keras (Best Model)
├── mobilenet-final-96__.ipynb      # MobileNetV2 - Keras (Alternative)
├── densnet-dlsip_final.ipynb       # DenseNet121 - Keras
├── resnet_50_dlsip.ipynb           # ResNet-50 - Keras
├── efficientnetb0-dlsip_final.ipynb# EfficientNet-B0 - Keras
├── DLSIPP_vgg16_final.ipynb        # VGG16 - Keras
│
└── DL_SIP/
    └── DL_SIP/
        ├── data/                   # Raw dataset (344 class folders)
        └── RESULTS/                # Split dataset (train/val/test)
```

---

## 🧠 Models Compared

| Model            | Framework | Accuracy | F1-Score |
|------------------|-----------|----------|----------|
| **MobileNetV2**  | Keras     | **97.00%** | **0.96** |
| Vision Transformer (ViT) | PyTorch | 95.00% | 0.95 |
| DenseNet121      | Keras     | 92.00%   | 0.92     |
| EfficientNet-B0  | Keras     | 86.00%   | 0.86     |
| ResNet-50        | Keras     | 84.00%   | 0.84     |
| VGG16            | Keras     | 82.00%   | 0.82     |

---

## ⚙️ Methodology

1. **Dataset Split:** 70% Train / 20% Val / 10% Test using `split-folders`
2. **Data Augmentation:** Rotation (10°), Zoom (15%), Shear (15%), Shifts (20%)
3. **Transfer Learning:** ImageNet pretrained backbones with frozen base layers
4. **Classification Head:** GlobalAveragePooling → Dense (1024, ReLU) → Dropout (0.5) → Softmax (344)
5. **Optimizer:** Adam (lr=0.001) with `ReduceLROnPlateau` and `EarlyStopping`

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install tensorflow torch torchvision split-folders scikit-learn pandas numpy matplotlib seaborn
```

### 2. Split the Dataset
```python
import splitfolders
splitfolders.ratio("DL_SIP/DL_SIP/data", output="DL_SIP/DL_SIP/RESULTS", seed=42, ratio=(.7, .2, .1))
```

### 3. Train a Model
Open any notebook (e.g., `mobilenet-final-96.ipynb`) in Jupyter and run all cells.

---

## 📊 Tech Stack

- Python 3.10
- TensorFlow / Keras
- PyTorch / torchvision
- scikit-learn
- NumPy, Pandas, Matplotlib, Seaborn
- split-folders

---

## 📈 Results

- **MobileNetV2** achieved the highest accuracy of **97%** due to its inverted residual blocks that preserve fine handwriting stroke details.
- **Vision Transformer (ViT)** achieved **95%** by using self-attention to model long-range spatial relationships between character strokes.
- Heavier models like **VGG16** and **ResNet-50** underperformed due to overfitting caused by their large parameter counts on a small dataset.
