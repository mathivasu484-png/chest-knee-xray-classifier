# 🩻 Medical X-Ray Classifier — Chest vs Knee

A lightweight, high-accuracy image classifier that distinguishes **Chest (TB screening)** from **Knee** X-rays using transfer learning on **EfficientNet-B0**, achieving **99.89% test accuracy** with a ROC-AUC of **1.0000**.

---

## 📊 Results at a Glance

| Metric | Score |
|---|---|
| **Test Accuracy** | 99.89% |
| **ROC-AUC** | 1.0000 |
| **Avg Precision** | 1.0000 |
| **Chest F1** | 0.9992 |
| **Knee F1** | 0.9980 |
| Total Test Images | 878 |
| Correct Predictions | 877 |
| Wrong Predictions | 1 |

---

## 🗂️ Dataset

| Dataset | Source | License |
|---|---|---|
| Tuberculosis (TB) Chest X-Rays | [Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset) | Public |
| Digital Knee X-Ray | [Kaggle – tommyngx](https://www.kaggle.com/datasets/tommyngx/digital-knee-xray) | CC BY 4.0 |

### Split Summary

| Split | Chest | Knee | Total |
|---|---|---|---|
| Train | 2,940 | 1,155 | 4,095 |
| Val | 630 | 247 | 877 |
| Test | 630 | 248 | 878 |

---

## 🏗️ Model Architecture

- **Backbone:** EfficientNet-B0 (pretrained on ImageNet)
- **Strategy:** Two-phase fine-tuning
  - **Phase 1** — Classifier head only (5 epochs, 2,562 trainable params)
  - **Phase 2** — Top layers unfrozen (up to 15 epochs, 1,131,954 trainable params)
- **Early stopping** applied in Phase 2 (triggered at epoch 3)
- **Device:** CUDA (GPU)

---

## 🏋️ Training

### Phase 1 — Head only

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---|---|---|---|---|
| 1 | 0.2636 | 97.58% | 0.2208 | 99.89% |
| 2 | 0.2292 | 99.78% | 0.2174 | 99.89% |
| 3 | 0.2245 | 99.83% | 0.2157 | **100.00%** ✓ |
| 4 | 0.2223 | 99.88% | 0.2156 | 100.00% |
| 5 | 0.2232 | 99.85% | 0.2142 | 100.00% |

Best Val Acc: **100.00%**

### Phase 2 — Fine-tuning

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|---|---|---|---|---|
| 1 | 0.2197 | 99.88% | 0.2069 | 100.00% |
| 2 | 0.2122 | 99.98% | 0.2044 | 100.00% |
| 3 | 0.2117 | 99.90% | 0.2036 | 100.00% |

Early stopping triggered at epoch 3. Best Val Acc: **100.00%**

---

## 📁 Repository Structure

```
medical-xray-classifier/
│
├── data/                        # Dataset download & organisation scripts
│   └── prepare_dataset.py
│
├── models/
│   └── best_model.pth           # Saved best checkpoint
│
├── predictions/
│   ├── correct/
│   │   ├── chest/               # Correctly predicted chest X-rays
│   │   └── knee/                # Correctly predicted knee X-rays
│   └── wrong/
│       ├── chest/               # Chest images misclassified as knee
│       └── knee/                # Knee images misclassified as chest
│
├── train.py                     # Training script (two-phase)
├── evaluate.py                  # Evaluation & prediction saving
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/medical-xray-classifier.git
cd medical-xray-classifier
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download datasets (Kaggle API required)

```bash
kaggle datasets download -d tawsifurrahman/tuberculosis-tb-chest-xray-dataset
kaggle datasets download -d tommyngx/digital-knee-xray
```

### 4. Prepare the dataset

```bash
python data/prepare_dataset.py
```

### 5. Train

```bash
python train.py
```

### 6. Evaluate

```bash
python evaluate.py
```

---

## 📦 Requirements

```
torch
torchvision
efficientnet-pytorch
Pillow
scikit-learn
kaggle
```

See [`requirements.txt`](requirements.txt) for pinned versions.

---

## 📝 Notes

- Only **1 image out of 878** was misclassified on the test set.
- The two-phase training strategy allows fast convergence while preventing overfitting — Phase 2 early-stopped after just 3 epochs.
- Predictions are automatically sorted into `correct/` and `wrong/` folders for easy inspection.

---

## 📄 License

This project is released under the [MIT License](LICENSE).  
Dataset licenses: TB Chest X-Ray (public domain), Digital Knee X-Ray ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

---

## 🙏 Acknowledgements

- [EfficientNet paper](https://arxiv.org/abs/1905.11946) — Tan & Le, 2019
- Kaggle datasets by [tawsifurrahman](https://www.kaggle.com/tawsifurrahman) and [tommyngx](https://www.kaggle.com/tommyngx)
- PyTorch & torchvision teams
