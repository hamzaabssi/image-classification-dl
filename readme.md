# Image Classification using Deep Learning

CNN-based image classifier using Transfer Learning (ResNet18) with PyTorch on CIFAR-10 dataset (60K images, 10 classes).

Achieved ~90% accuracy with data augmentation and full training pipeline from preprocessing to evaluation.

---

## Project Structure

```
├── main.py              # Code principal
├── training_curves.png  # Courbes Loss & Accuracy
├── confusion_matrix.png # Matrice de confusion
├── model.pth            # Modèle sauvegardé
└── README.md
```

## Classes

```
airplane | automobile | bird | cat | deer
dog | frog | horse | ship | truck
```

## Pipeline

```
Images CIFAR-10
      ↓
Transforms (Resize 224×224, Normalize, Data Augmentation)
      ↓
DataLoader (batch_size=32)
      ↓
ResNet18 pré-entraîné (Transfer Learning)
      ↓
Dernière couche → nn.Linear(512, 10)
      ↓
CrossEntropyLoss + Adam Optimizer
      ↓
5 Epochs d'entraînement
      ↓
Évaluation + Matrice de Confusion
```

## Concepts utilisés

- Transfer Learning (ResNet18 pré-entraîné sur ImageNet)
- Data Augmentation (RandomHorizontalFlip, RandomRotation)
- Forward Pass : `z = w^T x + b` → activation → `ŷ`
- Backward Pass : calcul automatique des gradients (autograd)
- Descente de gradient : `w = w - η × ∇L`
- CrossEntropyLoss pour classification multi-classes
- Matrice de confusion pour analyser les erreurs

## Installation

```bash
pip install torch torchvision matplotlib seaborn scikit-learn
```

## Usage

```bash
python main.py
```

## Results

| Metric | Value |
|--------|-------|
| Val Accuracy | ~90% |
| Epochs | 5 |
| Batch Size | 32 |
| Optimizer | Adam (lr=0.001) |
| Model | ResNet18 (Transfer Learning) |

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)
![CUDA](https://img.shields.io/badge/CUDA-enabled-green)