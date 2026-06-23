import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns

# ============================================
# 1. DEVICE (GPU ou CPU)
# ============================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================
# 2. TRANSFORMS
# ============================================
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

valid_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================
# 3. CHARGER CIFAR-10
# ============================================
train_dataset = datasets.CIFAR10(
    root='./data', train=True, download=True, transform=train_transforms
)
valid_dataset = datasets.CIFAR10(
    root='./data', train=False, download=True, transform=valid_transforms
)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)

print(f"Train size: {len(train_dataset)} images")
print(f"Valid size: {len(valid_dataset)} images")
print(f"Classes: {train_dataset.classes}")

# ============================================
# 4. MODELE — Transfer Learning ResNet18
# ============================================
model = models.resnet18(pretrained=True)

# On gèle tous les paramètres (on ne les réentraîne pas)
for param in model.parameters():
    param.requires_grad = False

# On remplace uniquement la dernière couche pour 10 classes
# C'est ici qu'on applique : z = w^T x + b  (nn.Linear)
model.fc = nn.Linear(512, 10)

model = model.to(device)
print("\nModèle prêt !")
print(f"Dernière couche : {model.fc}")

# ============================================
# 5. LOSS + OPTIMISEUR
# ============================================
# CrossEntropyLoss = fonction de perte pour classification multi-classes
criterion = nn.CrossEntropyLoss()

# On optimise seulement les paramètres de la dernière couche
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# ============================================
# 6. BOUCLE D'ENTRAINEMENT
# ============================================
def train(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        # Envoyer sur GPU
        images, labels = images.to(device), labels.to(device)

        # --- FORWARD PASS ---
        outputs = model(images)           # ŷ = f(x)
        loss = criterion(outputs, labels) # L = CrossEntropy(ŷ, y)

        # --- BACKWARD PASS ---
        optimizer.zero_grad()  # Réinitialiser les gradients
        loss.backward()        # Calculer les gradients automatiquement
        optimizer.step()       # w = w - η × gradient

        # Statistiques
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    accuracy = 100 * correct / total
    avg_loss = total_loss / len(loader)
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():  # Pas de calcul de gradient en évaluation
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total
    avg_loss = total_loss / len(loader)
    return avg_loss, accuracy, all_preds, all_labels


# ============================================
# 7. ENTRAÎNEMENT — 5 EPOCHS
# ============================================
NUM_EPOCHS = 5
train_losses, val_losses = [], []
train_accs, val_accs = [], []

print("\n--- Début de l'entraînement ---")
for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = train(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc, preds, labels_list = evaluate(model, valid_loader, criterion, device)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] "
          f"| Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% "
          f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

# ============================================
# 8. SAUVEGARDER LE MODÈLE
# ============================================
torch.save(model.state_dict(), 'model.pth')
print("\nModèle sauvegardé : model.pth")

# ============================================
# 9. VISUALISATION — Courbes Loss & Accuracy
# ============================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(train_losses, label='Train Loss')
ax1.plot(val_losses, label='Val Loss')
ax1.set_title('Loss par Epoch')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()

ax2.plot(train_accs, label='Train Accuracy')
ax2.plot(val_accs, label='Val Accuracy')
ax2.set_title('Accuracy par Epoch')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.legend()

plt.tight_layout()
plt.savefig('training_curves.png')
print("Courbes sauvegardées : training_curves.png")

# ============================================
# 10. MATRICE DE CONFUSION
# ============================================
classes = train_dataset.classes
cm = confusion_matrix(labels_list, preds)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes, yticklabels=classes)
plt.title('Matrice de Confusion')
plt.ylabel('Vraie classe')
plt.xlabel('Classe prédite')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("Matrice de confusion sauvegardée : confusion_matrix.png")

print("\n✅ Projet terminé !")
print(f"Accuracy finale : {val_accs[-1]:.2f}%")