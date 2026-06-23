import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# ============================================
# CONFIG PAGE
# ============================================
st.set_page_config(
    page_title="Image Classifier - Deep Learning",
    page_icon="🧠",
    layout="centered"
)

# ============================================
# CLASSES CIFAR-10
# ============================================
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

CLASSES_FR = ['Avion', 'Voiture', 'Oiseau', 'Chat', 'Cerf',
              'Chien', 'Grenouille', 'Cheval', 'Bateau', 'Camion']

EMOJIS = ['✈️', '🚗', '🐦', '🐱', '🦌',
          '🐶', '🐸', '🐴', '🚢', '🚛']

# ============================================
# CHARGER LE MODELE
# ============================================
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(512, 10)
    model.load_state_dict(torch.load('model.pth', map_location=device))
    model.eval()
    model = model.to(device)
    return model, device

# ============================================
# TRANSFORM IMAGE
# ============================================
def transform_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image).unsqueeze(0)  # Ajouter dimension batch

# ============================================
# PREDICTION
# ============================================
def predict(image, model, device):
    tensor = transform_image(image).to(device)

    with torch.no_grad():
        outputs = model(tensor)                        # Forward Pass
        probabilities = torch.softmax(outputs, dim=1)  # Softmax → probabilités
        confidence, predicted = probabilities.max(1)   # Classe avec max prob

    return predicted.item(), confidence.item(), probabilities[0].cpu().numpy()

# ============================================
# INTERFACE
# ============================================
st.title("🧠 Image Classifier")
st.markdown("**Deep Learning avec Transfer Learning (ResNet18) — CIFAR-10**")
st.markdown("---")

# Charger le modèle
with st.spinner("Chargement du modèle..."):
    model, device = load_model()

st.success(f"✅ Modèle chargé sur **{device}**")

st.markdown("---")

# Upload image
st.subheader("📤 Upload une image")
uploaded_file = st.file_uploader(
    "Choisir une image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Afficher l'image
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Image uploadée", use_column_width=True)

    # Prédiction
    with st.spinner("Analyse en cours..."):
        pred_idx, confidence, probabilities = predict(image, model, device)

    with col2:
        st.markdown("### Résultat")
        st.markdown(f"## {EMOJIS[pred_idx]} {CLASSES_FR[pred_idx]}")
        st.markdown(f"**Classe EN :** `{CLASSES[pred_idx]}`")
        st.markdown(f"**Confiance :** `{confidence*100:.1f}%`")

        # Barre de confiance
        st.progress(confidence)

    st.markdown("---")

    # Graphique des probabilités
    st.subheader("📊 Probabilités par classe")

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ['#FF4B4B' if i == pred_idx else '#4B8BFF' for i in range(10)]
    labels = [f"{EMOJIS[i]} {CLASSES[i]}" for i in range(10)]

    bars = ax.barh(labels, probabilities * 100, color=colors)
    ax.set_xlabel("Probabilité (%)")
    ax.set_title("Distribution des probabilités")
    ax.set_xlim(0, 100)

    # Ajouter les valeurs sur les barres
    for bar, prob in zip(bars, probabilities):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{prob*100:.1f}%', va='center', fontsize=9)

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.markdown("**🔍 Ce que le modèle a fait :**")
    st.markdown("""
    1. **Transform** → image redimensionnée en 224×224, normalisée
    2. **Forward Pass** → `z = w^T x + b` à travers ResNet18
    3. **Softmax** → conversion en probabilités (somme = 100%)
    4. **Argmax** → classe avec la probabilité la plus haute
    """)

else:
    # Message d'accueil
    st.info("👆 Upload une image pour commencer la classification !")

    st.markdown("### Classes supportées :")
    cols = st.columns(5)
    for i, (emoji, cls_fr) in enumerate(zip(EMOJIS, CLASSES_FR)):
        with cols[i % 5]:
            st.markdown(f"{emoji} **{cls_fr}**")

# Footer
st.markdown("---")
st.markdown("*Projet Deep Learning — ResNet18 Transfer Learning — PyTorch*")