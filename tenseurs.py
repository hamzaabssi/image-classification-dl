import torch

# ==============================
# SCALAIRE — 0 dimension
# ==============================
s = torch.tensor(5.0)
print("Scalaire :", s)
print("Shape :", s.shape)      # torch.Size([]) = 0D
print("Valeur :", s.item())    # .item() → récupérer le nombre Python
print()

# ==============================
# VECTEUR — 1 dimension
# ==============================
# Rappel cours : x = (x1, x2, x3) les entrées d'un neurone
x = torch.tensor([2.0, 3.0, 4.0])
print("Vecteur x :", x)
print("Shape :", x.shape)      # torch.Size([3]) = 3 éléments
print()

# ==============================
# MATRICE — 2 dimensions
# ==============================
# Rappel cours : plusieurs étudiants × plusieurs caractéristiques
X = torch.tensor([
    [14.0, 16.0, 8.0],   # étudiant 1
    [10.0, 12.0, 5.0],   # étudiant 2
    [17.0, 15.0, 9.0]    # étudiant 3
])
print("Matrice X :", X)
print("Shape :", X.shape)      # torch.Size([3, 3]) = 3 lignes, 3 colonnes
print()

# ==============================
# TENSEUR 4D — pour les images
# ==============================
# (batch_size, channels, height, width)
# 32 images, 3 couleurs RGB, 224x224 pixels
images = torch.zeros(32, 3, 224, 224)
print("Shape batch images :", images.shape)


# ==============================
# OPERATIONS — lien avec z = w^T x + b
# ==============================
# Rappel cours : z = w1*x1 + w2*x2 + w3*x3 + b

x = torch.tensor([2.0, 3.0, 4.0])   # entrées
w = torch.tensor([0.5, -1.0, 0.3])  # poids
b = torch.tensor(1.0)               # biais

# Produit scalaire = w^T x
z = torch.dot(w, x) + b
print("z = w^T x + b =", z)
print("z value =", z.item())
print()

# ==============================
# GPU — envoyer sur ton RTX 3050
# ==============================
device = torch.device("cuda")

x_gpu = x.to(device)
w_gpu = w.to(device)
print("x sur GPU :", x_gpu.device)
print("w sur GPU :", w_gpu.device)