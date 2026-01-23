"""
TP INF6804 – Reconnaissance d’actions sportives (UCF101)

Ce script implémente une chaîne complète de reconnaissance d’actions
à partir de vidéos, basée sur des descripteurs HOG et deux méthodes
de classification simples.

Fonctionnalités principales :
- Découpage des vidéos en trames
- Extraction de descripteurs HOG
- Séparation entraînement / test (70 % / 30 %) par classe
- Classification par centroïde (vecteur moyen)
- Classification par k plus proches voisins (k-NN)
- Évaluation des performances par accuracy (au niveau vidéo)

Classes utilisées :
PushUps, HandstandPushups, Biking, PlayingCello, PlayingViolin
"""

import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier


# ============================================================
# Constantes globales
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLASSES = [
    "PushUps",
    "HandstandPushups",
    "Biking",
    "PlayingCello",
    "PlayingViolin"
]


# ============================================================
# Séparation Train / Test
# ============================================================

def split_videos(class_dir, train_ratio=0.7):
    """
    Sépare les vidéos d’une classe en ensembles d’entraînement et de test.

    Args:
        class_dir (str): Répertoire contenant les vidéos d’une classe.
        train_ratio (float): Proportion de vidéos utilisées pour l’entraînement.

    Returns:
        tuple[list[str], list[str]]:
            - liste des vidéos d’entraînement
            - liste des vidéos de test
    """
    videos = os.listdir(class_dir)
    np.random.shuffle(videos)
    split_idx = int(len(videos) * train_ratio)
    return videos[:split_idx], videos[split_idx:]


# ============================================================
# Extraction des trames vidéo
# ============================================================

def extract_frames(video_path, frame_step=25, resize=(128, 128)):
    """
    Extrait des trames d’une vidéo à intervalles réguliers.

    Args:
        video_path (str): Chemin vers la vidéo.
        frame_step (int): Une trame est extraite toutes les `frame_step` frames.
        resize (tuple[int, int]): Taille finale des trames.

    Returns:
        list[np.ndarray]: Liste de trames en niveaux de gris.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Impossible d’ouvrir la vidéo : {video_path}")

    frames = []
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % frame_step == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.resize(frame, resize)
            frames.append(frame)

        frame_id += 1

    cap.release()
    return frames


# ============================================================
# Extraction des descripteurs HOG
# ============================================================

def extract_hog_features(frames):
    """
    Calcule les descripteurs HOG pour une liste de trames.

    Args:
        frames (list[np.ndarray]): Trames en niveaux de gris.

    Returns:
        np.ndarray: Descripteurs HOG de dimension (nb_trames, nb_features).
    """
    features = []

    for frame in frames:
        hog_descriptor = hog(
            frame,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )
        features.append(hog_descriptor)

    return np.array(features)


# ============================================================
# Construction du jeu d'entraînement
# ============================================================

def build_train_features(data_dir, classes, train_ratio=0.7):
    """
    Construit le jeu d’entraînement à partir des vidéos et
    stocke les vidéos de test pour l’évaluation.

    Args:
        data_dir (str): Répertoire racine du dataset UCF101.
        classes (list[str]): Noms des classes.
        train_ratio (float): Proportion des vidéos utilisées pour l’entraînement.

    Returns:
        tuple:
            - X_train (np.ndarray): Descripteurs HOG d’entraînement.
            - y_train (np.ndarray): Labels correspondants.
            - test_videos (list[tuple]): (chemin vidéo, label réel)
    """
    X_train = []
    y_train = []
    test_videos = []

    for label, class_name in enumerate(classes):
        class_dir = os.path.join(data_dir, class_name)
        train_videos, test_videos_class = split_videos(class_dir, train_ratio)

        print(f"{class_name} → train: {len(train_videos)}, test: {len(test_videos_class)}")

        # Entraînement
        for video in train_videos:
            video_path = os.path.join(class_dir, video)
            frames = extract_frames(video_path)
            hog_feats = extract_hog_features(frames)
            X_train.append(hog_feats)
            y_train.append(np.full(len(hog_feats), label))

        # Test (stockage uniquement)
        for video in test_videos_class:
            test_videos.append((os.path.join(class_dir, video), label))

    X_train = np.vstack(X_train)
    y_train = np.hstack(y_train)

    return X_train, y_train, test_videos


# ============================================================
# Classification par centroïde
# ============================================================

def compute_class_centroids(X, y, num_classes):
    """
    Calcule le centroïde (vecteur moyen) de chaque classe.

    Args:
        X (np.ndarray): Descripteurs HOG.
        y (np.ndarray): Labels associés.
        num_classes (int): Nombre de classes.

    Returns:
        np.ndarray: Centroïdes de dimension (num_classes, nb_features).
    """
    centroids = []

    for c in range(num_classes):
        class_features = X[y == c]
        centroids.append(class_features.mean(axis=0))

    return np.array(centroids)


def classify_video_centroid(video_path, centroids, classes):
    """
    Classifie une vidéo par la méthode du centroïde.

    Args:
        video_path (str): Chemin vers la vidéo.
        centroids (np.ndarray): Centroïdes des classes.
        classes (list[str]): Noms des classes.

    Returns:
        str: Classe prédite.
    """
    frames = extract_frames(video_path)
    hog_feats = extract_hog_features(frames)
    video_descriptor = hog_feats.mean(axis=0)

    distances = np.linalg.norm(centroids - video_descriptor, axis=1)
    return classes[np.argmin(distances)]


# ============================================================
# Classification k-NN
# ============================================================

def train_knn(X, y, k=5):
    """
    Entraîne un classifieur k-NN.

    Args:
        X (np.ndarray): Descripteurs HOG d’entraînement.
        y (np.ndarray): Labels correspondants.
        k (int): Nombre de voisins.

    Returns:
        KNeighborsClassifier: Classifieur entraîné.
    """
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X, y)
    return knn


def classify_video_knn(video_path, knn, classes):
    """
    Classifie une vidéo par k-NN avec vote majoritaire des trames.

    Args:
        video_path (str): Chemin vers la vidéo.
        knn (KNeighborsClassifier): Classifieur entraîné.
        classes (list[str]): Noms des classes.

    Returns:
        str: Classe prédite.
    """
    frames = extract_frames(video_path)
    hog_feats = extract_hog_features(frames)
    predictions = knn.predict(hog_feats)

    return classes[np.bincount(predictions).argmax()]


# ============================================================
# Évaluation
# ============================================================

def evaluate_centroid(test_videos, centroids, classes):
    """
    Évalue la méthode du centroïde sur les vidéos de test.

    Returns:
        float: Accuracy.
    """
    correct = 0

    for video_path, true_label in test_videos:
        predicted = classify_video_centroid(video_path, centroids, classes)
        if predicted == classes[true_label]:
            correct += 1

    return correct / len(test_videos)


def evaluate_knn(test_videos, knn, classes):
    """
    Évalue la méthode k-NN sur les vidéos de test.

    Returns:
        float: Accuracy.
    """
    correct = 0

    for video_path, true_label in test_videos:
        predicted = classify_video_knn(video_path, knn, classes)
        if predicted == classes[true_label]:
            correct += 1

    return correct / len(test_videos)


# ============================================================
# Fonction principale
# ============================================================

def main():
    """
    Pipeline complet :
    - Séparation train / test (70 % / 30 %)
    - Entraînement des classifieurs
    - Évaluation des performances
    """
    data_dir = os.path.join(BASE_DIR, "UCF101")

    X_train, y_train, test_videos = build_train_features(
        data_dir, CLASSES, train_ratio=0.7
    )

    centroids = compute_class_centroids(X_train, y_train, len(CLASSES))
    knn = train_knn(X_train, y_train, k=5)

    acc_centroid = evaluate_centroid(test_videos, centroids, CLASSES)
    acc_knn = evaluate_knn(test_videos, knn, CLASSES)

    print("\n=== Résultats ===")
    print(f"Accuracy HOG + Centroïde : {acc_centroid:.2%}")
    print(f"Accuracy HOG + k-NN      : {acc_knn:.2%}")


if __name__ == "__main__":
    main()
