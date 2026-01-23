# TP INF6804 – Reconnaissance d’actions sportives (UCF101)

## Introduction

Ce projet s’inscrit dans le cadre d'un TP **INF6804 – Vision par ordinateur** de **Polytechnique Montréal** et a pour objectif de mettre en œuvre une chaîne complète de **reconnaissance d’actions humaines à partir de vidéos**.

À partir du dataset **UCF101**, nous cherchons à classifier automatiquement des vidéos représentant différentes actions sportives ou artistiques. Le travail repose sur une approche classique de vision par ordinateur, combinant :
- une **extraction de trames vidéo**,
- le calcul de **descripteurs visuels HOG (Histogram of Oriented Gradients)**,
- et des **méthodes de classification supervisée**.

Deux stratégies de classification sont comparées :
1. **Classification par centroïde**, basée sur le vecteur moyen des descripteurs de chaque classe.
2. **Classification par k plus proches voisins (k-NN)**, avec vote majoritaire au niveau des trames.

L’objectif principal n’est pas d’atteindre des performances de pointe, mais de **comprendre et implémenter chaque étape du pipeline**, depuis le traitement des données brutes jusqu’à la prédiction finale sur une vidéo test.

## Classes considérées

Pour simplifier l’étude et limiter le coût de calcul, seules cinq classes du dataset UCF101 sont utilisées :
- `PushUps`
- `HandstandPushups`
- `Biking`
- `PlayingCello`
- `PlayingViolin`

Ces classes présentent des mouvements variés, permettant d’évaluer la capacité des descripteurs HOG à capturer des informations discriminantes liées à l’action.

## 1. Extraction des trames vidéo avec OpenCV

La reconnaissance d’actions à partir de vidéos nécessite, dans un premier temps, de transformer chaque vidéo en une **séquence d’images fixes**, appelées *trames*. Cette étape est essentielle car les descripteurs visuels utilisés par la suite (HOG) s’appliquent sur des images individuelles.

les vidéos sont d’abord **séparées en deux groupes distincts** :
- un **ensemble d’entraînement**, utilisé pour apprendre les modèles de classification ;
- un **ensemble de test**, utilisé uniquement pour évaluer les performances finales.

L’extraction des trames est appliquée de la même manière sur ces deux ensembles afin de garantir une évaluation équitable.

### 1.1 Lecture des vidéos

Les vidéos du dataset **UCF101** sont lues à l’aide de la bibliothèque **OpenCV**, via la classe `cv2.VideoCapture`. Cette classe permet d’accéder séquentiellement aux trames successives d’une vidéo.

Chaque vidéo est parcourue image par image jusqu’à la fin du flux, ce qui permet d’extraire un sous-ensemble représentatif des trames.

### 1.2 Sous-échantillonnage temporel

Les vidéos contiennent généralement plusieurs centaines de trames, dont beaucoup sont très similaires. Afin de réduire le coût de calcul tout en conservant l’information essentielle liée à l’action, un **sous-échantillonnage temporel** est appliqué.

j'ai choisi d'extraire une trame toutes les `25` images (`frame_step = 25`).  
Ce paramètre représente un **compromis** :
- un pas trop faible augmente le temps de calcul sans apporter beaucoup d’information supplémentaire ;
- un pas trop élevé peut entraîner une perte d’information et dégrader les performances de classification.

### 1.3 Prétraitement des trames

Chaque trame extraite subit deux opérations de prétraitement identiques, que la trame appartienne à l’ensemble d’entraînement ou de test :

- **Conversion en niveaux de gris**, afin de se concentrer sur la structure et les gradients de l’image plutôt que sur l’information de couleur :

  ```python
  frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
  ```

- **Redimensionnement à une taille fixe de 128 × 128 pixels**
  ```python
  frame = cv2.resize(frame, resize)
  ```
  Ce redimensionnement garantit une dimension constante des images, condition nécessaire pour l’extraction cohérente des descripteurs HOG.

## 2. Extraction des descripteurs HOG

Une fois les trames vidéo extraites et prétraitées, l’étape suivante consiste à représenter chaque image par un **descripteur visuel** permettant de capturer l’information pertinente pour la reconnaissance d’actions. nous utilisons les **descripteurs HOG (Histogram of Oriented Gradients)**.

### 2.1 Principe des descripteurs HOG

Les descripteurs HOG reposent sur l’idée que la **structure locale des gradients** d’une image est particulièrement discriminante pour la reconnaissance de formes et de mouvements humains.  
Ils consistent à :
- calculer les gradients de l’image ;
- quantifier leur orientation dans des histogrammes locaux ;
- normaliser ces histogrammes afin de rendre le descripteur plus robuste aux variations d’illumination et de contraste.

Les descripteurs HOG sont largement utilisés pour la détection et la reconnaissance d’êtres humains, ce qui en fait un choix pertinent pour la reconnaissance d’actions sportives.

### 2.2 Paramétrage du descripteur HOG

les descripteurs HOG sont calculés à l’aide de la fonction `hog` de la bibliothèque `scikit-image`, avec les paramètres suivants :

- **orientations = 9**  
  Nombre de directions de gradients prises en compte dans chaque histogramme.

- **pixels_per_cell = (8, 8)**  
  Taille des cellules élémentaires sur lesquelles les histogrammes de gradients sont calculés.

- **cells_per_block = (2, 2)**  
  Nombre de cellules regroupées pour effectuer la normalisation locale.

- **block_norm = "L2-Hys"**  
  Méthode de normalisation permettant d’améliorer la robustesse face aux variations d’illumination.

Ces paramètres offrent un compromis entre richesse de représentation et coût de calcul.

### 2.3 Calcul des descripteurs pour une trame

Pour chaque trame extraite, un vecteur HOG est calculé. Ce vecteur représente la structure locale de l’image sous la forme d’un ensemble d’histogrammes concaténés.

L’extraction est implémentée par la fonction suivante :

```python
def extract_hog_features(frames):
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
```

Chaque trame est ainsi représentée par un vecteur de dimension fixe, ce qui permet d’utiliser directement ces descripteurs comme entrée des classifieurs.

### 2.4 Représentation des vidéos

Une vidéo est représentée par l’ensemble des **descripteurs HOG extraits de ses trames**. Selon la méthode de classification utilisée par la suite, deux stratégies différentes sont adoptées :

- **Exploitation individuelle des trames (k-NN)** :  
  chaque trame est décrite par son vecteur HOG et classée indépendamment.  
  La classe finale de la vidéo est ensuite déterminée par un **vote majoritaire** des prédictions obtenues sur l’ensemble des trames.

- **Agrégation des descripteurs (méthode du centroïde)** :  
  les descripteurs HOG de toutes les trames d’une vidéo sont moyennés afin d’obtenir un **descripteur global** représentant la vidéo dans son ensemble.

Cette double approche permet de comparer deux façons différentes de prendre en compte l’information temporelle : une approche locale, au niveau des trames, et une approche globale, au niveau de la vidéo.

### 2.5 Rôle des descripteurs HOG dans le pipeline

Les descripteurs HOG constituent le **lien entre les données visuelles brutes et les méthodes de classification**. Ils transforment les trames vidéo en vecteurs numériques exploitables par des algorithmes d’apprentissage supervisé.

La qualité et la pertinence de ces descripteurs ont un impact direct sur les performances finales du système de reconnaissance d’actions, tant en termes de précision que de robustesse.
## 3. Méthodes de classification

À partir des descripteurs HOG extraits des trames vidéo, différentes méthodes de classification peuvent être mises en œuvre afin de prédire l’action associée à une vidéo. Dans ce TP, deux approches simples mais représentatives sont étudiées et comparées : la **classification par centroïde** et la **classification par k plus proches voisins (k-NN)**.

### 3.1 Classification par centroïde

La méthode du centroïde repose sur une approche globale et paramétrique. Pour chaque classe, un **vecteur moyen** (ou centroïde) est calculé à partir des descripteurs HOG de l’ensemble d’entraînement.

#### Principe

Pour une classe donnée, le centroïde correspond à la moyenne de tous les vecteurs HOG associés aux trames de cette classe. Chaque classe est ainsi représentée par un unique vecteur caractéristique.

Lors de la classification d’une vidéo :
1. les descripteurs HOG de ses trames sont calculés ;
2. ces descripteurs sont moyennés afin d’obtenir un vecteur global représentant la vidéo ;
3. la distance euclidienne entre ce vecteur et chacun des centroïdes est calculée ;
4. la vidéo est assignée à la classe dont le centroïde est le plus proche.

#### Implémentation

Le calcul des centroïdes est réalisé par la fonction suivante :

```python
def compute_class_centroids(X, y, num_classes):
    centroids = []
    for c in range(num_classes):
        class_features = X[y == c]
        centroids.append(class_features.mean(axis=0))
    return np.array(centroids)
```

La classification d’une vidéo s’effectue ensuite par comparaison des distances euclidiennes entre le descripteur global de la vidéo et les centroïdes des différentes classes.

#### Avantages et limites


| **Avantage**                   | **Limite**                                                  |
|--------------------------------|-------------------------------------------------------------|
| Simplicité de mise en œuvre    | Modélisation limitée de la variabilité intra-classe         |
| Coût mémoire réduit            | Sensibilité aux classes hétérogènes                         |
| Classification rapide          | Performances dépendantes de l’homogénéité des classes       |

### 3.2 Classification par k plus proches voisins (k-NN)

La méthode des **k plus proches voisins (k-NN)** est une approche non paramétrique basée sur la similarité entre les descripteurs.

#### Principe

Contrairement à la méthode du centroïde, le classifieur k-NN conserve l’ensemble des **descripteurs HOG d’entraînement**.  
Pour chaque trame d’une vidéo à classifier :

- les `k` descripteurs les plus proches (au sens de la distance euclidienne) sont recherchés dans l’ensemble d’entraînement ;
- la trame est associée à la classe majoritaire parmi ces voisins.

La classe finale de la vidéo est ensuite déterminée par un **vote majoritaire** des prédictions obtenues sur l’ensemble des trames.

#### Implémentation

Le classifieur k-NN est entraîné à l’aide de la bibliothèque `scikit-learn` :

```python
def train_knn(X, y, k=5):
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X, y)
    return knn
```

La prédiction finale d’une vidéo est obtenue en agrégeant les prédictions réalisées indépendamment sur chacune des trames.

#### Avantages et limites

| Avantage                                           | Limite associée                                              |
|---------------------------------------------------|--------------------------------------------------------------|
| Meilleure prise en compte de la variabilité intra-classe | Coût de calcul plus élevé                                    |
| Capacité à modéliser des distributions complexes  | Temps de classification dépendant de la taille du jeu d’entraînement |
| Performances généralement supérieures au centroïde | Choix du paramètre `k` influençant fortement les performances |

---

### 3.3 Comparaison des deux approches

Ces deux méthodes illustrent deux stratégies différentes de classification :

- la méthode du **centroïde** repose sur une **représentation globale et compacte** des données, offrant rapidité et simplicité ;
- la méthode **k-NN** exploite une **représentation locale et détaillée** des descripteurs, permettant une meilleure modélisation de la variabilité des actions.

Leur comparaison permet d’analyser l’impact du choix du classifieur sur les performances du système de reconnaissance d’actions, en mettant en évidence le compromis entre **simplicité**, **coût de calcul** et **précision**.
