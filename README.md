# 🌲 RLT (Reinforcement Learning Trees) - Projet Complet

## 📋 Table des Matières

1. [Vue d'ensemble](#vue-densemble)
2. [Structure du Projet](#structure-du-projet)
3. [RLT Version 1 - WDBC (Breast Cancer)](#rlt-version-1---wdbc-breast-cancer)
4. [RLT Version 2 - Multi-Datasets](#rlt-version-2---multi-datasets)
5. [SECOM - Semiconductor Manufacturing](#secom---semiconductor-manufacturing)
6. [Frontend & Backend - Dashboard de Visualisation](#frontend--backend---dashboard-de-visualisation)
7. [Installation](#installation)
8. [Utilisation](#utilisation)
9. [Architecture Technique](#architecture-technique)
10. [Résultats et Performances](#résultats-et-performances)
11. [Contributions](#contributions)

---

## 🎯 Vue d'ensemble

Ce projet est une implémentation complète des **Reinforcement Learning Trees (RLT)**, une méthode d'apprentissage automatique avancée qui combine les principes de l'apprentissage par renforcement avec les arbres de décision. Le projet comprend :

- **Trois versions principales** d'implémentation RLT avec différents cas d'usage
- **Un dashboard web interactif** pour la visualisation et l'entraînement de modèles
- **Des benchmarks** sur plusieurs datasets réels et synthétiques
- **Des fonctionnalités avancées** : expliquabilité, visualisation d'arbres, comparaison de modèles

### Objectifs du Projet

1. **Évaluer les performances** des RLT par rapport aux méthodes traditionnelles (Random Forest, XGBoost, etc.)
2. **Démontrer l'utilité** des RLT dans différents contextes (médical, industriel, etc.)
3. **Fournir un outil interactif** pour l'entraînement et la visualisation de modèles RLT
4. **Documenter les résultats** sur plusieurs datasets de référence

---

## 📁 Structure du Projet

```
RLT-prediction-visualization/
│
├── RLT_notebook/                    # Notebooks et scripts Python
│   ├── RLT_Version1/                # Version 1 : WDBC Breast Cancer
│   │   ├── RLT_V1.ipynb             # Notebook Jupyter
│   │   ├── RLT_V1.py                # Script Python exporté
│   │   └── wbc.data                 # Dataset WDBC
│   │
│   └── RLT_Version2/                # Version 2 : Multi-datasets
│       ├── RLT_V2.ipynb             # Notebook Jupyter
│       ├── RLT_V2.py                # Script Python exporté
│       ├── SECOM_crisp.ipynb        # Notebook SECOM
│       ├── SECOM_crisp.py           # Script Python SECOM
│       ├── datasets/                # Datasets utilisés
│       └── visualization/           # Visualisations générées
│
├── backend/                          # API Backend (FastAPI)
│   ├── api/
│   │   └── main.py                  # Points d'API principaux
│   ├── core/
│   │   ├── rlt.py                   # Classe RLT principale
│   │   ├── builder.py               # Constructeur d'arbres RLT
│   │   ├── node.py                  # Structure de nœud RLT
│   │   └── history_capture.py      # Capture d'historique d'entraînement
│   ├── data/
│   │   ├── datasets/                # Datasets uploadés
│   │   ├── models/                  # Modèles sauvegardés
│   │   ├── history/                 # Historiques d'entraînement
│   │   └── visualisateur/           # Visualisations générées
│   ├── requirements.txt             # Dépendances Python
│   └── Dockerfile.back              # Configuration Docker backend
│
├── frontend/                         # Interface Web (React + Vite)
│   ├── src/
│   │   ├── components/               # Composants React réutilisables
│   │   ├── pages/                   # Pages principales
│   │   │   ├── Dashboard.jsx        # Tableau de bord
│   │   │   ├── DataUpload.jsx       # Upload de données
│   │   │   ├── DataPreparation.jsx  # Préparation des données
│   │   │   ├── ModelTraining.jsx    # Entraînement de modèles
│   │   │   ├── Visualizations.jsx   # Visualisations
│   │   │   ├── ModelComparison.jsx  # Comparaison de modèles
│   │   │   └── SessionManager.jsx   # Gestion de sessions
│   │   └── utils/                   # Utilitaires
│   ├── package.json                 # Dépendances Node.js
│   └── Dockerfile.front              # Configuration Docker frontend
│
├── docker-compose.yml               # Configuration Docker Compose
├── Article_Scientifique/            # Documentation scientifique
└── README.md                        # Ce fichier
```

---

## 🔬 RLT Version 1 - WDBC (Breast Cancer)

### Contexte

La **Version 1** se concentre sur la classification de tumeurs mammaires (malignes vs bénignes) en utilisant le dataset **Wisconsin Diagnostic Breast Cancer (WDBC)**.

### Objectifs Business

1. **Support clinique** : Classifier les tumeurs pour assister (non remplacer) les cliniciens
2. **Sécurité des patients** : Prioriser la **sensibilité (recall)** pour les cas malins
3. **Performance robuste** : Établir des performances généralisables avec validation croisée
4. **Transparence** : Fournir des sorties interprétables (importance des features)

### Fonctionnalités Implémentées

#### 1. Préparation des Données
- Chargement du dataset WDBC (569 échantillons, 30 features)
- Encodage de la cible (M→1, B→0)
- Détection et gestion des valeurs manquantes
- Détection d'outliers avec méthode IQR
- Standardisation des features

#### 2. Exploration des Données (EDA)
- Distribution de la cible
- Matrice de corrélation (heatmap)
- Histogrammes et boxplots des features importantes
- Pairplot pour visualiser les relations
- Analyse IQR des outliers

#### 3. Modèles Comparés
- **Decision Tree**
- **Random Forest**
- **Extra Trees**
- **Gradient Boosting**
- **XGBoost**
- **RLT Forest** (implémentation custom)

#### 4. Évaluation
- Split train/test (80/20)
- Validation croisée 5-fold
- Métriques : Accuracy, Precision, Recall, F1-score, ROC-AUC
- Matrices de confusion
- Courbes ROC et Precision-Recall

#### 5. Optimisation des Hyperparamètres
- GridSearchCV avec scoring F1
- Optimisation pour chaque modèle

#### 6. RLT Forest - Implémentation Custom

**Caractéristiques principales :**
- **Splits linéaires** : Combinaisons linéaires de features (au lieu de splits simples)
- **Reinforcement Learning** : Utilisation d'un modèle pilote (Random Forest/Extra Trees) pour guider les splits
- **Muting** : Exclusion progressive de features peu importantes
- **Protection** : Protection des features importantes identifiées au nœud racine
- **Embedded models** : Modèles intégrés dans les feuilles (Ridge/Logistic Regression)

**Hyperparamètres clés :**
- `M` : Nombre d'arbres (30-50)
- `k` : Nombre de features dans les splits linéaires (1-5)
- `pd_mode` : Mode de muting ("none", "moderate", "aggressive")
- `p0` : Nombre de features protégées
- `nmin` : Taille minimale de nœud
- `n_estimators_embedded` : Nombre d'arbres pour le modèle pilote

#### 7. Neural RLT

**Innovation** : Implémentation d'une variante utilisant des réseaux de neurones au lieu d'arbres traditionnels.

- **NeuralRLTTree** : Arbre basé sur un réseau de neurones
- **NeuralRLTForest** : Forêt d'arbres neuronaux
- Architecture : Couches denses avec BatchNormalization et Dropout
- Optimisation : Adam avec EarlyStopping et ReduceLROnPlateau

#### 8. Expliquabilité

**Méthode d'explication développée :**
- **Path Gain** : Gain accumulé le long du chemin d'un échantillon dans chaque arbre
- **Local Feature Push** : Impact local de chaque feature via remplacement par valeurs de fond
- **Weighted Impact** : Impact pondéré = (local push) × (gain weight)

Visualisation via heatmaps et tableaux d'explication.

### Résultats Principaux

**Meilleur modèle RLT :**
- **Accuracy** : 97.37%
- **Precision** : 1.0000
- **Recall** : 92.86%
- **F1-score** : 0.9630
- **ROC-AUC** : 0.999

**Comparaison avec XGBoost :**
- RLT : 3 faux négatifs, 0 faux positifs
- XGBoost : 4 faux négatifs, 0 faux positifs
- **RLT surpasse XGBoost** en recall et F1-score

### Fichiers Clés

- `RLT_notebook/RLT_Version1/RLT_V1.ipynb` : Notebook complet
- `RLT_notebook/RLT_Version1/RLT_V1.py` : Script Python exporté

---

## 🚀 RLT Version 2 - Multi-Datasets

### Contexte

La **Version 2** étend l'implémentation RLT à **10 datasets différents** (classification et régression) pour évaluer la robustesse et la généralisabilité de la méthode.

### Datasets Utilisés

#### Classification
1. **HCV** (Hepatitis C Virus) - ~1,685 échantillons
2. **Sonar** - 208 échantillons, 60 features
3. **WDBC** (Wisconsin Diagnostic Breast Cancer) - 569 échantillons, 30 features
4. **SMS Spam Collection** - 5,574 échantillons (texte)
5. **Car Evaluation** - 1,728 échantillons, 6 features catégorielles

#### Régression
6. **Concrete Compressive Strength** - 1,030 échantillons, 8 features
7. **Auto MPG** - 398 échantillons, 7 features
8. **Wine Quality (Red)** - ~1,600 échantillons, 11 features
9. **Wine Quality (White)** - ~4,900 échantillons, 11 features
10. **Housing** - ~500 échantillons, 13 features

### Améliorations par rapport à V1

#### 1. Architecture Modulaire
- **RLTNode** : Structure de données pour les nœuds
- **RLTBuilder** : Constructeur d'arbres avec logique de splitting avancée
- **RLT** : Classe principale compatible scikit-learn

#### 2. Modèles Pilotes Multiples
- **Random Forest** (par défaut)
- **Extra Trees**
- **Decision Tree**
- **Linear** (Ridge/Logistic Regression)
- **ANN** (Artificial Neural Network)

#### 3. Fonctionnalités Avancées
- **Combined Splits** : Splits combinant plusieurs features
- **Reinforcement Learning** : Utilisation du modèle pilote pour guider les décisions
- **Muting adaptatif** : Exclusion progressive basée sur l'importance
- **Protection de features** : Protection des features importantes
- **Modèles dans les feuilles** : Ridge/Logistic Regression dans les feuilles

#### 4. Gestion des Données
- Détection automatique du type de problème (classification/régression)
- Gestion des valeurs manquantes
- Encodage automatique des variables catégorielles
- Normalisation/standardisation

#### 5. Benchmark Complet
- Comparaison avec :
  - Random Forest
  - XGBoost
  - Gradient Boosting
  - Logistic Regression (classification)
  - Ridge Regression (régression)
  - Decision Tree

#### 6. Visualisations
- Comparaison de performances (radar charts, bar charts)
- Heatmaps de corrélations
- Distributions de features
- Importance des features
- Prédictions vs Réel
- Résidus (régression)

### Fichiers Clés

- `RLT_notebook/RLT_Version2/RLT_V2.ipynb` : Notebook complet
- `RLT_notebook/RLT_Version2/RLT_V2.py` : Script Python exporté (4917 lignes)

---

## 🏭 SECOM - Semiconductor Manufacturing

### Contexte

Le dataset **SECOM** concerne la détection de défauts dans la fabrication de semi-conducteurs. C'est un problème critique où la détection précoce peut éviter des pertes financières importantes.

### Caractéristiques du Dataset

- **Instances** : 1,567
- **Features** : 591 (très haute dimensionnalité)
- **Target** : Pass/Fail (-1 = PASS, 1 = FAIL)
- **Déséquilibre de classes** : ~104 défauts sur 1,567 (6.6%)
- **Valeurs manquantes** : Présentes (intensité variable)

### Défis Spécifiques

1. **Haute dimensionnalité** (591 features) → Risque de sur-apprentissage
2. **Déséquilibre sévère** → Métriques d'accuracy trompeuses
3. **Valeurs manquantes** → Nécessite imputation
4. **Bruit** → Beaucoup de features non informatives

### Approche Adoptée

#### 1. Préparation des Données
- **Détection de features sparses** : Identification des features avec >90% de valeurs manquantes
- **Détection d'outliers extrêmes** : Méthode basée sur k-sigma (k=4)
- **Imputation médiane** : Pour les valeurs manquantes
- **Réduction de dimensionnalité** : PCA optionnel
- **Normalisation** : Standardisation des features

#### 2. Modèles Testés
- **ReinforcementLearningTree** : Implémentation custom simplifiée
- **ReinforcementLearningForest** : Forêt d'arbres RLT
- Comparaison avec modèles baseline

#### 3. Métriques Prioritaires
- **Recall** (sensibilité) : Maximiser la détection des défauts
- **Precision** : Maintenir un niveau acceptable pour éviter trop de faux positifs
- **F1-score** : Équilibre entre precision et recall
- **Balanced Error Rate (BER)** : Métrique adaptée au déséquilibre

### Résultats Attendus

- Réduction des défauts atteignant l'inspection finale ≥ 30%
- Amélioration du yield de production
- Réduction des coûts de scrap et reprocessing

### Fichiers Clés

- `RLT_notebook/RLT_Version2/SECOM_crisp.ipynb` : Notebook complet
- `RLT_notebook/RLT_Version2/SECOM_crisp.py` : Script Python exporté

---

## 🖥️ Frontend & Backend - Dashboard de Visualisation

### Vue d'ensemble

Le **dashboard web** est une application complète permettant de :
- Uploader et préparer des datasets
- Entraîner des modèles RLT avec configuration interactive
- Visualiser les résultats et comparer les modèles
- Explorer les données et les visualisations générées
- Gérer les sessions d'entraînement

### Architecture

#### Backend (FastAPI)

**Technologies :**
- **FastAPI** : Framework web moderne et rapide
- **Uvicorn** : Serveur ASGI
- **Pandas/NumPy** : Manipulation de données
- **scikit-learn** : Modèles de référence
- **Matplotlib/Seaborn** : Génération de visualisations
- **Joblib** : Sauvegarde/chargement de modèles

**Endpoints Principaux :**

```
POST   /api/upload-dataset          # Upload d'un dataset
POST   /api/prepare-dataset/{id}     # Préparation des données
POST   /api/train-rlt/{id}          # Entraînement RLT
POST   /api/benchmark/{id}           # Benchmark de modèles
GET    /api/sessions                 # Liste des sessions
GET    /api/session/{id}            # Détails d'une session
GET    /api/visualizations/{id}      # Visualisations générées
GET    /api/tree-data/{id}           # Données d'arbre pour visualisation
GET    /api/training-history/{id}    # Historique d'entraînement
```

**Fonctionnalités Backend :**

1. **Gestion de Sessions**
   - Création automatique de sessions
   - Stockage des données préparées
   - Persistance des modèles entraînés

2. **Préparation des Données**
   - Détection automatique du type (classification/régression)
   - Gestion des valeurs manquantes
   - Encodage des variables catégorielles
   - Normalisation/standardisation

3. **Entraînement RLT**
   - Configuration complète des hyperparamètres
   - Capture d'historique d'entraînement
   - Génération de visualisations automatiques
   - Calcul de métriques de performance

4. **Benchmark**
   - Comparaison avec modèles de référence
   - Génération de rapports comparatifs
   - Visualisations de comparaison

5. **Visualisations**
   - Importance des features
   - Prédictions vs Réel
   - Distribution des résidus
   - Matrices de confusion
   - Courbes ROC/Precision-Recall
   - Comparaisons radar et bar charts

#### Frontend (React + Vite)

**Technologies :**
- **React 18** : Bibliothèque UI
- **Vite** : Build tool moderne
- **Material-UI (MUI)** : Composants UI
- **Recharts** : Visualisations de données
- **ReactFlow** : Visualisation de graphes (arbres)
- **Axios** : Client HTTP
- **React Router** : Navigation

**Pages Principales :**

1. **Dashboard** (`Dashboard.jsx`)
   - Vue d'ensemble des sessions
   - Statistiques globales
   - Accès rapide aux fonctionnalités

2. **Data Upload** (`DataUpload.jsx`)
   - Upload de fichiers CSV/Excel
   - Prévisualisation des données
   - Sélection de la colonne cible

3. **Data Preparation** (`DataPreparation.jsx`)
   - Configuration de la préparation
   - Options de gestion des valeurs manquantes
   - Options d'encodage et normalisation
   - Prévisualisation des données préparées

4. **Model Training** (`ModelTraining.jsx`)
   - Configuration des hyperparamètres RLT
   - Suivi de l'entraînement en temps réel
   - Affichage de l'historique d'entraînement
   - Visualisation de la construction des arbres

5. **Visualizations** (`Visualizations.jsx`)
   - Galerie de visualisations générées
   - Importance des features
   - Prédictions vs Réel
   - Distribution des résidus
   - Matrices de confusion

6. **Model Comparison** (`ModelComparison.jsx`)
   - Comparaison de modèles RLT
   - Benchmark avec modèles de référence
   - Tableaux comparatifs
   - Graphiques radar et bar charts

7. **Session Manager** (`SessionManager.jsx`)
   - Liste des sessions
   - Détails de chaque session
   - Suppression de sessions

**Composants Réutilisables :**

- `Navbar.jsx` : Barre de navigation
- `Sidebar.jsx` : Menu latéral
- `RLTNode.jsx` : Visualisation d'un nœud RLT
- `TrainingPlayer.jsx` : Lecteur d'historique d'entraînement
- `LoadingSpinner.jsx` : Indicateur de chargement
- `ErrorAlert.jsx` : Affichage d'erreurs
- `ConfirmationDialog.jsx` : Dialogues de confirmation

### Fonctionnalités Avancées

#### 1. Visualisation d'Arbres RLT
- Représentation graphique de la structure des arbres
- Affichage des splits (linéaires ou simples)
- Visualisation des features utilisées à chaque nœud
- Navigation interactive dans l'arbre

#### 2. Historique d'Entraînement
- Capture de l'évolution de l'entraînement
- Visualisation de la construction progressive des arbres
- Métriques en temps réel
- Replay de l'entraînement

#### 3. Expliquabilité
- Importance des features globale et locale
- Explication des prédictions individuelles
- Visualisation de l'impact des features

#### 4. Gestion de Sessions
- Persistance des données et modèles
- Reprise d'entraînement
- Export/Import de sessions

### Fichiers Clés

**Backend :**
- `backend/api/main.py` : API principale
- `backend/core/rlt.py` : Classe RLT
- `backend/core/builder.py` : Constructeur d'arbres
- `backend/core/node.py` : Structure de nœud
- `backend/core/history_capture.py` : Capture d'historique

**Frontend :**
- `frontend/src/App.jsx` : Application principale
- `frontend/src/pages/*.jsx` : Pages principales
- `frontend/src/components/*.jsx` : Composants réutilisables
- `frontend/src/utils/api.js` : Client API

---

## 📦 Installation

### Prérequis

- **Python** 3.8+
- **Node.js** 16+
- **Docker** et **Docker Compose** (optionnel)

### Installation Manuelle

#### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
pip install -r requirements.txt
```

#### Frontend

```bash
cd frontend
npm install
```

### Installation avec Docker

```bash
docker-compose up --build
```

Cela démarre :
- Backend sur `http://localhost:8000`
- Frontend sur `http://localhost:5173`

### Configuration

#### Backend

Les dossiers suivants sont créés automatiquement :
- `backend/data/datasets/` : Datasets uploadés
- `backend/data/models/` : Modèles sauvegardés
- `backend/data/history/` : Historiques d'entraînement
- `backend/data/visualisateur/` : Visualisations générées

#### Frontend

Aucune configuration supplémentaire nécessaire. L'API backend est accessible via `http://localhost:8000`.

---

## 🚀 Utilisation

### Démarrage

#### Backend

```bash
cd backend
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

#### Frontend

```bash
cd frontend
npm run dev
```

### Workflow Typique

1. **Upload de Dataset**
   - Accéder à la page "Data Upload"
   - Uploader un fichier CSV/Excel
   - Sélectionner la colonne cible

2. **Préparation des Données**
   - Accéder à "Data Preparation"
   - Configurer les options de préparation
   - Prévisualiser les données préparées

3. **Entraînement RLT**
   - Accéder à "Model Training"
   - Configurer les hyperparamètres RLT
   - Lancer l'entraînement
   - Suivre la progression en temps réel

4. **Visualisation**
   - Consulter les visualisations générées
   - Explorer l'importance des features
   - Analyser les prédictions

5. **Comparaison**
   - Lancer un benchmark
   - Comparer RLT avec d'autres modèles
   - Analyser les résultats

### Utilisation des Notebooks

#### RLT Version 1

```bash
cd RLT_notebook/RLT_Version1
jupyter notebook RLT_V1.ipynb
```

#### RLT Version 2

```bash
cd RLT_notebook/RLT_Version2
jupyter notebook RLT_V2.ipynb
```

#### SECOM

```bash
cd RLT_notebook/RLT_Version2
jupyter notebook SECOM_crisp.ipynb
```

---

## 🏗️ Architecture Technique

### RLT - Principe de Fonctionnement

#### 1. Modèle Pilote (Pilot Model)

Un modèle pilote (Random Forest, Extra Trees, etc.) est utilisé pour :
- **Guider les splits** : Identifier les features importantes
- **Calculer l'importance** : Mesurer l'impact de chaque feature
- **Optimiser les décisions** : Maximiser le gain d'impureté

#### 2. Splits Linéaires

Au lieu de splits simples (feature ≤ threshold), RLT utilise des **splits linéaires** :
```
Σ(w_i * feature_i) ≤ threshold
```

Les poids `w_i` sont calculés à partir de :
- L'importance des features (du modèle pilote)
- La corrélation avec la cible
- La normalisation pour équilibrer les contributions

#### 3. Reinforcement Learning

Le processus de renforcement consiste à :
- **Explorer** : Tester différents splits candidats
- **Exploiter** : Utiliser les informations du modèle pilote
- **Apprendre** : Adapter les stratégies basées sur les gains

#### 4. Muting

Le muting exclut progressivement les features peu importantes :
- Calcul de l'importance à chaque nœud
- Exclusion des features avec faible importance
- Protection des features importantes identifiées au nœud racine

#### 5. Modèles dans les Feuilles

Chaque feuille contient un modèle linéaire (Ridge/Logistic Regression) :
- Améliore la précision des prédictions
- Capture les relations linéaires locales
- Réduit la variance des prédictions

### Structure d'un Nœud RLT

```python
@dataclass
class RLTNode:
    node_id: int
    is_leaf: bool
    
    # Splitting info
    feature_indices: List[int]      # Indices des features utilisées
    split_weights: List[float]       # Poids pour split linéaire
    threshold: float                 # Seuil de split
    
    # Tree structure
    left: RLTNode                    # Nœud gauche
    right: RLTNode                   # Nœud droit
    
    # Leaf content
    prediction: float                # Prédiction (si feuille)
    model: object                    # Modèle linéaire (si feuille)
    
    # Metadata
    muted_vars: Set[int]             # Features exclues
    sample_indices: np.ndarray       # Indices des échantillons
    depth: int                       # Profondeur dans l'arbre
    split_gain: float                # Gain du split
```

### Hyperparamètres Clés

| Paramètre | Description | Valeur par défaut |
|-----------|-------------|-------------------|
| `ntrees` | Nombre d'arbres dans la forêt | 100 |
| `mtry` | Nombre de features candidates pour split | `n_features / 3` |
| `nmin` | Taille minimale de nœud | `log(n_samples)` |
| `alpha` | Seuil d'importance pour éligibilité | 0.1 |
| `k` (combsplit) | Nombre de features dans split linéaire | 1-5 |
| `muting` | Taux de muting (-1 = auto) | -1 |
| `protect` | Nombre de features protégées | `log(n_features)` |
| `pilot_model` | Modèle pilote utilisé | "random_forest" |
| `embed_ntrees` | Nombre d'arbres pour modèle pilote | 50 |

---

## 📊 Résultats et Performances

### RLT Version 1 - WDBC

**Meilleure configuration RLT :**
- M=50, k=1, pd_mode="none", p0=3, nmin=10
- **Accuracy** : 97.37%
- **Precision** : 1.0000
- **Recall** : 92.86%
- **F1-score** : 0.9630
- **ROC-AUC** : 0.999

**Comparaison avec XGBoost :**
- RLT : 3 faux négatifs, 0 faux positifs
- XGBoost : 4 faux négatifs, 0 faux positifs
- **RLT surpasse XGBoost** en recall et F1-score

### RLT Version 2 - Multi-Datasets

Les résultats varient selon le dataset, mais RLT démontre :
- **Robustesse** : Performances compétitives sur différents types de données
- **Généralisabilité** : Bonne performance sur datasets variés
- **Stabilité** : Faible variance dans les résultats de validation croisée

### Points Forts de RLT

1. **Splits linéaires** : Capture des interactions complexes entre features
2. **Reinforcement Learning** : Optimisation à long terme des décisions
3. **Muting adaptatif** : Réduction du bruit et amélioration de la généralisation
4. **Modèles dans les feuilles** : Prédictions plus précises et stables

### Limitations

1. **Temps d'entraînement** : Plus lent que Random Forest standard
2. **Complexité** : Plus de hyperparamètres à optimiser
3. **Mémoire** : Consommation plus élevée due aux modèles dans les feuilles

---

## 🤝 Contributions

Ce projet a été développé dans le cadre d'une recherche sur les Reinforcement Learning Trees. Les contributions sont les bienvenues !

### Structure de Contribution

1. Fork le projet
2. Créer une branche (`git checkout -b feature/AmazingFeature`)
3. Commit les changements (`git commit -m 'Add some AmazingFeature'`)
4. Push vers la branche (`git push origin feature/AmazingFeature`)
5. Ouvrir une Pull Request

### Domaines d'Amélioration

- Optimisation des performances
- Support de nouveaux types de données
- Amélioration de l'interface utilisateur
- Documentation supplémentaire
- Tests unitaires et d'intégration

---

## 📚 Références

- Zhu, R., et al. (2015). "Reinforcement Learning Trees". Journal of Machine Learning Research.
- Scikit-learn Documentation : https://scikit-learn.org/
- FastAPI Documentation : https://fastapi.tiangolo.com/
- React Documentation : https://react.dev/

---

## 📄 Licence

Ce projet est fourni à des fins éducatives et de recherche.

---

## 👥 Auteurs

Développé dans le cadre d'un projet de recherche sur les Reinforcement Learning Trees.

---

## 📧 Contact

Pour toute question ou suggestion, veuillez ouvrir une issue sur le repository.



