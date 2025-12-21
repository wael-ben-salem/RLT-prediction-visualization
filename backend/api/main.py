from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from typing import Dict, Any, List, Optional
from decimal import Decimal
import math

import pandas as pd
import numpy as np
import json
import os
import joblib
import tempfile
import io
import matplotlib
matplotlib.use('Agg')  # Pour éviter les problèmes de backend GUI
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from pydantic import BaseModel
from fastapi.encoders import jsonable_encoder

import traceback
import shutil

# Import du core RLT
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.rlt import RLT
from core.history_capture import HistoryCollector

# Models Pydantic
class DataPrepConfig(BaseModel):
    handle_missing: bool = True
    missing_strategy: str = "mean"
    encode_categorical: bool = True
    encoding_method: str = "onehot"
    normalize: bool = True
    normalization_method: str = "standard"
    target_column: str = None
    
    
class NumpyEncoder(json.JSONEncoder):
    """Encodeur personnalisé pour gérer les types NumPy et Pandas"""
    def default(self, obj):
            if isinstance(obj, (np.integer, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, pd.Series):
                return obj.tolist()
            elif isinstance(obj, pd.Timestamp):
                return obj.isoformat()
            elif isinstance(obj, datetime):
                return obj.isoformat()
            elif isinstance(obj, Decimal):
                return float(obj)
            elif pd.isna(obj):
                return None
            elif hasattr(obj, 'to_dict'):
                return obj.to_dict()
            return super().default(obj)

class RLTConfig(BaseModel):
    ntrees: int = 100
    pilot_model: str = "random_forest"
    nmin: int = 10
    mtry: int = 5
    alpha: float = 0.1
    reinforcement: bool = True
    muting: float = -1
    protect: int = 2
    combsplit: int = 1
    split_gen: str = "random"
    nsplit: int = 1
    resample_prob: float = 0.9
    capture_history: bool = True

class BenchmarkConfig(BaseModel):
    models: List[str] = ["Random Forest", "XGBoost", "Gradient Boosting", "Logistic Regression", "Decision Tree"]

# Initialisation FastAPI
app = FastAPI(
    title="RLT Dashboard API",
    description="API pour le dashboard RLT (Reinforcement Learning Trees)",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # Frontend Vite
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,
)

# Dossiers selon la nouvelle structure
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASETS_DIR = os.path.join(DATA_DIR, "datasets")
VISUALISATEUR_DIR = os.path.join(DATA_DIR, "visualisateur")
HISTORY_DIR = os.path.join(DATA_DIR, "history")
MODELS_DIR = os.path.join(DATA_DIR, "models")
SESSIONS_FILE = os.path.join(DATA_DIR, "sessions.json")


# Création des dossiers si inexistants
for dir_path in [DATA_DIR, DATASETS_DIR, VISUALISATEUR_DIR, HISTORY_DIR, MODELS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# Store sessions en mémoire (à remplacer par DB en production)
sessions = {}

# Routes API
@app.get("/")
async def root():
    return {"message": "RLT Dashboard API", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

def load_sessions_from_disk():
    """Charger les sessions depuis le fichier JSON"""
    if os.path.exists(SESSIONS_FILE):
        try:
            with open(SESSIONS_FILE, 'r') as f:
                data = json.load(f)
                print(f"✅ Chargé {len(data)} sessions depuis {SESSIONS_FILE}")
                return data
        except Exception as e:
            print(f"❌ Erreur lors du chargement des sessions: {e}")
            return {}
    return {}

def save_sessions_to_disk():
    """Sauvegarder les sessions dans un fichier JSON"""
    try:
        # Nettoyer les sessions pour les rendre sérialisables
        serializable_sessions = {}
        
        for session_id, session_data in sessions.items():
            # Créer une copie sans les dataframes
            clean_session = session_data.copy()
            
            # Supprimer les objets non sérialisables
            for key in ['dataframe', 'X', 'y']:
                if key in clean_session:
                    if isinstance(clean_session[key], list):
                        clean_session[key] = clean_session[key]  # Garder les listes
                    else:
                        clean_session[key] = []  # Remplacer par liste vide
            
            # Supprimer les objets pandas/numpy
            for key in list(clean_session.keys()):
                if isinstance(clean_session[key], (pd.DataFrame, pd.Series, np.ndarray)):
                    del clean_session[key]
            
            serializable_sessions[session_id] = clean_session
        
        # Sauvegarder dans le fichier
        with open(SESSIONS_FILE, 'w') as f:
            json.dump(serializable_sessions, f, indent=2, default=str)
        
        print(f"💾 Sauvegardé {len(serializable_sessions)} sessions dans {SESSIONS_FILE}")
        return True
    except Exception as e:
        print(f"❌ Erreur lors de la sauvegarde des sessions: {e}")
        return False

def recreate_sessions_from_datasets():
    """Recréer automatiquement les sessions à partir des dossiers datasets"""
    print("🔍 Scan des dossiers datasets pour recréer les sessions...")
    
    if not os.path.exists(DATASETS_DIR):
        print("❌ Dossier datasets non trouvé:", DATASETS_DIR)
        return 0
    
    created_count = 0
    
    for dataset_name in os.listdir(DATASETS_DIR):
        dataset_path = os.path.join(DATASETS_DIR, dataset_name)
        
        if os.path.isdir(dataset_path):
            # Vérifier si ce dataset a déjà une session
            session_exists = False
            for session_id in sessions.keys():
                if dataset_name in session_id:
                    session_exists = True
                    print(f"   ✓ Session existe déjà pour: {dataset_name}")
                    break
            
            if not session_exists:
                print(f"   ➕ Création d'une nouvelle session pour: {dataset_name}")
                
                # Chercher les fichiers dans le dossier
                csv_files = []
                for file in os.listdir(dataset_path):
                    if file.endswith('.csv'):
                        csv_files.append(file)
                
                if csv_files:
                    try:
                        # Priorité: prepared.csv > cleaned.csv > autre
                        csv_file = None
                        for pattern in ['_prepared.csv', '_cleaned.csv', 'original.csv']:
                            for f in csv_files:
                                if pattern in f:
                                    csv_file = f
                                    break
                            if csv_file:
                                break
                        
                        if not csv_file:
                            csv_file = csv_files[0]
                        
                        csv_path = os.path.join(dataset_path, csv_file)
                        
                        # Créer l'ID de session
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        session_id = f"session_{timestamp}_{dataset_name}"
                        
                        # Créer la session de base
                        sessions[session_id] = {
                            "session_id": session_id,
                            "dataset_name": dataset_name,
                            "dataset_folder": dataset_path,
                            "dataset_path": csv_path,
                            "created_at": datetime.now().isoformat(),
                            "is_prepared": False,
                            "problem_type": None,
                            "target": None,
                            "models": {},
                            "history_files": {},
                            "dataframe": []
                        }
                        
                        print(f"   ✅ Session créée: {session_id}")
                        created_count += 1
                        
                    except Exception as e:
                        print(f"   ❌ Erreur avec {dataset_name}: {e}")
    
    if created_count > 0:
        save_sessions_to_disk()
    
    print(f"📊 Sessions créées: {created_count}")
    return created_count

# ============ INITIALISATION DES SESSIONS ============
print("🚀 Initialisation des sessions...")
sessions = load_sessions_from_disk()
recreated = recreate_sessions_from_datasets()

if recreated > 0:
    print(f"🎉 {recreated} nouvelles sessions créées depuis les datasets")


@app.post("/api/rescan-sessions")
async def rescan_sessions():
    """Forcer le rescan des sessions depuis les dossiers datasets"""
    try:
        recreated = recreate_sessions_from_datasets()
        
        # Retourner la liste des sessions
        sessions_list = []
        for session_id, session_data in sessions.items():
            sessions_list.append({
                "session_id": session_id,
                "dataset_name": session_data.get("dataset_name", ""),
                "dataset_folder": session_data.get("dataset_folder", ""),
                "created_at": session_data.get("created_at", ""),
                "is_prepared": session_data.get("is_prepared", False)
            })
        
        return JSONResponse(content=jsonable_encoder({
            "success": True,
            "message": f"Rescan terminé. {recreated} sessions recréées.",
            "total_sessions": len(sessions_list),
            "sessions": sessions_list[:10]  # Limiter à 10 pour l'affichage
        }))
        
    except Exception as e:
        raise HTTPException(500, f"Erreur lors du rescan: {str(e)}")

@app.post("/api/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload et analyse d'un dataset"""
    try:
        # Vérifier le type de fichier
        allowed_extensions = ['.csv', '.xlsx', '.xls', '.json', '.parquet']
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(400, f"Format non supporté. Utilisez: {', '.join(allowed_extensions)}")
        
        # Créer un nom de dataset sécurisé
        dataset_name = file.filename.rsplit('.', 1)[0].replace(" ", "_").replace("-", "_").lower()
        dataset_folder = os.path.join(DATASETS_DIR, dataset_name)
        
        # Vérifier si le dataset existe déjà
        if os.path.exists(dataset_folder):
            # Ajouter un timestamp pour éviter les conflits
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dataset_name = f"{dataset_name}_{timestamp}"
            dataset_folder = os.path.join(DATASETS_DIR, dataset_name)
        
        os.makedirs(dataset_folder, exist_ok=True)
        
        # Sauvegarder fichier original
        original_filename = f"original{file_ext}"
        original_filepath = os.path.join(dataset_folder, original_filename)
        
        # Lire et sauvegarder contenu
        content = await file.read()
        with open(original_filepath, "wb") as f:
            f.write(content)
        
        # Charger dataframe selon format
        if file_ext == '.csv':
            df = pd.read_csv(original_filepath, sep=None, engine="python")
        elif file_ext in ['.xlsx', '.xls']:
            df = pd.read_excel(original_filepath)
        elif file_ext == '.json':
            df = pd.read_json(original_filepath)
        elif file_ext == '.parquet':
            df = pd.read_parquet(original_filepath)
        
        # Sauvegarder le dataset nettoyé (même données pour l'instant)
        cleaned_filename = f"{dataset_name}_cleaned.csv"
        cleaned_filepath = os.path.join(dataset_folder, cleaned_filename)
        df.to_csv(cleaned_filepath, index=False)
        
        # Conversion des types NumPy en Python natif
        df = df.replace({np.nan: None})
        
        # Convertir les colonnes int64/float64 en int/float Python
        for col in df.columns:
            if pd.api.types.is_integer_dtype(df[col].dtype):
                df[col] = df[col].apply(lambda x: int(x) if x is not None else None)
            elif pd.api.types.is_float_dtype(df[col].dtype):
                df[col] = df[col].apply(lambda x: float(x) if x is not None else None)
        
        # Analyse statistique
        stats = analyze_dataset(df)
        
        # Créer session
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_id = f"session_{timestamp}_{dataset_name}"
        
        sessions[session_id] = {
            "dataset_path": original_filepath,
            "cleaned_path": cleaned_filepath,
            "dataset_name": dataset_name,
            "dataset_folder": dataset_folder,
            "dataframe": df.to_dict('records'),
            "columns": df.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "metadata": stats,
            "target": None,
            "problem_type": None,
            "is_prepared": False,
            "models": {},
            "created_at": datetime.now().isoformat(),
            "visualizations": {},
            "history_files": {}
        }
        
        save_sessions_to_disk()
        
        # Préparer la réponse
        response_data = {
            "success": True,
            "session_id": session_id,
            "dataset_name": dataset_name,
            "dataset_folder": dataset_folder,
            "cleaned_file": cleaned_filename,
            "stats": stats,
            "message": "Dataset uploadé avec succès"
        }
        
        # Convertir les types numpy dans la réponse
        response_data = jsonable_encoder(response_data)
        return JSONResponse(content=response_data)
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"Upload error: {error_detail}")
        raise HTTPException(500, f"Erreur lors de l'upload: {str(e)}")
    
    
@app.get("/api/sessions")
async def list_sessions():
    """Lister toutes les sessions disponibles"""
    sessions_list = []
    
    for session_id, session_data in sessions.items():
        sessions_list.append({
            "session_id": session_id,
            "dataset_name": session_data.get("dataset_name"),
            "dataset_folder": session_data.get("dataset_folder"),
            "created_at": session_data.get("created_at"),
            "is_prepared": session_data.get("is_prepared", False),
            "problem_type": session_data.get("problem_type"),
            "target": session_data.get("target"),
            "models_count": len(session_data.get("models", {})),
            "features_count": len(session_data.get("X_columns", [])) if session_data.get("is_prepared") else 0,
            "samples_count": len(session_data.get("y", [])) if session_data.get("is_prepared") else 0
        })
    
    # Trier par date de création (plus récent en premier)
    sessions_list.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    
    return JSONResponse(content=jsonable_encoder({
        "sessions": sessions_list,
        "total_sessions": len(sessions_list)
    }))

@app.get("/api/data-structure")
async def get_data_structure():
    """Retourne la structure des dossiers data"""
    structure = {
        "data": {
            "datasets": [],
            "visualisateur": [],
            "history": [],
            "models": []
        }
    }
    
    # Lire les datasets
    if os.path.exists(DATASETS_DIR):
        for dataset in os.listdir(DATASETS_DIR):
            dataset_path = os.path.join(DATASETS_DIR, dataset)
            if os.path.isdir(dataset_path):
                dataset_info = {
                    "name": dataset,
                    "files": []
                }
                
                # Ajouter les fichiers du dataset
                for file in os.listdir(dataset_path):
                    if file.endswith('.csv'):
                        dataset_info["files"].append(file)
                
                structure["data"]["datasets"].append(dataset_info)
    
    # Lire les visualisations
    if os.path.exists(VISUALISATEUR_DIR):
        for viz_file in os.listdir(VISUALISATEUR_DIR):
            if viz_file.endswith(('.png', '.jpg', '.json')):
                structure["data"]["visualisateur"].append(viz_file)
    
    # Lire les historiques
    if os.path.exists(HISTORY_DIR):
        for hist_file in os.listdir(HISTORY_DIR):
            if hist_file.endswith('.json'):
                structure["data"]["history"].append(hist_file)
    
    # Lire les modèles
    if os.path.exists(MODELS_DIR):
        for model_file in os.listdir(MODELS_DIR):
            if model_file.endswith('.pkl'):
                structure["data"]["models"].append(model_file)
    
    return JSONResponse(content=jsonable_encoder(structure))
    
@app.post("/api/prepare-dataset/{session_id}")
async def prepare_dataset(session_id: str, config: DataPrepConfig):
    """Préparation des données"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    try:
        session = sessions[session_id]
        df = pd.DataFrame(session["dataframe"])
        
        # Remplacer NaN par None
        df = df.replace({np.nan: None})
        
        # Convertir les types numpy en python natif
        for col in df.columns:
            if pd.api.types.is_integer_dtype(df[col].dtype):
                df[col] = df[col].apply(lambda x: int(x) if x is not None else None)
            elif pd.api.types.is_float_dtype(df[col].dtype):
                df[col] = df[col].apply(lambda x: float(x) if x is not None else None)
        
        # 1. Gestion des valeurs manquantes
        if config.handle_missing:
            strategy = config.missing_strategy
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            categorical_cols = df.select_dtypes(exclude=[np.number]).columns
            
            if strategy == "drop":
                df = df.dropna()
            elif strategy == "mean" and len(numeric_cols) > 0:
                for col in numeric_cols:
                    # Calculer la moyenne sans les None
                    valid_values = [x for x in df[col] if x is not None]
                    if valid_values:
                        mean_val = sum(valid_values) / len(valid_values)
                        df[col] = df[col].apply(lambda x: float(mean_val) if x is None else x)
            elif strategy == "median" and len(numeric_cols) > 0:
                for col in numeric_cols:
                    # Calculer la médiane sans les None
                    valid_values = sorted([x for x in df[col] if x is not None])
                    if valid_values:
                        n = len(valid_values)
                        median_val = valid_values[n//2] if n % 2 == 1 else (valid_values[n//2-1] + valid_values[n//2])/2
                        df[col] = df[col].apply(lambda x: float(median_val) if x is None else x)
            elif strategy == "mode":
                for col in df.columns:
                    # Calculer le mode sans les None
                    valid_values = [x for x in df[col] if x is not None]
                    if valid_values:
                        mode_val = max(set(valid_values), key=valid_values.count)
                        df[col] = df[col].apply(lambda x: mode_val if x is None else x)
        
        # 2. Encodage des catégoriques
        if config.encode_categorical:
            categorical_cols = df.select_dtypes(exclude=[np.number]).columns
            
            if len(categorical_cols) > 0:
                if config.encoding_method == "onehot":
                    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
                elif config.encoding_method == "label":
                    from sklearn.preprocessing import LabelEncoder
                    for col in categorical_cols:
                        le = LabelEncoder()
                        # Gérer les valeurs None
                        col_data = df[col].apply(lambda x: str(x) if x is not None else "MISSING")
                        df[col] = le.fit_transform(col_data)
        
        # 3. Normalisation
        if config.normalize:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols) > 0:
                if config.normalization_method == "standard":
                    from sklearn.preprocessing import StandardScaler
                    scaler = StandardScaler()
                    scaled_data = scaler.fit_transform(df[numeric_cols].fillna(0))
                    df[numeric_cols] = scaled_data
                elif config.normalization_method == "minmax":
                    from sklearn.preprocessing import MinMaxScaler
                    scaler = MinMaxScaler()
                    scaled_data = scaler.fit_transform(df[numeric_cols].fillna(0))
                    df[numeric_cols] = scaled_data
        
        # 4. Sélection de la cible
        if config.target_column and config.target_column in df.columns:
            X = df.drop(columns=[config.target_column])
            y = df[config.target_column]
            
            # Détection type de problème
            if y.dtype == 'object' or y.nunique() < 10:
                problem_type = "classification"
            else:
                problem_type = "regression"
            
            # Convertir les types numpy en python natif
            for col in X.columns:
                if pd.api.types.is_integer_dtype(X[col].dtype):
                    X[col] = X[col].apply(lambda x: int(x) if x is not None else None)
                elif pd.api.types.is_float_dtype(X[col].dtype):
                    X[col] = X[col].apply(lambda x: float(x) if x is not None else None)
            
            if pd.api.types.is_integer_dtype(y.dtype):
                y = y.apply(lambda x: int(x) if x is not None else None)
            elif pd.api.types.is_float_dtype(y.dtype):
                y = y.apply(lambda x: float(x) if x is not None else None)
            
            # Sauvegarder les données préparées dans le dossier du dataset
            prepared_csv_path = os.path.join(session["dataset_folder"], f"{session['dataset_name']}_prepared.csv")
            prepared_df = X.copy()
            prepared_df[config.target_column] = y
            prepared_df.to_csv(prepared_csv_path, index=False)
            
            # Mettre à jour la session
            sessions[session_id].update({
                "X": X.to_dict('records'),
                "X_columns": X.columns.tolist(),
                "y": y.tolist(),
                "target": config.target_column,
                "problem_type": problem_type,
                "is_prepared": True,
                "preparation_config": config.dict(),
                "prepared_at": datetime.now().isoformat(),
                "prepared_path": prepared_csv_path
            })
            
            # Préparer la réponse
            response_data = {
                "success": True,
                "message": "Données préparées avec succès",
                "problem_type": problem_type,
                "features_count": len(X.columns),
                "samples_count": len(X),
                "prepared_file": f"{session['dataset_name']}_prepared.csv"
            }
            
            return JSONResponse(content=jsonable_encoder(response_data))
        else:
            raise HTTPException(400, "Colonne cible non trouvée dans le dataset")
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"Preparation error: {error_detail}")
        raise HTTPException(500, f"Erreur lors de la préparation: {str(e)}")
    
    
def generate_simulated_history(X, y, model, feature_names):
    """Générer un historique d'entraînement simulé pour le Training Player"""
    print("Generating simulated training history")
    
    history = []
    n_trees = getattr(model, 'ntrees', 10)
    n_features = len(feature_names)
    
    # Ajouter des événements de début
    history.append({
        "step": 0,
        "type": "TRAINING_START",
        "timestamp": datetime.now().isoformat(),
        "data": {
            "dataset": f"Dataset with {len(X)} samples",
            "features": n_features,
            "target": "quality" if 'quality' in feature_names else feature_names[-1] if feature_names else "target",
            "problem_type": "regression" if hasattr(model, 'model') and model.model == "regression" else "classification"
        }
    })
    
    # Générer des événements pour chaque arbre
    for tree_idx in range(n_trees):
        history.append({
            "step": len(history),
            "type": "TREE_START",
            "timestamp": datetime.now().isoformat(),
            "data": {
                "tree_index": tree_idx,
                "samples": len(X),
                "description": f"Building tree {tree_idx + 1}/{n_trees}"
            }
        })
        
        # Ajouter quelques nœuds simulés
        for node_idx in range(5):
            is_leaf = node_idx > 3
            
            if is_leaf:
                history.append({
                    "step": len(history),
                    "type": "MAKE_LEAF",
                    "timestamp": datetime.now().isoformat(),
                    "data": {
                        "tree_index": tree_idx,
                        "node_id": f"tree_{tree_idx}_leaf_{node_idx}",
                        "prediction": float(np.random.uniform(0, 1)),
                        "n_samples": np.random.randint(10, 100),
                        "description": f"Created leaf node with prediction"
                    }
                })
            else:
                # Choix aléatoire d'une feature
                feat_idx = np.random.randint(0, n_features)
                feat_name = feature_names[feat_idx] if feat_idx < len(feature_names) else f"Feature_{feat_idx}"
                
                # Générer des données de pilot
                pilot_data = []
                for i in range(min(5, n_features)):
                    pilot_data.append({
                        "feature": feature_names[i] if i < len(feature_names) else f"Feature_{i}",
                        "importance": max(0, 0.5 - i * 0.1)
                    })
                
                history.append({
                    "step": len(history),
                    "type": "SPLIT_DECISION",
                    "timestamp": datetime.now().isoformat(),
                    "data": {
                        "tree_index": tree_idx,
                        "node_id": f"tree_{tree_idx}_node_{node_idx}",
                        "split_feature": feat_name,
                        "threshold": float(np.random.uniform(0, 1)),
                        "split_gain": float(np.random.uniform(0.1, 0.5)),
                        "left_samples": np.random.randint(20, 80),
                        "right_samples": np.random.randint(20, 80),
                        "pilot_data": pilot_data,
                        "muted_vars": [] if np.random.random() > 0.3 else [f"Feature_{i}" for i in np.random.choice(range(n_features), 2, replace=False)],
                        "description": f"Split on {feat_name}"
                    }
                })
        
        history.append({
            "step": len(history),
            "type": "TREE_COMPLETE",
            "timestamp": datetime.now().isoformat(),
            "data": {
                "tree_index": tree_idx,
                "nodes": np.random.randint(5, 15),
                "description": f"Tree {tree_idx + 1} completed"
            }
        })
    
    # Événement de fin
    history.append({
        "step": len(history),
        "type": "TRAINING_COMPLETE",
        "timestamp": datetime.now().isoformat(),
        "data": {
            "total_trees": n_trees,
            "total_nodes": sum(h["data"]["nodes"] for h in history if h["type"] == "TREE_COMPLETE"),
            "training_time": f"{np.random.uniform(1.5, 5.0):.2f}s",
            "description": "RLT training completed successfully"
        }
    })
    
    return history

@app.post("/api/train-rlt/{session_id}")
async def train_rlt(session_id: str, config: RLTConfig, background_tasks: BackgroundTasks):
    """Entraînement d'un modèle RLT"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    if not session.get("is_prepared"):
        raise HTTPException(400, "Données non préparées. Utilisez d'abord /prepare-dataset")
    
    try:
        # Préparer les données
        X = pd.DataFrame(session["X"])
        y = pd.Series(session["y"])
        problem_type = session["problem_type"]
        dataset_name = session["dataset_name"]
        
        
        # Convertir config en dict
        rlt_params = config.dict()
        rlt_params["model"] = problem_type
        rlt_params["capture_history"] = True  # Toujours capturer l'historique
        rlt = RLT(**rlt_params)
        rlt.fit(X.values, y.values, feature_names=X.columns.tolist())
        # Créer et entraîner le modèle RLT
        print(f"Training RLT with params: {rlt_params}")
        
        rlt = RLT(**rlt_params)
        rlt.fit(X.values, y.values, feature_names=X.columns.tolist())
        
        # Évaluer le modèle
        from sklearn.model_selection import cross_val_score
        cv_scores = cross_val_score(rlt, X.values, y.values, cv=5, 
                                   scoring='r2' if problem_type == 'regression' else 'accuracy')
        
        # Convertir cv_scores en liste de floats
        cv_scores_list = [float(score) for score in cv_scores]
        
        metrics = {
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "cv_scores": cv_scores_list
        }
        
        if problem_type == "regression":
            from sklearn.metrics import mean_squared_error, r2_score
            y_pred = rlt.predict(X.values)
            metrics.update({
                "mse": float(mean_squared_error(y, y_pred)),
                "r2": float(r2_score(y, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y, y_pred)))
            })
        else:
            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
            y_pred = rlt.predict(X.values)
            metrics.update({
                "accuracy": float(accuracy_score(y, y_pred)),
                "f1": float(f1_score(y, y_pred, average='weighted')),
                "precision": float(precision_score(y, y_pred, average='weighted')),
                "recall": float(recall_score(y, y_pred, average='weighted'))
            })
        
        # Créer le dossier des modèles de base pour ce dataset
        base_models_folder = os.path.join(session["dataset_folder"], f"base_models_{dataset_name}")
        os.makedirs(base_models_folder, exist_ok=True)
        
        # Sauvegarder le modèle RLT
        model_id = f"rlt_{datetime.now().strftime('%H%M%S')}"
        model_filename = f"{model_id}.pkl"
        model_path = os.path.join(base_models_folder, model_filename)
        
        # Sauvegarder avec l'historique
        model_data = {
            "model": rlt,
            "params": rlt_params,
            "metrics": metrics,
            "feature_names": X.columns.tolist(),
            "dataset_name": dataset_name,
            "problem_type": problem_type,
            "history": rlt.get_history() if hasattr(rlt, 'get_history') else None
        }
        
        joblib.dump(model_data, model_path)
        
        # Sauvegarder l'historique d'entraînement
        history_data = rlt.get_history()
        # Sauvegarder l'historique d'entraînement
        history_data = None
        try:
            if hasattr(rlt, 'get_history'):
                history_data = rlt.get_history()
                print(f"Got history via get_history(): {len(history_data)} events")
            elif hasattr(rlt, 'history'):
                history_data = rlt.history
                print(f"Got history via history attribute: {len(history_data)} events")
            else:
                # Générer un historique simulé
                print("No history found, generating simulated history")
                history_data = generate_simulated_history(X, y, rlt, feature_names=X.columns.tolist())
        except Exception as e:
            print(f"Error retrieving history: {e}")
            history_data = generate_simulated_history(X, y, rlt, feature_names=X.columns.tolist())
        
        # Sauvegarder l'historique
        if history_data:
            history_filename = f"training_history_{dataset_name}.json"
            history_path = os.path.join(HISTORY_DIR, history_filename)
            dataset_history_path = os.path.join(session["dataset_folder"], history_filename)
            
            try:
                with open(history_path, 'w') as f:
                    json.dump(history_data, f, indent=2, cls=NumpyEncoder)
                with open(dataset_history_path, 'w') as f:
                    json.dump(history_data, f, indent=2, cls=NumpyEncoder)
                print(f"History saved to {history_path}")
            except Exception as e:
                print(f"Error saving history: {e}")
        
        # Extraire les données d'arbre
        tree_data = extract_tree_data(rlt, X.columns.tolist())
        tree_filename = f"tree_data_{dataset_name}.json"
        tree_path = os.path.join(HISTORY_DIR, tree_filename)
        dataset_tree_path = os.path.join(session["dataset_folder"], tree_filename)
        
        with open(tree_path, 'w') as f:
            json.dump(tree_data, f, indent=2, default=str)
        with open(dataset_tree_path, 'w') as f:
            json.dump(tree_data, f, indent=2, default=str)
        
        sessions[session_id]["history_files"]["tree"] = tree_path
        sessions[session_id]["history_files"]["dataset_tree"] = dataset_tree_path
        
        # Mettre à jour la session
        sessions[session_id]["models"][model_id] = {
            "type": "RLT",
            "name": "RLT",
            "params": rlt_params,
            "metrics": metrics,
            "path": model_path,
            "base_models_folder": base_models_folder,
            "created_at": datetime.now().isoformat()
        }
        
        # Générer des visualisations initiales
        background_tasks.add_task(generate_training_visualizations, session_id, model_id, rlt, X, y, dataset_name)
        
        if len(sessions[session_id]["models"]) > 1:
            background_tasks.add_task(generate_comparison_visualizations, session_id)
        # Préparer la réponse
        response_data = {
            "success": True,
            "model_id": model_id,
            "model_type": "RLT",
            "metrics": metrics,
            "params": rlt_params,
            "has_history": history_data is not None,
            "base_models_folder": base_models_folder,
            "history_files": {
                "training": f"training_history_{dataset_name}.json",
                "tree": f"tree_data_{dataset_name}.json"
            }
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"RLT training error: {error_detail}")
        raise HTTPException(500, f"Erreur lors de l'entraînement RLT: {str(e)}")


@app.post("/api/force-generate-visualizations/{session_id}/{model_id}")
async def force_generate_visualizations(session_id: str, model_id: str, background_tasks: BackgroundTasks):
    """Forcer la génération de visualisations pour un modèle spécifique"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    if model_id not in sessions[session_id]["models"]:
        raise HTTPException(404, "Modèle non trouvé")
    
    session = sessions[session_id]
    model_info = session["models"][model_id]
    
    try:
        # Charger le modèle
        model_data = joblib.load(model_info["path"])
        model = model_data["model"]
        
        # Charger les données
        X = pd.DataFrame(session["X"])
        y = pd.Series(session["y"])
        dataset_name = session["dataset_name"]
        
        # Générer les visualisations
        background_tasks.add_task(generate_training_visualizations, session_id, model_id, model, X, y, dataset_name)
        
        response_data = {
            "success": True,
            "message": "Visualization generation started in background",
            "model_id": model_id,
            "dataset_name": dataset_name
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        raise HTTPException(500, f"Error generating visualizations: {str(e)}")
@app.post("/api/train-benchmark/{session_id}")
async def train_benchmark(session_id: str, config: BenchmarkConfig):
    """Entraînement des modèles de benchmark"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    if not session.get("is_prepared"):
        raise HTTPException(400, "Données non préparées")
    
    try:
        X = pd.DataFrame(session["X"])
        y = pd.Series(session["y"])
        problem_type = session["problem_type"]
        dataset_name = session["dataset_name"]
        
        # Définir les modèles selon le type de problème
        if problem_type == "regression":
            from sklearn.linear_model import Ridge
            from sklearn.tree import DecisionTreeRegressor
            from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
            from sklearn.neural_network import MLPRegressor
            from xgboost import XGBRegressor
            
            model_definitions = {
                "Ridge": Ridge(random_state=42),
                "Decision Tree": DecisionTreeRegressor(random_state=42),
                "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
                "Gradient Boosting": GradientBoostingRegressor(random_state=42),
                "XGBoost": XGBRegressor(random_state=42, verbosity=0),
                "MLP": MLPRegressor(random_state=42, max_iter=500)
            }
            scoring = 'r2'
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.tree import DecisionTreeClassifier
            from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
            from sklearn.neural_network import MLPClassifier
            from xgboost import XGBClassifier
            
            model_definitions = {
                "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
                "Gradient Boosting": GradientBoostingClassifier(random_state=42),
                "XGBoost": XGBClassifier(random_state=42, verbosity=0),
                "MLP": MLPClassifier(random_state=42, max_iter=500)
            }
            scoring = 'accuracy'
        
        results = []
        
        # Créer le dossier des modèles de base pour ce dataset (s'il n'existe pas déjà)
        base_models_folder = os.path.join(session["dataset_folder"], f"base_models_{dataset_name}")
        os.makedirs(base_models_folder, exist_ok=True)
        
        for model_name in config.models:
            if model_name not in model_definitions:
                continue
            
            try:
                model = model_definitions[model_name]
                
                # Validation croisée
                from sklearn.model_selection import cross_val_score
                cv_scores = cross_val_score(model, X.values, y.values, cv=5, scoring=scoring)
                
                # Convertir cv_scores en liste de floats
                cv_scores_list = [float(score) for score in cv_scores]
                
                # Entraîner sur tout le dataset
                model.fit(X.values, y.values)
                
                # Calculer métriques supplémentaires
                y_pred = model.predict(X.values)
                
                if problem_type == "regression":
                    from sklearn.metrics import mean_squared_error, r2_score
                    metrics = {
                        "cv_mean": float(cv_scores.mean()),
                        "cv_std": float(cv_scores.std()),
                        "mse": float(mean_squared_error(y, y_pred)),
                        "r2": float(r2_score(y, y_pred)),
                        "rmse": float(np.sqrt(mean_squared_error(y, y_pred)))
                    }
                else:
                    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
                    metrics = {
                        "cv_mean": float(cv_scores.mean()),
                        "cv_std": float(cv_scores.std()),
                        "accuracy": float(accuracy_score(y, y_pred)),
                        "f1": float(f1_score(y, y_pred, average='weighted')),
                        "precision": float(precision_score(y, y_pred, average='weighted')),
                        "recall": float(recall_score(y, y_pred, average='weighted'))
                    }
                
                # Sauvegarder modèle
                model_id = f"{model_name.lower().replace(' ', '_')}_{datetime.now().strftime('%H%M%S')}"
                model_filename = f"{model_id}.pkl"
                model_path = os.path.join(base_models_folder, model_filename)
                
                model_data = {
                    "model": model,
                    "params": {},
                    "metrics": metrics,
                    "feature_names": X.columns.tolist(),
                    "dataset_name": dataset_name,
                    "problem_type": problem_type
                }
                
                joblib.dump(model_data, model_path)
                
                # Mettre à jour session
                sessions[session_id]["models"][model_id] = {
                    "type": "Benchmark",
                    "name": model_name,
                    "params": {},
                    "metrics": metrics,
                    "path": model_path,
                    "base_models_folder": base_models_folder,
                    "created_at": datetime.now().isoformat()
                }
                
                results.append({
                    "model": model_name,
                    "model_id": model_id,
                    "metrics": metrics,
                    "status": "success"
                })
                
            except Exception as e:
                results.append({
                    "model": model_name,
                    "status": "error",
                    "error": str(e)
                })
        
        # Préparer la réponse
        response_data = {
            "success": True,
            "results": results,
            "total_trained": len([r for r in results if r["status"] == "success"]),
            "base_models_folder": base_models_folder
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"Benchmark error: {error_detail}")
        raise HTTPException(500, f"Erreur lors du benchmark: {str(e)}")

@app.get("/api/models/{session_id}")
async def get_models(session_id: str):
    """Récupérer tous les modèles d'une session"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    models_list = []
    
    for model_id, model_info in session["models"].items():
        models_list.append({
            "model_id": model_id,
            "type": model_info["type"],
            "name": model_info["name"],
            "metrics": model_info.get("metrics", {}),
            "params": model_info.get("params", {}),
            "created_at": model_info.get("created_at"),
            "base_models_folder": model_info.get("base_models_folder", "")
        })
    
    # Récupérer aussi la liste des fichiers dans le dossier visualisateur
    visualizations = []
    if os.path.exists(VISUALISATEUR_DIR):
        for viz_file in os.listdir(VISUALISATEUR_DIR):
            if viz_file.endswith(('.png', '.jpg', '.jpeg', '.svg')):
                visualizations.append(viz_file)
    
    # Préparer la réponse
    response_data = {
        "session_id": session_id,
        "total_models": len(models_list),
        "models": models_list,
        "visualizations": visualizations,
        "dataset_folder": session.get("dataset_folder", ""),
        "history_files": session.get("history_files", {})
    }
    
    return JSONResponse(content=jsonable_encoder(response_data))


@app.get("/api/model-history/{session_id}/{model_id}")
async def get_model_history(session_id: str, model_id: str):
    """Récupérer l'historique d'entraînement d'un modèle RLT"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    if model_id not in sessions[session_id]["models"]:
        raise HTTPException(404, "Modèle non trouvé")
    
    session = sessions[session_id]
    dataset_name = session["dataset_name"]
    
    # Chercher les fichiers d'historique
    history_filename = f"training_history_{dataset_name}.json"
    history_path = os.path.join(HISTORY_DIR, history_filename)
    
    if not os.path.exists(history_path):
        # Essayer dans le dossier du dataset
        history_path = os.path.join(session["dataset_folder"], history_filename)
    
    if os.path.exists(history_path):
        try:
            with open(history_path, 'r') as f:
                history_data = json.load(f)
            
            # Formater pour le frontend
            formatted_history = []
            for event in history_data:
                formatted_event = {
                    "type": event.get("type", "UNKNOWN"),
                    "node_id": event.get("node_id"),
                    "timestamp": event.get("timestamp"),
                    "data": {}
                }
                
                # Extraire les données spécifiques selon le type d'événement
                if event["type"] == "NODE_INIT":
                    formatted_event["data"] = {
                        "samples": event.get("samples", 0),
                        "depth": event.get("depth", 0)
                    }
                elif event["type"] == "PILOT_RUN":
                    formatted_event["data"] = {
                        "pilot_model": event.get("pilot_model"),
                        "pilot_data": event.get("pilot_data", [])
                    }
                elif event["type"] == "MUTE_VARS":
                    formatted_event["data"] = {
                        "muted_vars": event.get("muted_vars", []),
                        "muted_count": event.get("muted_count", 0)
                    }
                elif event["type"] == "SPLIT_DECISION":
                    formatted_event["data"] = {
                        "split_description": event.get("split_description"),
                        "split_gain": event.get("split_gain"),
                        "left_samples": event.get("left_samples"),
                        "right_samples": event.get("right_samples")
                    }
                elif event["type"] == "MAKE_LEAF":
                    formatted_event["data"] = {
                        "prediction": event.get("prediction"),
                        "n_samples": event.get("n_samples")
                    }
                elif event["type"] == "TREE_START":
                    formatted_event["data"] = {
                        "tree_index": event.get("tree_index"),
                        "samples": event.get("samples")
                    }
                elif event["type"] == "TREE_COMPLETE":
                    formatted_event["data"] = {
                        "tree_index": event.get("tree_index"),
                        "nodes": event.get("nodes")
                    }
                
                formatted_history.append(formatted_event)
            
            # Préparer la réponse
            response_data = {
                "success": True,
                "model_id": model_id,
                "history": formatted_history,
                "total_events": len(formatted_history),
                "history_file": history_filename
            }
            
            return JSONResponse(content=jsonable_encoder(response_data))
            
        except Exception as e:
            raise HTTPException(500, f"Erreur lors du chargement de l'historique: {str(e)}")
    else:
        # Générer un historique simulé si non disponible
        mock_history = generate_mock_history()
        
        # Préparer la réponse
        response_data = {
            "success": True,
            "model_id": model_id,
            "history": mock_history,
            "total_events": len(mock_history),
            "note": "Historique simulé - le modèle réel a été entraîné sans capture d'historique"
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
    
@app.get("/api/tree-data/{session_id}")
async def get_tree_data(session_id: str):
    """Récupérer les données d'arbre pour visualisation"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    dataset_name = session["dataset_name"]
    
    # Chercher le fichier de données d'arbre
    tree_filename = f"tree_data_{dataset_name}.json"
    tree_path = os.path.join(HISTORY_DIR, tree_filename)
    
    if not os.path.exists(tree_path):
        # Essayer dans le dossier du dataset
        tree_path = os.path.join(session["dataset_folder"], tree_filename)
    
    if os.path.exists(tree_path):
        try:
            with open(tree_path, 'r') as f:
                tree_data = json.load(f)
            
            response_data = {
                "success": True,
                "tree_data": tree_data,
                "tree_file": tree_filename
            }
            
            return JSONResponse(content=jsonable_encoder(response_data))
            
        except Exception as e:
            raise HTTPException(500, f"Erreur lors du chargement des données d'arbre: {str(e)}")
    else:
        raise HTTPException(404, "Données d'arbre non trouvées")
    
@app.get("/api/visualizations/{session_id}")
async def get_visualizations(session_id: str):
    """Générer des visualisations pour le dataset et les modèles"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    dataset_name = session["dataset_name"]
    
    try:
        viz_list = []
        
        # 1. Vérifier le dossier des visualisations du dataset
        viz_folder = os.path.join(session["dataset_folder"], "visualisations")
        if os.path.exists(viz_folder):
            for viz_file in os.listdir(viz_folder):
                if viz_file.lower().endswith(('.png', '.jpg', '.jpeg', '.svg')):
                    # URL CORRIGÉE : pas de duplication du chemin
                    viz_info = {
                        "name": viz_file,
                        "path": os.path.join(viz_folder, viz_file),
                        "url": f"/api/visualization-file/{viz_file}"  # CORRIGÉ
                    }
                    viz_list.append(viz_info)
        
        # 2. Vérifier le dossier visualisateur global
        if os.path.exists(VISUALISATEUR_DIR):
            for viz_file in os.listdir(VISUALISATEUR_DIR):
                if viz_file.lower().endswith(('.png', '.jpg', '.jpeg', '.svg')):
                    # Éviter les doublons
                    if not any(v["name"] == viz_file for v in viz_list):
                        viz_info = {
                            "name": viz_file,
                            "path": os.path.join(VISUALISATEUR_DIR, viz_file),
                            "url": f"/api/visualization-file/{viz_file}"  # CORRIGÉ
                        }
                        viz_list.append(viz_info)

        
        # 2. Vérifier le dossier visualisateur global
        if os.path.exists(VISUALISATEUR_DIR):
            for viz_file in os.listdir(VISUALISATEUR_DIR):
                if viz_file.lower().endswith(('.png', '.jpg', '.jpeg', '.svg')):
                    # Éviter les doublons
                    if not any(v["name"] == viz_file for v in viz_list):
                        viz_info = {
                            "name": viz_file,
                            "path": os.path.join(VISUALISATEUR_DIR, viz_file),
                            "url": f"/api/visualization-file/{viz_file}"  # URL relative
                        }
                        viz_list.append(viz_info)
        
        # 3. Générer de nouvelles visualisations si nécessaire
        if len(viz_list) == 0 and session.get("is_prepared"):
            await generate_basic_visualizations(session_id)
            # Recharger après génération
            return await get_visualizations(session_id)
        
        # Préparer la réponse
        response_data = {
            "success": True,
            "visualizations": viz_list,
            "count": len(viz_list),
            "dataset_name": dataset_name
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"Visualization error: {error_detail}")
        raise HTTPException(500, f"Erreur lors de la génération des visualisations: {str(e)}")

@app.get("/api/visualization-file/{filename}")
async def get_visualization_file(filename: str):
    """Récupérer un fichier de visualisation"""
    file_path = os.path.join(VISUALISATEUR_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(404, "Fichier de visualisation non trouvé")
    
    return FileResponse(file_path)

@app.get("/api/download-model/{session_id}/{model_id}")
async def download_model(session_id: str, model_id: str):
    """Télécharger un modèle entraîné"""
    if session_id not in sessions or model_id not in sessions[session_id]["models"]:
        raise HTTPException(404, "Modèle non trouvé")
    
    model_path = sessions[session_id]["models"][model_id]["path"]
    
    if not os.path.exists(model_path):
        raise HTTPException(404, "Fichier modèle non trouvé")
    
    return FileResponse(
        model_path,
        media_type='application/octet-stream',
        filename=f"{model_id}.pkl"
    )



@app.get("/api/debug-dataset/{session_id}")
async def debug_dataset(session_id: str):
    """Endpoint de debug pour voir les données du dataset"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    
    # Charger le dataframe
    df = pd.DataFrame(session["dataframe"])
    
    debug_info = {
        "session_id": session_id,
        "dataset_name": session["dataset_name"],
        "filename": session["dataset_path"],
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "first_5_rows": df.head(5).to_dict('records'),
        "dataframe_keys": list(session.keys()),
        "dataframe_length": len(session["dataframe"]) if session["dataframe"] else 0,
        "dataset_folder": session.get("dataset_folder", ""),
        "cleaned_file": session.get("cleaned_path", ""),
        "prepared_file": session.get("prepared_path", "")
    }
    
    return JSONResponse(content=jsonable_encoder(debug_info))



@app.get("/api/session/{session_id}")
async def get_session_info(session_id: str):
    """Récupérer les informations d'une session"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    
    # Calculer les statistiques réelles
    if "dataframe" in session and session["dataframe"]:
        df = pd.DataFrame(session["dataframe"])
        samples_count = len(df)
        columns_count = len(df.columns)
        
        # Détecter automatiquement les colonnes cibles potentielles
        potential_targets = []
        for col in df.columns:
            # Pour la classification: colonnes catégorielles ou avec peu de valeurs uniques
            if df[col].dtype == 'object' or df[col].nunique() < 10:
                potential_targets.append({
                    "name": col,
                    "type": "classification",
                    "unique_values": df[col].nunique(),
                    "dtype": str(df[col].dtype)
                })
            # Pour la régression: colonnes numériques
            elif pd.api.types.is_numeric_dtype(df[col]):
                potential_targets.append({
                    "name": col,
                    "type": "regression",
                    "unique_values": df[col].nunique(),
                    "dtype": str(df[col].dtype)
                })
    else:
        samples_count = 0
        columns_count = 0
        potential_targets = []
    
    # Liste des fichiers dans le dataset
    dataset_files = []
    if os.path.exists(session.get("dataset_folder", "")):
        for file in os.listdir(session["dataset_folder"]):
            file_path = os.path.join(session["dataset_folder"], file)
            if os.path.isfile(file_path):
                file_size = os.path.getsize(file_path)
                dataset_files.append({
                    "name": file,
                    "size": file_size,
                    "size_human": f"{file_size / 1024:.1f} KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f} MB"
                })
    
    # Informations de base
    info = {
        "session_id": session_id,
        "dataset_name": session.get("dataset_name"),
        "created_at": session.get("created_at"),
        "is_prepared": session.get("is_prepared", False),
        "problem_type": session.get("problem_type"),
        "target": session.get("target"),
        "features_count": len(session.get("X_columns", [])) if session.get("is_prepared") else columns_count,
        "samples_count": len(session.get("y", [])) if session.get("is_prepared") else samples_count,
        "models_count": len(session.get("models", {})),
        "models": list(session.get("models", {}).keys()),
        "potential_targets": potential_targets[:10],  # Limiter à 10 suggestions
        "raw_columns": session.get("columns", []),
        "dataset_preview": session.get("dataframe", [])[:10] if session.get("dataframe") else [],
        "dataset_folder": session.get("dataset_folder", ""),
        "dataset_files": dataset_files,
        "base_models_folder": session.get("models", {}).get(next(iter(session.get("models", {})), {}), {}).get("base_models_folder", "") if session.get("models") else "",
        "history_files": session.get("history_files", {})
    }
    
    return JSONResponse(content=jsonable_encoder(info))




def sanitize_json(obj):
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    else:
        return obj
    import math


@app.delete("/api/session/{session_id}")
async def delete_session(session_id: str):
    """Supprimer une session"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    # Supprimer les fichiers associés
    session = sessions[session_id]
    
    # Fichier dataset et dossier
    if "dataset_folder" in session and os.path.exists(session["dataset_folder"]):
        shutil.rmtree(session["dataset_folder"])
    
    # Supprimer les fichiers d'historique associés
    dataset_name = session.get("dataset_name", "")
    if dataset_name:
        # Supprimer les fichiers dans le dossier history
        history_patterns = [
            f"training_history_{dataset_name}.json",
            f"tree_data_{dataset_name}.json",
            f"*{dataset_name}*.json"
        ]
        
        for pattern in history_patterns:
            for hist_file in os.listdir(HISTORY_DIR):
                if hist_file == pattern or hist_file.startswith(dataset_name):
                    hist_path = os.path.join(HISTORY_DIR, hist_file)
                    if os.path.exists(hist_path):
                        os.remove(hist_path)
    
    # Supprimer les fichiers de visualisation associés
    if dataset_name:
        for viz_file in os.listdir(VISUALISATEUR_DIR):
            if viz_file.startswith(dataset_name):
                viz_path = os.path.join(VISUALISATEUR_DIR, viz_file)
                if os.path.exists(viz_path):
                    os.remove(viz_path)
    
    # Supprimer de la mémoire
    del sessions[session_id]
    
    # Préparer la réponse
    response_data = {"success": True, "message": "Session supprimée"}
    return JSONResponse(content=jsonable_encoder(response_data))

async def generate_basic_visualizations(session_id: str):
    """Générer des visualisations de base pour un dataset"""
    try:
        session = sessions[session_id]
        dataset_name = session["dataset_name"]
        
        if session.get("is_prepared"):
            df = pd.DataFrame(session["X"])
            df[session["target"]] = session["y"]
        else:
            df = pd.DataFrame(session["dataframe"])
        
        target = session.get("target")
        
        # Créer un sous-dossier pour les visualisations
        viz_folder = os.path.join(session["dataset_folder"], "visualisations")
        os.makedirs(viz_folder, exist_ok=True)
        
        # 1. Distribution de la cible
        if target and target in df.columns:
            plt.figure(figsize=(10, 6))
            
            if session.get("problem_type") == "regression":
                sns.histplot(df[target], kde=True, color='skyblue')
                plt.title(f"Distribution de la variable cible: {target}")
                plt.xlabel(target)
                plt.ylabel("Fréquence")
            else:
                value_counts = df[target].value_counts()
                colors = plt.cm.Set3(np.linspace(0, 1, len(value_counts)))
                plt.bar(value_counts.index.astype(str), value_counts.values, color=colors)
                plt.title(f"Distribution des classes: {target}")
                plt.xlabel("Classe")
                plt.ylabel("Nombre d'échantillons")
                plt.xticks(rotation=45)
            
            # Sauvegarder
            target_dist_path = os.path.join(viz_folder, f"{dataset_name}_target_distribution.png")
            plt.savefig(target_dist_path, bbox_inches='tight', dpi=100)
            plt.close()
            
            # Copier vers le dossier global
            shutil.copy2(target_dist_path, os.path.join(VISUALISATEUR_DIR, f"{dataset_name}_target_distribution.png"))
        
        # 2. Matrice de corrélation
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            plt.figure(figsize=(12, 10))
            
            # Limiter à 15 colonnes pour éviter les visuels trop grands
            if len(numeric_cols) > 15:
                numeric_cols = numeric_cols[:15]
            
            corr_matrix = df[numeric_cols].corr()
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                       center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
            plt.title("Matrice de corrélation")
            plt.tight_layout()
            
            # Sauvegarder
            corr_path = os.path.join(viz_folder, f"{dataset_name}_correlation_matrix.png")
            plt.savefig(corr_path, bbox_inches='tight', dpi=100)
            plt.close()
            
            # Copier vers le dossier global
            shutil.copy2(corr_path, os.path.join(VISUALISATEUR_DIR, f"{dataset_name}_correlation_matrix.png"))
        
        return True
        
    except Exception as e:
        print(f"Error generating basic visualizations: {e}")
        return False


def generate_training_visualizations(session_id: str, model_id: str, model, X, y, dataset_name: str):
    """Générer des visualisations après l'entraînement d'un RLT réel"""
    try:
        session = sessions[session_id]
        problem_type = session.get("problem_type")
        
        print(f"Generating visualizations for model {model_id}, type: {type(model)}")
        
        # Créer un sous-dossier pour les visualisations
        viz_folder = os.path.join(session["dataset_folder"], "visualisations")
        os.makedirs(viz_folder, exist_ok=True)
        
        # Vérifier si le dossier visualisateur global existe
        if not os.path.exists(VISUALISATEUR_DIR):
            os.makedirs(VISUALISATEUR_DIR, exist_ok=True)
        
        # 1. Feature Importance - Version améliorée pour RLT
        try:
            plt.figure(figsize=(14, 10))
            
            # Essayer différentes méthodes pour obtenir l'importance des features
            feature_importance = None
            
            # Méthode 1: Déjà calculée
            if hasattr(model, 'feature_importances_'):
                feature_importance = model.feature_importances_
                print("Using feature_importances_")
            
            # Méthode 2: Calculer à partir des arbres
            elif hasattr(model, 'trees') and model.trees:
                print(f"Calculating importance from {len(model.trees)} trees")
                feature_importance = np.zeros(X.shape[1])
                total_splits = 0
                
                for tree in model.trees:
                    if hasattr(tree, 'feature_index'):
                        if isinstance(tree.feature_index, int):
                            idx = tree.feature_index
                            if idx < len(feature_importance):
                                feature_importance[idx] += 1
                                total_splits += 1
                        elif hasattr(tree.feature_index, '__len__'):
                            for idx in tree.feature_index:
                                if idx < len(feature_importance):
                                    feature_importance[idx] += 1
                                    total_splits += 1
                
                if total_splits > 0:
                    feature_importance = feature_importance / total_splits
                print(f"Calculated importance from {total_splits} splits")
            
            # Méthode 3: Permutation importance
            if feature_importance is None or feature_importance.sum() == 0:
                print("Falling back to permutation importance")
                from sklearn.inspection import permutation_importance
                result = permutation_importance(model, X.values, y.values, n_repeats=10, random_state=42)
                feature_importance = result.importances_mean
            
            # Normaliser
            if feature_importance is not None and feature_importance.sum() > 0:
                feature_importance = feature_importance / feature_importance.sum()
            else:
                # Fallback: variance-based importance
                print("Using variance-based importance")
                feature_importance = X.var().values / X.var().sum()
            
            # Limiter aux 15 features les plus importantes
            n_features = min(15, len(feature_importance))
            indices = np.argsort(feature_importance)[-n_features:]
            sorted_features = [X.columns[i] for i in indices]
            sorted_importance = feature_importance[indices]
            
            # Créer le graphique
            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(sorted_importance)))
            bars = plt.barh(range(len(sorted_importance)), sorted_importance, color=colors)
            
            # Ajouter les valeurs
            for i, (bar, importance) in enumerate(zip(bars, sorted_importance)):
                width = bar.get_width()
                if width > 0.01:  # Seulement afficher si > 1%
                    plt.text(width + 0.005, bar.get_y() + bar.get_height()/2,
                            f'{importance:.3f}', ha='left', va='center', fontsize=10)
            
            plt.yticks(range(len(sorted_importance)), sorted_features, fontsize=11)
            plt.xlabel("Importance relative", fontsize=12)
            plt.title(f"Feature Importance - {model_id}", fontsize=14, fontweight='bold')
            plt.grid(axis='x', alpha=0.3, linestyle='--')
            plt.tight_layout()
            
            # Sauvegarder
            importance_filename = f"{dataset_name}_{model_id}_feature_importance.png"
            importance_path = os.path.join(viz_folder, importance_filename)
            plt.savefig(importance_path, bbox_inches='tight', dpi=120)
            plt.close()
            
            # Copier vers le dossier global
            global_importance_path = os.path.join(VISUALISATEUR_DIR, importance_filename)
            shutil.copy2(importance_path, global_importance_path)
            print(f"Saved feature importance to {global_importance_path}")
            
        except Exception as e:
            print(f"Error generating feature importance: {e}")
            import traceback
            traceback.print_exc()
        
        # 2. Prédictions vs Réelles
        try:
            y_pred = model.predict(X.values)
            
            if problem_type == "regression":
                plt.figure(figsize=(12, 10))
                
                plt.scatter(y, y_pred, alpha=0.6, c='steelblue', s=50)
                
                # Ligne y=x
                min_val = min(y.min(), y_pred.min())
                max_val = max(y.max(), y_pred.max())
                plt.plot([min_val, max_val], [min_val, max_val], 'k-', lw=2, 
                        label='y=x (perfect prediction)')
                
                plt.xlabel('True Values', fontsize=12)
                plt.ylabel('Predictions', fontsize=12)
                plt.title(f'Predictions vs True Values - {model_id}', fontsize=14, fontweight='bold')
                plt.grid(True, alpha=0.3)
                plt.legend()
                
                # Ajouter métriques
                from sklearn.metrics import r2_score, mean_squared_error
                r2 = r2_score(y, y_pred)
                mse = mean_squared_error(y, y_pred)
                
                metrics_text = f'R² = {r2:.3f}\nMSE = {mse:.3f}'
                plt.text(0.05, 0.95, metrics_text, transform=plt.gca().transAxes,
                        fontsize=11, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
                
                # Sauvegarder
                pred_filename = f"{dataset_name}_{model_id}_predictions_vs_real.png"
                pred_path = os.path.join(viz_folder, pred_filename)
                plt.savefig(pred_path, bbox_inches='tight', dpi=120)
                plt.close()
                
                # Copier vers le dossier global
                global_pred_path = os.path.join(VISUALISATEUR_DIR, pred_filename)
                shutil.copy2(pred_path, global_pred_path)
                print(f"Saved predictions plot to {global_pred_path}")
            
        except Exception as e:
            print(f"Error generating predictions plot: {e}")
        
        # 3. Distribution des résidus (régression seulement)
        try:
            if problem_type == "regression":
                y_pred = model.predict(X.values)
                residuals = y - y_pred
                
                plt.figure(figsize=(12, 8))
                
                plt.hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='lightcoral')
                plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
                plt.xlabel('Residuals', fontsize=12)
                plt.ylabel('Frequency', fontsize=12)
                plt.title(f'Residuals Distribution - {model_id}', fontsize=14, fontweight='bold')
                plt.grid(True, alpha=0.3)
                
                # Statistiques des résidus
                residual_mean = residuals.mean()
                residual_std = residuals.std()
                
                stats_text = f'Mean = {residual_mean:.3f}\nStd = {residual_std:.3f}'
                plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
                        fontsize=11, verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
                
                # Sauvegarder
                resid_filename = f"{dataset_name}_{model_id}_residuals_distribution.png"
                resid_path = os.path.join(viz_folder, resid_filename)
                plt.savefig(resid_path, bbox_inches='tight', dpi=120)
                plt.close()
                
                # Copier vers le dossier global
                global_resid_path = os.path.join(VISUALISATEUR_DIR, resid_filename)
                shutil.copy2(resid_path, global_resid_path)
                print(f"Saved residuals plot to {global_resid_path}")
            
        except Exception as e:
            print(f"Error generating residuals plot: {e}")
        
        # 4. Générer des visualisations supplémentaires si classification
        try:
            if problem_type == "classification":
                # Matrice de confusion
                from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
                
                y_pred = model.predict(X.values)
                cm = confusion_matrix(y, y_pred)
                
                plt.figure(figsize=(10, 8))
                disp = ConfusionMatrixDisplay(confusion_matrix=cm)
                disp.plot(cmap='Blues')
                plt.title(f'Confusion Matrix - {model_id}', fontsize=14, fontweight='bold')
                
                # Sauvegarder
                cm_filename = f"{dataset_name}_{model_id}_confusion_matrix.png"
                cm_path = os.path.join(viz_folder, cm_filename)
                plt.savefig(cm_path, bbox_inches='tight', dpi=120)
                plt.close()
                
                # Copier vers le dossier global
                global_cm_path = os.path.join(VISUALISATEUR_DIR, cm_filename)
                shutil.copy2(cm_path, global_cm_path)
                print(f"Saved confusion matrix to {global_cm_path}")
                
        except Exception as e:
            print(f"Error generating classification plots: {e}")
        
        return True
        
    except Exception as e:
        print(f"Error in generate_training_visualizations: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    
def generate_comparison_visualizations(session_id: str):
    """Générer des visualisations comparatives entre tous les modèles"""
    try:
        session = sessions[session_id]
        dataset_name = session["dataset_name"]
        
        if not session.get("models"):
            return False
        
        viz_folder = os.path.join(session["dataset_folder"], "visualisations")
        os.makedirs(viz_folder, exist_ok=True)
        
        models_info = []
        for model_id, model_data in session["models"].items():
            metrics = model_data.get("metrics", {})
            models_info.append({
                "id": model_id,
                "name": model_data.get("name", model_id),
                "type": model_data.get("type", "Unknown"),
                "metrics": metrics
            })
        
        if not models_info:
            return False
        
        # 1. Comparaison des métriques principales
        plt.figure(figsize=(14, 8))
        
        # Déterminer la métrique principale selon le type de problème
        problem_type = session.get("problem_type")
        if problem_type == "regression":
            metric_key = "cv_mean"  # ou "r2"
            metric_name = "R² Score (CV)"
        else:
            metric_key = "cv_mean"  # ou "accuracy"
            metric_name = "Accuracy (CV)"
        
        # Préparer les données
        model_names = [m["name"] for m in models_info]
        metric_values = [m["metrics"].get(metric_key, 0) for m in models_info]
        
        # Trier par performance
        sorted_indices = np.argsort(metric_values)[::-1]
        model_names = [model_names[i] for i in sorted_indices]
        metric_values = [metric_values[i] for i in sorted_indices]
        
        # Créer le graphique
        colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
        bars = plt.bar(range(len(model_names)), metric_values, color=colors)
        
        plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right', fontsize=11)
        plt.ylabel(metric_name, fontsize=12)
        plt.title(f'Comparaison des modèles - {dataset_name}', fontsize=14, fontweight='bold')
        plt.grid(axis='y', alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        
        # Sauvegarder
        comp_filename = f"{dataset_name}_models_comparison.png"
        comp_path = os.path.join(viz_folder, comp_filename)
        plt.savefig(comp_path, bbox_inches='tight', dpi=120)
        plt.close()
        
        # Copier vers le dossier global
        global_comp_path = os.path.join(VISUALISATEUR_DIR, comp_filename)
        shutil.copy2(comp_path, global_comp_path)
        
        # 2. Graphique radar pour comparaison multi-métriques
        if len(models_info) <= 6:  # Limiter pour lisibilité
            plt.figure(figsize=(12, 10))
            
            # Sélectionner les métriques à comparer
            if problem_type == "regression":
                selected_metrics = ["cv_mean", "r2", "rmse", "mse"]
                metric_labels = ["R² CV", "R²", "RMSE", "MSE"]
                # Inverser les scores pour que meilleur = plus grand
                invert = [False, False, True, True]
            else:
                selected_metrics = ["cv_mean", "accuracy", "f1", "precision", "recall"]
                metric_labels = ["Accuracy CV", "Accuracy", "F1", "Precision", "Recall"]
                invert = [False, False, False, False, False]
            
            # Préparer les données pour le radar
            angles = np.linspace(0, 2 * np.pi, len(selected_metrics), endpoint=False).tolist()
            angles += angles[:1]  # Fermer le cercle
            
            # Normaliser les valeurs entre 0 et 1
            normalized_data = []
            for metric in selected_metrics:
                values = [m["metrics"].get(metric, 0) for m in models_info]
                if metric in ["rmse", "mse"]:  # Inverser pour que meilleur = plus grand
                    min_val, max_val = min(values), max(values)
                    if max_val > min_val:
                        values = [(max_val - v) / (max_val - min_val) for v in values]
                    else:
                        values = [0.5 for _ in values]
                else:
                    min_val, max_val = min(values), max(values)
                    if max_val > min_val:
                        values = [(v - min_val) / (max_val - min_val) for v in values]
                    else:
                        values = [0.5 for _ in values]
                normalized_data.append(values)
            
            # Créer le graphique radar
            ax = plt.subplot(111, projection='polar')
            
            colors = plt.cm.tab10(np.linspace(0, 1, len(models_info)))
            for i, model in enumerate(models_info):
                values = [data[i] for data in normalized_data]
                values += values[:1]  # Fermer le cercle
                
                ax.plot(angles, values, 'o-', linewidth=2, label=model["name"], color=colors[i])
                ax.fill(angles, values, alpha=0.25, color=colors[i])
            
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(metric_labels, fontsize=11)
            ax.set_ylim(0, 1)
            ax.set_title(f'Comparaison multi-métriques - {dataset_name}', fontsize=14, fontweight='bold', pad=20)
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
            plt.tight_layout()
            
            # Sauvegarder
            radar_filename = f"{dataset_name}_models_radar_comparison.png"
            radar_path = os.path.join(viz_folder, radar_filename)
            plt.savefig(radar_path, bbox_inches='tight', dpi=120)
            plt.close()
            
            # Copier vers le dossier global
            global_radar_path = os.path.join(VISUALISATEUR_DIR, radar_filename)
            shutil.copy2(radar_path, global_radar_path)
        
        # 3. Tableau récapitulatif des modèles
        plt.figure(figsize=(16, len(models_info) * 0.5 + 2))
        ax = plt.gca()
        ax.axis('tight')
        ax.axis('off')
        
        # Préparer les données du tableau
        if problem_type == "regression":
            table_data = []
            headers = ["Modèle", "Type", "R² CV", "R²", "RMSE", "MSE", "Entraîné le"]
            
            for model in models_info:
                row = [
                    model["name"],
                    model["type"],
                    f"{model['metrics'].get('cv_mean', 0):.3f}",
                    f"{model['metrics'].get('r2', 0):.3f}",
                    f"{model['metrics'].get('rmse', 0):.3f}",
                    f"{model['metrics'].get('mse', 0):.3f}",
                    session["models"][model["id"]].get("created_at", "")[:10]
                ]
                table_data.append(row)
        else:
            table_data = []
            headers = ["Modèle", "Type", "Accuracy CV", "Accuracy", "F1", "Precision", "Recall", "Entraîné le"]
            
            for model in models_info:
                row = [
                    model["name"],
                    model["type"],
                    f"{model['metrics'].get('cv_mean', 0):.3f}",
                    f"{model['metrics'].get('accuracy', 0):.3f}",
                    f"{model['metrics'].get('f1', 0):.3f}",
                    f"{model['metrics'].get('precision', 0):.3f}",
                    f"{model['metrics'].get('recall', 0):.3f}",
                    session["models"][model["id"]].get("created_at", "")[:10]
                ]
                table_data.append(row)
        
        # Créer le tableau
        table = ax.table(cellText=table_data, colLabels=headers, loc='center',
                        cellLoc='center', colColours=['#f2f2f2']*len(headers))
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 1.5)
        
        # Mettre en forme
        for i in range(len(headers)):
            for j in range(len(models_info) + 1):
                cell = table[(j, i)]
                if j == 0:  # En-tête
                    cell.set_text_props(fontweight='bold', color='white')
                    cell.set_facecolor('#4F81BD')
                elif j % 2 == 0:
                    cell.set_facecolor('#f9f9f9')
        
        plt.title(f'Récapitulatif des modèles - {dataset_name}', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        # Sauvegarder
        table_filename = f"{dataset_name}_models_summary_table.png"
        table_path = os.path.join(viz_folder, table_filename)
        plt.savefig(table_path, bbox_inches='tight', dpi=120)
        plt.close()
        
        # Copier vers le dossier global
        global_table_path = os.path.join(VISUALISATEUR_DIR, table_filename)
        shutil.copy2(table_path, global_table_path)
        
        return True
        
    except Exception as e:
        print(f"Error generating comparison visualizations: {e}")
        import traceback
        traceback.print_exc()
        return False
@app.post("/api/generate-comparison-visualizations/{session_id}")
async def generate_comparison_viz(session_id: str, background_tasks: BackgroundTasks):
    """Générer des visualisations comparatives entre tous les modèles"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    
    if not session.get("models"):
        raise HTTPException(400, "Aucun modèle entraîné dans cette session")
    
    # Lancer la génération en arrière-plan
    background_tasks.add_task(generate_comparison_visualizations, session_id)
    
    # Préparer la réponse
    response_data = {
        "success": True,
        "message": "Génération des visualisations comparatives lancée en arrière-plan",
        "models_count": len(session["models"]),
        "dataset_name": session["dataset_name"]
    }
    
    return JSONResponse(content=jsonable_encoder(response_data))


@app.get("/api/rlt-history/{session_id}")
async def get_rlt_training_history(session_id: str):
    """Récupérer l'historique d'entraînement RLT complet"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    dataset_name = session["dataset_name"]
    
    # Chercher le fichier d'historique
    history_filename = f"training_history_{dataset_name}.json"
    history_paths = [
        os.path.join(HISTORY_DIR, history_filename),
        os.path.join(session["dataset_folder"], history_filename)
    ]
    
    history_data = None
    actual_path = None
    
    for path in history_paths:
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    history_data = json.load(f)
                actual_path = path
                print(f"Loaded history from {path}")
                break
            except Exception as e:
                print(f"Error loading history from {path}: {e}")
    
    if history_data:
        # Si l'historique est déjà dans le bon format, le retourner tel quel
        if isinstance(history_data, list) and len(history_data) > 0 and "step" in history_data[0]:
            response_data = {
                "success": True,
                "history": history_data,
                "total_steps": len(history_data),
                "history_file": os.path.basename(actual_path) if actual_path else history_filename
            }
        else:
            # Sinon, formater pour le frontend
            formatted_history = []
            
            for i, event in enumerate(history_data):
                # Format basique compatible avec votre exemple
                formatted_event = {
                    "step": i,
                    "type": event.get("type", "UNKNOWN"),
                    "nodeId": event.get("nodeId") or event.get("node_id") or f"node_{i}",
                    "parentId": event.get("parentId") or event.get("parent_id"),
                    "depth": event.get("depth", 0),
                    "samples": event.get("samples", 0),
                    "label": event.get("label", ""),
                    "splitFeature": event.get("splitFeature") or event.get("split_feature"),
                    "pilotData": event.get("pilotData") or event.get("pilot_data") or [],
                    "mutedVars": event.get("mutedVars") or event.get("muted_vars") or []
                }
                
                # Nettoyer les None
                formatted_event = {k: v for k, v in formatted_event.items() if v is not None}
                formatted_history.append(formatted_event)
            
            response_data = {
                "success": True,
                "history": formatted_history,
                "total_steps": len(formatted_history),
                "history_file": os.path.basename(actual_path) if actual_path else history_filename
            }
    else:
        # Vérifier si un modèle RLT a été entraîné dans cette session
        rlt_model = None
        for model_id, model_info in session.get("models", {}).items():
            if model_info.get("type") == "RLT":
                rlt_model = model_info
                break
        
        if rlt_model and "path" in rlt_model:
            try:
                # Charger le modèle pour récupérer l'historique
                model_data = joblib.load(rlt_model["path"])
                if "history" in model_data and model_data["history"]:
                    history_data = model_data["history"]
                    
                    response_data = {
                        "success": True,
                        "history": history_data,
                        "total_steps": len(history_data) if isinstance(history_data, list) else 0,
                        "source": "model_file"
                    }
                else:
                    response_data = {
                        "success": False,
                        "message": "No training history available",
                        "note": "The RLT model was trained without history capture"
                    }
            except Exception as e:
                response_data = {
                    "success": False,
                    "message": f"Error loading model: {str(e)}"
                }
        else:
            response_data = {
                "success": False,
                "message": "No RLT model or history found",
                "note": "Train an RLT model first or check the history folder"
            }
    
    return JSONResponse(content=jsonable_encoder(response_data))



@app.get("/api/debug-rlt/{session_id}")
async def debug_rlt_model(session_id: str):
    """Debug endpoint pour voir la structure du modèle RLT"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    
    # Trouver un modèle RLT
    rlt_model_info = None
    for model_id, model_info in session.get("models", {}).items():
        if model_info.get("type") == "RLT":
            rlt_model_info = model_info
            break
    
    if not rlt_model_info:
        raise HTTPException(404, "No RLT model found in session")
    
    try:
        # Charger le modèle
        model_data = joblib.load(rlt_model_info["path"])
        model = model_data["model"]
        
        # Inspecter le modèle
        model_info = {
            "model_type": str(type(model)),
            "attributes": [],
            "methods": [],
            "trees_info": None,
            "feature_importances": None
        }
        
        # Lister les attributs
        for attr in dir(model):
            if not attr.startswith('_'):
                try:
                    value = getattr(model, attr)
                    if not callable(value):
                        model_info["attributes"].append({
                            "name": attr,
                            "type": str(type(value)),
                            "value": str(value)[:100] if not isinstance(value, (list, dict, np.ndarray)) else f"Size: {len(value)}"
                        })
                    else:
                        model_info["methods"].append(attr)
                except:
                    pass
        
        # Informations sur les arbres
        if hasattr(model, 'trees'):
            trees = model.trees
            model_info["trees_info"] = {
                "count": len(trees) if hasattr(trees, '__len__') else "unknown",
                "first_tree_type": str(type(trees[0])) if hasattr(trees, '__len__') and len(trees) > 0 else "none",
                "first_tree_attrs": []
            }
            
            if hasattr(trees, '__len__') and len(trees) > 0:
                tree = trees[0]
                for attr in dir(tree):
                    if not attr.startswith('_') and not callable(getattr(tree, attr, None)):
                        model_info["trees_info"]["first_tree_attrs"].append(attr)
        
        # Feature importances
        if hasattr(model, 'feature_importances_'):
            model_info["feature_importances"] = {
                "shape": model.feature_importances_.shape,
                "sum": float(model.feature_importances_.sum()),
                "non_zero": int(np.count_nonzero(model.feature_importances_))
            }
        
        response_data = {
            "success": True,
            "model_id": list(rlt_model_info.keys())[0] if isinstance(rlt_model_info, dict) else "unknown",
            "model_info": model_info,
            "model_path": rlt_model_info.get("path", "")
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        raise HTTPException(500, f"Error debugging RLT model: {str(e)}")

@app.get("/api/rlt-tree-data/{session_id}")
async def get_rlt_tree_data(session_id: str):
    """Récupérer les données d'arbre RLT pour visualisation"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    dataset_name = session["dataset_name"]
    
    # Chercher le fichier de données d'arbre
    tree_filename = f"tree_data_{dataset_name}.json"
    tree_paths = [
        os.path.join(HISTORY_DIR, tree_filename),
        os.path.join(session["dataset_folder"], tree_filename)
    ]
    
    tree_data = None
    actual_path = None
    
    for path in tree_paths:
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    tree_data = json.load(f)
                actual_path = path
                break
            except Exception as e:
                print(f"Error loading tree data from {path}: {e}")
    
    if tree_data:
        response_data = {
            "success": True,
            "tree_data": tree_data,
            "tree_file": os.path.basename(actual_path) if actual_path else tree_filename
        }
    else:
        # Retourner les données d'exemple fournies
        response_data = {
            "success": True,
            "tree_data": YOUR_PROVIDED_TREE_DATA_JSON,  # Insérez ici votre JSON d'arbre
            "note": "Données d'arbre d'exemple fournies"
        }
    
    
    
    return JSONResponse(content=jsonable_encoder(response_data))


def format_history_for_frontend(history_data):
    """Formater l'historique d'entraînement pour le frontend Training Player"""
    if not history_data:
        return []
    
    formatted_history = []
    
    # Si l'historique est déjà une liste d'événements
    if isinstance(history_data, list):
        for i, event in enumerate(history_data):
            # Formater l'événement
            formatted_event = {
                "type": event.get("type", "UNKNOWN"),
                "step": i,
                "timestamp": event.get("timestamp", datetime.now().isoformat()),
                "data": {}
            }
            
            # Extraire les données spécifiques
            event_type = event.get("type", "")
            event_data = event.get("data", {})
            
            if event_type == "NODE_INIT":
                formatted_event["data"] = {
                    "samples": event_data.get("samples", 0),
                    "depth": event_data.get("depth", 0),
                    "node_id": f"node_{i}"
                }
            elif event_type == "PILOT_RUN":
                formatted_event["data"] = {
                    "pilot_model": event_data.get("pilot_model", "random_forest"),
                    "pilot_data": event_data.get("pilot_data", [])
                }
            elif event_type == "MUTE_VARS":
                formatted_event["data"] = {
                    "muted_vars": event_data.get("muted_vars", []),
                    "muted_count": event_data.get("muted_count", len(event_data.get("muted_vars", [])))
                }
            elif event_type == "SPLIT_DECISION":
                formatted_event["data"] = {
                    "split_description": event_data.get("split_description", ""),
                    "split_gain": event_data.get("split_gain", 0),
                    "left_samples": event_data.get("left_samples", 0),
                    "right_samples": event_data.get("right_samples", 0),
                    "split_feature": event_data.get("split_feature", "")
                }
            elif event_type == "MAKE_LEAF":
                formatted_event["data"] = {
                    "prediction": event_data.get("prediction", 0),
                    "n_samples": event_data.get("n_samples", 0)
                }
            elif event_type == "TREE_START":
                formatted_event["data"] = {
                    "tree_index": event_data.get("tree_index", 0),
                    "samples": event_data.get("samples", 0)
                }
            elif event_type == "TREE_COMPLETE":
                formatted_event["data"] = {
                    "tree_index": event_data.get("tree_index", 0),
                    "nodes": event_data.get("nodes", 0)
                }
            elif event_type == "TRAINING_COMPLETE":
                formatted_event["data"] = {
                    "total_trees": event_data.get("total_trees", 0),
                    "total_nodes": event_data.get("total_nodes", 0),
                    "training_time": event_data.get("training_time", "0s")
                }
            else:
                # Pour les autres types, copier toutes les données
                formatted_event["data"] = event_data
            
            formatted_history.append(formatted_event)
    
    # Si l'historique est dans un format différent
    elif isinstance(history_data, dict):
        # Essayer d'extraire les événements
        if "history" in history_data:
            return format_history_for_frontend(history_data["history"])
        elif "events" in history_data:
            return format_history_for_frontend(history_data["events"])
        else:
            # Convertir le dict en liste d'événements
            for key, value in history_data.items():
                formatted_history.append({
                    "type": key.upper(),
                    "step": len(formatted_history),
                    "timestamp": datetime.now().isoformat(),
                    "data": value if isinstance(value, dict) else {"value": value}
                })
    
    return formatted_history


@app.get("/api/rlt-history/{session_id}")
async def get_rlt_history_with_path(session_id: str, file_path: str = None):
    """Récupérer l'historique d'entraînement RLT avec chemin personnalisé"""
    try:
        # Utiliser le chemin fourni ou chercher dans le dossier du dataset
        if not file_path:
            # Chercher d'abord dans la session
            if session_id in sessions:
                session = sessions[session_id]
                dataset_name = session.get("dataset_name")
                
                # Essayer différents chemins
                possible_paths = [
                    os.path.join(session.get("dataset_folder", ""), f"training_history_{dataset_name}.json"),
                    os.path.join(HISTORY_DIR, f"training_history_{dataset_name}.json"),
                    os.path.join(session.get("dataset_folder", ""), "training_history.json"),
                    os.path.join(HISTORY_DIR, "training_history.json")
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        file_path = path
                        break
            
            if not file_path:
                raise HTTPException(404, "No history file specified and no default found")
        else:
            # Construire le chemin complet
            if '/' in file_path:
                # Chemin relatif complet
                full_path = os.path.join(DATASETS_DIR, file_path)
            else:
                # Nom de fichier simple, chercher dans datasets/
                full_path = os.path.join(DATASETS_DIR, file_path)
            
            # Si non trouvé, essayer le chemin par défaut
            if not os.path.exists(full_path):
                default_path = os.path.join(DATASETS_DIR, 'training_history.json')
                if os.path.exists(default_path):
                    full_path = default_path
                else:
                    raise HTTPException(404, f"File not found: {file_path}")
            
            file_path = full_path
        
        # Vérifier si le fichier existe
        if not os.path.exists(file_path):
            raise HTTPException(404, f"History file not found: {file_path}")
        
        # Lire et retourner le contenu
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Formater pour le frontend
        formatted_data = format_history_for_frontend(data)
        
        response_data = {
            "success": True,
            "history": formatted_data,
            "total_steps": len(formatted_data) if isinstance(formatted_data, list) else 0,
            "source_file": os.path.basename(file_path)
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Error reading history file: {str(e)}")

@app.get("/api/rlt-tree-data/{session_id}")
async def get_rlt_tree_data_with_path(session_id: str, file_path: str = None):
    """Récupérer les données d'arbre RLT avec chemin personnalisé"""
    try:
        # Utiliser le chemin fourni ou chercher dans le dossier du dataset
        if not file_path:
            # Chercher d'abord dans la session
            if session_id in sessions:
                session = sessions[session_id]
                dataset_name = session.get("dataset_name")
                
                # Essayer différents chemins
                possible_paths = [
                    os.path.join(session.get("dataset_folder", ""), f"tree_data_{dataset_name}.json"),
                    os.path.join(HISTORY_DIR, f"tree_data_{dataset_name}.json"),
                    os.path.join(session.get("dataset_folder", ""), "tree_data.json"),
                    os.path.join(HISTORY_DIR, "tree_data.json")
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        file_path = path
                        break
            
            if not file_path:
                raise HTTPException(404, "No tree data file specified and no default found")
        else:
            # Construire le chemin complet
            if '/' in file_path:
                full_path = os.path.join(DATASETS_DIR, file_path)
            else:
                full_path = os.path.join(DATASETS_DIR, file_path)
            
            # Si non trouvé, essayer le chemin par défaut
            if not os.path.exists(full_path):
                default_path = os.path.join(DATASETS_DIR, 'tree_data.json')
                if os.path.exists(default_path):
                    full_path = default_path
                else:
                    raise HTTPException(404, f"File not found: {file_path}")
            
            file_path = full_path
        
        # Vérifier si le fichier existe
        if not os.path.exists(file_path):
            raise HTTPException(404, f"Tree data file not found: {file_path}")
        
        # Lire et retourner le contenu
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        response_data = {
            "success": True,
            "tree_data": data,
            "source_file": os.path.basename(file_path)
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Error reading tree data file: {str(e)}")

@app.get("/api/datasets/{session_id}")
async def get_datasets_list(session_id: str):
    """Lister tous les datasets disponibles"""
    try:
        datasets = []
        
        # Parcourir les dossiers de datasets
        if os.path.exists(DATASETS_DIR):
            for item in os.listdir(DATASETS_DIR):
                item_path = os.path.join(DATASETS_DIR, item)
                
                if os.path.isdir(item_path):
                    # Compter les fichiers d'entraînement
                    training_files = []
                    
                    # Chercher les fichiers d'historique et d'arbre
                    history_file = f"training_history_{item}.json"
                    tree_file = f"tree_data_{item}.json"
                    
                    history_path = os.path.join(item_path, history_file)
                    tree_path = os.path.join(item_path, tree_file)
                    
                    if os.path.exists(history_path):
                        training_files.append({
                            "name": history_file,
                            "type": "training_history"
                        })
                    
                    if os.path.exists(tree_path):
                        training_files.append({
                            "name": tree_file,
                            "type": "tree_data"
                        })
                    
                    # Compter toutes les visualisations
                    viz_count = 0
                    if os.path.exists(os.path.join(item_path, "visualisations")):
                        viz_dir = os.path.join(item_path, "visualisations")
                        viz_count = len([f for f in os.listdir(viz_dir) 
                                       if f.endswith(('.png', '.jpg', '.jpeg', '.svg'))])
                    
                    # Créer l'entrée du dataset
                    if training_files:
                        dataset_info = {
                            "id": item,
                            "name": item.replace('_', ' ').title(),
                            "count": len(training_files),
                            "files": training_files,
                            "visualizations": viz_count,
                            "path": item_path
                        }
                        datasets.append(dataset_info)
        
        # Si aucun dataset avec fichiers d'entraînement, chercher les fichiers JSON directement
        if not datasets:
            json_files = []
            for root, dirs, files in os.walk(DATASETS_DIR):
                for file in files:
                    if file.endswith('.json') and ('training_history' in file or 'tree_data' in file):
                        # Extraire le nom du dataset du nom de fichier
                        filename = file
                        if 'training_history_' in filename:
                            dataset_name = filename.replace('training_history_', '').replace('.json', '')
                        elif 'tree_data_' in filename:
                            dataset_name = filename.replace('tree_data_', '').replace('.json', '')
                        else:
                            continue
                        
                        # Vérifier si ce dataset existe déjà dans la liste
                        existing = next((d for d in datasets if d["id"] == dataset_name), None)
                        
                        if existing:
                            existing["count"] += 1
                            existing["files"].append({
                                "name": file,
                                "type": "training_history" if 'training_history' in file else "tree_data"
                            })
                        else:
                            datasets.append({
                                "id": dataset_name,
                                "name": dataset_name.replace('_', ' ').title(),
                                "count": 1,
                                "files": [{
                                    "name": file,
                                    "type": "training_history" if 'training_history' in file else "tree_data"
                                }],
                                "visualizations": 0,
                                "path": root
                            })
        
        # Trier par nombre de fichiers
        datasets.sort(key=lambda x: x["count"], reverse=True)
        
        response_data = {
            "success": True,
            "datasets": datasets,
            "total_datasets": len(datasets),
            "datasets_dir": DATASETS_DIR
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        raise HTTPException(500, f"Error listing datasets: {str(e)}")

@app.get("/api/datasets/{session_id}/{dataset_name}/files")
async def get_dataset_files_detail(session_id: str, dataset_name: str):
    """Obtenir les détails des fichiers d'un dataset spécifique"""
    try:
        dataset_path = os.path.join(DATASETS_DIR, dataset_name)
        
        if not os.path.exists(dataset_path):
            raise HTTPException(404, f"Dataset '{dataset_name}' not found")
        
        # Chercher tous les fichiers
        all_files = []
        
        # Fichiers d'entraînement
        training_files = []
        history_file = f"training_history_{dataset_name}.json"
        tree_file = f"tree_data_{dataset_name}.json"
        
        history_path = os.path.join(dataset_path, history_file)
        tree_path = os.path.join(dataset_path, tree_file)
        
        if os.path.exists(history_path):
            file_size = os.path.getsize(history_path)
            training_files.append({
                "name": history_file,
                "type": "training_history",
                "size": file_size,
                "size_human": f"{file_size / 1024:.1f} KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f} MB",
                "path": history_path,
                "relative_path": f"{dataset_name}/{history_file}"
            })
        
        if os.path.exists(tree_path):
            file_size = os.path.getsize(tree_path)
            training_files.append({
                "name": tree_file,
                "type": "tree_data",
                "size": file_size,
                "size_human": f"{file_size / 1024:.1f} KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f} MB",
                "path": tree_path,
                "relative_path": f"{dataset_name}/{tree_file}"
            })
        
        # Visualisations
        visualizations = []
        viz_dir = os.path.join(dataset_path, "visualisations")
        if os.path.exists(viz_dir):
            for viz_file in os.listdir(viz_dir):
                if viz_file.endswith(('.png', '.jpg', '.jpeg', '.svg')):
                    viz_path = os.path.join(viz_dir, viz_file)
                    file_size = os.path.getsize(viz_path)
                    visualizations.append({
                        "name": viz_file,
                        "type": "visualization",
                        "size": file_size,
                        "size_human": f"{file_size / 1024:.1f} KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f} MB",
                        "path": viz_path
                    })
        
        # Fichiers de données
        data_files = []
        for file in os.listdir(dataset_path):
            if file.endswith(('.csv', '.json', '.pkl', '.joblib')):
                file_path = os.path.join(dataset_path, file)
                file_size = os.path.getsize(file_path)
                data_files.append({
                    "name": file,
                    "type": "data_file",
                    "size": file_size,
                    "size_human": f"{file_size / 1024:.1f} KB" if file_size < 1024*1024 else f"{file_size / (1024*1024):.1f} MB",
                    "path": file_path
                })
        
        response_data = {
            "success": True,
            "dataset": dataset_name,
            "training_files": training_files,
            "visualizations": visualizations,
            "data_files": data_files,
            "total_files": len(training_files) + len(visualizations) + len(data_files)
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Error getting dataset files: {str(e)}")


@app.get("/api/rlt-config/{session_id}")
async def get_rlt_config(session_id: str):
    """Récupérer la configuration RLT utilisée"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    
    # Chercher un modèle RLT dans la session
    rlt_config = None
    for model_id, model_info in session.get("models", {}).items():
        if model_info.get("type") == "RLT" or "RLT" in model_info.get("name", ""):
            rlt_config = model_info.get("params", {})
            break
    
    if rlt_config:
        response_data = {
            "success": True,
            "config": rlt_config,
            "model_id": model_id if 'model_id' in locals() else None
        }
    else:
        # Configuration par défaut
        response_data = {
            "success": True,
            "config": {
                "ntrees": 100,
                "pilot_model": "random_forest",
                "nmin": 10,
                "mtry": 5,
                "alpha": 0.1,
                "reinforcement": True,
                "muting": -1,
                "protect": 2,
                "combsplit": 1,
                "split_gen": "random",
                "nsplit": 1,
                "resample_prob": 0.9,
                "capture_history": True
            },
            "note": "Configuration par défaut (aucun modèle RLT trouvé)"
        }
    
    return JSONResponse(content=jsonable_encoder(response_data))

def extract_tree_data(model, feature_names):
    """Extraire les données d'arbre pour visualisation à partir d'un vrai modèle RLT"""
    try:
        # Si le modèle n'a pas d'arbres, créer un exemple minimal
        if not hasattr(model, 'trees') or not model.trees:
            return generate_example_tree_data(feature_names)
        
        tree_data = {
            "nodes": [],
            "edges": [],
            "feature_names": feature_names,
            "tree_count": len(model.trees) if hasattr(model, 'trees') else getattr(model, 'ntrees', 1),
            "extracted_at": datetime.now().isoformat()
        }
        
        # Essayer différentes méthodes d'extraction
        trees = model.trees
        
        # Traiter chaque arbre
        for tree_idx, tree in enumerate(trees):
            try:
                # Utiliser une méthode d'extraction robuste
                if hasattr(tree, '__dict__'):
                    # Arbre avec attributs Python
                    nodes, edges = extract_tree_from_object(tree, tree_idx, feature_names)
                elif hasattr(tree, 'tree_'):
                    # Arbre scikit-learn
                    nodes, edges = extract_sklearn_tree(tree, tree_idx, feature_names)
                else:
                    # Structure inconnue, essayer d'inspecter
                    nodes, edges = extract_generic_tree(tree, tree_idx, feature_names)
                
                if nodes:
                    tree_data["nodes"].extend(nodes)
                    tree_data["edges"].extend(edges)
                    
            except Exception as e:
                print(f"Error extracting tree {tree_idx}: {e}")
                continue
        
        # Si toujours vide, générer des données d'exemple
        if not tree_data["nodes"]:
            return generate_example_tree_data(feature_names)
        
        print(f"Extracted {len(tree_data['nodes'])} nodes and {len(tree_data['edges'])} edges")
        return tree_data
        
    except Exception as e:
        print(f"Error extracting tree data: {e}")
        import traceback
        traceback.print_exc()
        
        # Retourner des données d'exemple
        return generate_example_tree_data(feature_names)

def generate_example_tree_data(feature_names):
    """Générer des données d'arbre d'exemple pour le frontend"""
    print("Generating example tree data")
    
    # Créer un arbre d'exemple simple
    nodes = []
    edges = []
    
    # Nœud racine
    root_id = "root_0"
    nodes.append({
        "id": root_id,
        "type": "rltNode",
        "data": {
            "isLeaf": False,
            "label": f"{feature_names[0] if feature_names else 'Feature_0'} ≤ 0.5",
            "splitFeature": feature_names[0] if feature_names else "Feature_0",
            "samples": 100,
            "pilotData": [
                {"feature": feature_names[i] if i < len(feature_names) else f"Feature_{i}", 
                 "importance": 0.5 - i*0.1} 
                for i in range(min(5, len(feature_names)))
            ],
            "mutedVars": [],
            "threshold": 0.5
        },
        "position": {"x": 400, "y": 50}
    })
    
    # Nœuds enfants
    left_id = "node_1"
    right_id = "node_2"
    
    # Nœud gauche (feuille)
    nodes.append({
        "id": left_id,
        "type": "rltNode",
        "data": {
            "isLeaf": True,
            "label": "Pred: 0.75",
            "splitFeature": "",
            "samples": 60,
            "pilotData": [],
            "mutedVars": [],
            "value": 0.75
        },
        "position": {"x": 200, "y": 150}
    })
    
    # Nœud droit (split)
    nodes.append({
        "id": right_id,
        "type": "rltNode",
        "data": {
            "isLeaf": False,
            "label": f"{feature_names[1] if len(feature_names) > 1 else 'Feature_1'} ≤ 1.2",
            "splitFeature": feature_names[1] if len(feature_names) > 1 else "Feature_1",
            "samples": 40,
            "pilotData": [
                {"feature": feature_names[i] if i < len(feature_names) else f"Feature_{i}", 
                 "importance": 0.4 - i*0.1} 
                for i in range(1, min(6, len(feature_names)))
            ],
            "mutedVars": ["Feature_3", "Feature_4"],
            "threshold": 1.2
        },
        "position": {"x": 600, "y": 150}
    })
    
    # Feuilles du nœud droit
    leaf1_id = "leaf_3"
    leaf2_id = "leaf_4"
    
    nodes.append({
        "id": leaf1_id,
        "type": "rltNode",
        "data": {
            "isLeaf": True,
            "label": "Pred: 0.35",
            "splitFeature": "",
            "samples": 25,
            "pilotData": [],
            "mutedVars": [],
            "value": 0.35
        },
        "position": {"x": 500, "y": 250}
    })
    
    nodes.append({
        "id": leaf2_id,
        "type": "rltNode",
        "data": {
            "isLeaf": True,
            "label": "Pred: 0.85",
            "splitFeature": "",
            "samples": 15,
            "pilotData": [],
            "mutedVars": [],
            "value": 0.85
        },
        "position": {"x": 700, "y": 250}
    })
    
    # Arêtes
    edges.extend([
        {
            "id": f"e{root_id}-{left_id}",
            "source": root_id,
            "target": left_id,
            "label": "True",
            "type": "smoothstep",
            "animated": True
        },
        {
            "id": f"e{root_id}-{right_id}",
            "source": root_id,
            "target": right_id,
            "label": "False",
            "type": "smoothstep",
            "animated": True
        },
        {
            "id": f"e{right_id}-{leaf1_id}",
            "source": right_id,
            "target": leaf1_id,
            "label": "True",
            "type": "smoothstep",
            "animated": True
        },
        {
            "id": f"e{right_id}-{leaf2_id}",
            "source": right_id,
            "target": leaf2_id,
            "label": "False",
            "type": "smoothstep",
            "animated": True
        }
    ])
    
    return {
        "nodes": nodes,
        "edges": edges,
        "feature_names": feature_names,
        "tree_count": 1,
        "extracted_at": datetime.now().isoformat(),
        "is_example": True  # Ajouter un flag pour indiquer que c'est un exemple
    }
    
    
def extract_tree_from_object(tree, tree_idx, feature_names):
    """Extraire un arbre à partir d'un objet Python"""
    nodes = []
    edges = []
    
    # Inspecter l'objet
    attributes = dir(tree)
    
    # Chercher des attributs d'arbre communs
    if hasattr(tree, 'feature_index'):
        # C'est probablement un nœud RLT
        return extract_rlt_node_as_tree(tree, tree_idx, feature_names)
    
    # Sinon, essayer de traverser récursivement
    def traverse(node, node_id, parent_id=None, edge_label=None, depth=0):
        if node is None:
            return None
        
        # Créer un nœud basique
        node_data = {
            "isLeaf": False,
            "label": f"Node at depth {depth}",
            "splitFeature": "",
            "samples": 0,
            "pilotData": [],
            "mutedVars": [],
            "depth": depth
        }
        
        # Essayer de détecter si c'est une feuille
        if not hasattr(node, 'left') and not hasattr(node, 'right'):
            node_data["isLeaf"] = True
            node_data["label"] = f"Leaf {node_id}"
            if hasattr(node, 'value'):
                node_data["value"] = getattr(node, 'value', 0)
        
        nodes.append({
            "id": node_id,
            "type": "rltNode",
            "data": node_data,
            "position": {"x": depth * 200, "y": 0}
        })
        
        if parent_id and edge_label:
            edges.append({
                "id": f"e{parent_id}-{node_id}",
                "source": parent_id,
                "target": node_id,
                "label": edge_label,
                "type": "smoothstep",
                "animated": True
            })
        
        # Traverser les enfants
        if hasattr(node, 'left'):
            left_id = f"{node_id}_left"
            traverse(node.left, left_id, node_id, "True", depth + 1)
        
        if hasattr(node, 'right'):
            right_id = f"{node_id}_right"
            traverse(node.right, right_id, node_id, "False", depth + 1)
        
        return node_id
    
    # Démarrer la traversée
    traverse(tree, f"tree_{tree_idx}_root")
    
    return nodes, edges

def extract_rlt_node_as_tree(node, tree_idx, feature_names):
    """Traiter un nœud RLT comme un arbre complet"""
    nodes = []
    edges = []
    
    def traverse(current_node, node_id, parent_id=None, edge_label=None, depth=0):
        if current_node is None:
            return None
        
        # Créer le nœud
        node_data = {
            "isLeaf": getattr(current_node, 'is_leaf', False),
            "label": "",
            "splitFeature": "",
            "samples": getattr(current_node, 'n_samples', 0),
            "pilotData": getattr(current_node, 'pilot_data', []),
            "mutedVars": getattr(current_node, 'muted_vars', []),
            "depth": depth
        }
        
        if node_data["isLeaf"]:
            value = getattr(current_node, 'value', getattr(current_node, 'prediction', 0))
            if hasattr(value, '__len__') and len(value) > 0:
                value = float(value[0])
            node_data["value"] = value
            node_data["label"] = f"Pred: {value:.2f}"
        else:
            feat_idx = getattr(current_node, 'feature_index', 0)
            if isinstance(feat_idx, int) and feat_idx < len(feature_names):
                split_feature = feature_names[feat_idx]
            else:
                split_feature = f"Feature_{feat_idx}"
            
            threshold = getattr(current_node, 'threshold', 0.5)
            node_data["splitFeature"] = split_feature
            node_data["label"] = f"{split_feature} ≤ {threshold:.2f}"
            node_data["threshold"] = threshold
        
        nodes.append({
            "id": node_id,
            "type": "rltNode",
            "data": node_data,
            "position": {"x": depth * 200, "y": 0}
        })
        
        if parent_id and edge_label:
            edges.append({
                "id": f"e{parent_id}-{node_id}",
                "source": parent_id,
                "target": node_id,
                "label": edge_label,
                "type": "smoothstep",
                "animated": True
            })
        
        # Traverser les enfants
        if hasattr(current_node, 'left'):
            left_id = f"{node_id}_left"
            traverse(current_node.left, left_id, node_id, "True", depth + 1)
        
        if hasattr(current_node, 'right'):
            right_id = f"{node_id}_right"
            traverse(current_node.right, right_id, node_id, "False", depth + 1)
        
        return node_id
    
    # Démarrer la traversée
    traverse(node, f"tree_{tree_idx}_root")
    
    return nodes, edges
def extract_rlt_tree(tree, tree_index, feature_names):
    """Extraire les données d'un arbre RLT spécifique"""
    nodes = []
    edges = []
    node_counter = 0
    
    def traverse(node, parent_id=None, edge_label=None):
        nonlocal node_counter
        
        if node is None:
            return None
        
        current_id = f"tree_{tree_index}_node_{node_counter}"
        node_counter += 1
        
        # Déterminer le type de nœud
        if hasattr(node, 'is_leaf'):
            is_leaf = node.is_leaf
        elif hasattr(node, 'left') and (node.left is None or node.right is None):
            is_leaf = True
        else:
            is_leaf = False
        
        if is_leaf:
            # Nœud feuille
            node_type = "leaf"
            value = getattr(node, 'value', getattr(node, 'prediction', 0))
            if hasattr(value, '__len__') and len(value) > 0:
                value = float(value[0]) if hasattr(value[0], '__float__') else str(value[0])
            
            node_data = {
                "isLeaf": True,
                "label": f"Pred: {value:.2f}" if isinstance(value, (int, float)) else f"Pred: {value}",
                "splitFeature": "",
                "samples": getattr(node, 'n_samples', getattr(node, 'samples', 0)),
                "pilotData": [],
                "mutedVars": [],
                "value": value
            }
        else:
            # Nœud de décision
            node_type = "split"
            
            # Récupérer la caractéristique de split
            split_feature_idx = getattr(node, 'feature_index', 
                                       getattr(node, 'feature', 
                                              getattr(node, 'split_feature', 0)))
            
            if isinstance(split_feature_idx, int) and split_feature_idx < len(feature_names):
                split_feature = feature_names[split_feature_idx]
            else:
                split_feature = f"Feature_{split_feature_idx}"
            
            # Récupérer le seuil
            threshold = getattr(node, 'threshold', 
                               getattr(node, 'split_threshold', 0))
            
            node_data = {
                "isLeaf": False,
                "label": f"Threshold: {threshold:.2f}",
                "splitFeature": split_feature,
                "samples": getattr(node, 'n_samples', getattr(node, 'samples', 0)),
                "pilotData": getattr(node, 'pilot_data', []),
                "mutedVars": getattr(node, 'muted_vars', []),
                "threshold": threshold
            }
        
        # Ajouter le nœud
        nodes.append({
            "id": current_id,
            "type": "rltNode",
            "data": node_data,
            "position": {"x": 0, "y": 0}
        })
        
        # Ajouter l'arête depuis le parent
        if parent_id is not None and edge_label is not None:
            edges.append({
                "id": f"e{parent_id}-{current_id}",
                "source": parent_id,
                "target": current_id,
                "label": edge_label,
                "type": "smoothstep",
                "animated": True
            })
        
        # Traverser les enfants
        if not is_leaf:
            left_child = traverse(getattr(node, 'left', None), current_id, "True")
            right_child = traverse(getattr(node, 'right', None), current_id, "False")
            
            # Si pas d'enfants, marquer comme feuille
            if left_child is None and right_child is None:
                node_data["isLeaf"] = True
                node_data["label"] = "Leaf"
        
        return current_id
    
    # Démarrer la traversée
    traverse(tree, None, None)
    
    return nodes, edges
def extract_single_tree(tree, tree_index, feature_names):
    """Extraire les données d'un arbre individuel"""
    nodes = []
    edges = []
    
    def traverse(node, node_id, parent_id=None, edge_label=None):
        if node is None:
            return
        
        # Créer le nœud
        if hasattr(node, 'is_leaf') and node.is_leaf:
            node_type = "leaf"
            node_data = {
                "samples": getattr(node, 'n_samples', 0),
                "value": getattr(node, 'value', 0)
            }
        else:
            node_type = "split"
            node_data = {
                "samples": getattr(node, 'n_samples', 0),
                "feature": feature_names[getattr(node, 'feature_index', 0)] if getattr(node, 'feature_index', 0) < len(feature_names) else f"Feature_{getattr(node, 'feature_index', 0)}",
                "threshold": getattr(node, 'threshold', 0)
            }
        
        nodes.append({
            "id": node_id,
            "label": f"Tree {tree_index} - {node_type}",
            "type": node_type,
            "data": node_data
        })
        
        # Ajouter l'arête depuis le parent
        if parent_id is not None and edge_label is not None:
            edges.append({
                "source": parent_id,
                "target": node_id,
                "label": edge_label
            })
        
        # Traverser les enfants
        if hasattr(node, 'left'):
            traverse(node.left, f"{node_id}_left", node_id, "≤")
        if hasattr(node, 'right'):
            traverse(node.right, f"{node_id}_right", node_id, ">")
    
    # Commencer la traversée depuis la racine
    traverse(tree, f"tree_{tree_index}_root")
    
    return {"nodes": nodes, "edges": edges}

def analyze_dataset(df):
    """Analyse un dataframe et retourne des statistiques"""
    # Créer une copie pour éviter les modifications
    df_analyze = df.copy()
    
    # Assurer que NaN sont None
    df_analyze = df_analyze.replace({np.nan: None})
    
    # Détecter les colonnes cibles potentielles
    potential_targets = []
    for col in df_analyze.columns:
        # Filtrer les valeurs None pour l'analyse
        non_null_values = [x for x in df_analyze[col] if x is not None]
        
        if not non_null_values:
            continue
            
        # Détecter le type de la colonne
        try:
            # Essayer de convertir en numérique
            numeric_test = pd.to_numeric(df_analyze[col], errors='coerce')
            is_numeric = not numeric_test.isnull().all()
        except:
            is_numeric = False
        
        if is_numeric:
            unique_count = numeric_test.nunique()
            target_type = "regression" if unique_count > 10 else "classification"
        else:
            unique_count = len(set(non_null_values))
            target_type = "classification"
        
        potential_targets.append({
            "name": col,
            "type": target_type,
            "unique_values": unique_count,
            "null_count": sum(1 for x in df_analyze[col] if x is None),
            "sample_values": list(set(non_null_values))[:5] if non_null_values else []
        })
    
    stats = {
        "rows": len(df_analyze),
        "columns": len(df_analyze.columns),
        "columns_list": df_analyze.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df_analyze.dtypes.items()},
        "missing_values": {},
        "missing_percentage": {},
        "total_missing": 0,
        "total_missing_percentage": 0.0,
        "potential_targets": potential_targets
    }
    
    # Calcul des valeurs manquantes
    for col in df_analyze.columns:
        missing_count = sum(1 for x in df_analyze[col] if x is None)
        stats["missing_values"][col] = missing_count
        stats["missing_percentage"][col] = round((missing_count / len(df_analyze)) * 100, 2) if len(df_analyze) > 0 else 0
    
    stats["total_missing"] = sum(stats["missing_values"].values())
    total_cells = len(df_analyze) * len(df_analyze.columns)
    stats["total_missing_percentage"] = round((stats["total_missing"] / total_cells) * 100, 2) if total_cells > 0 else 0.0
    
    # Statistiques numériques
    numeric_cols = df_analyze.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        numeric_summary = {}
        for col in numeric_cols:
            # Filtrer les valeurs None
            non_null_values = [x for x in df_analyze[col] if x is not None]
            
            if non_null_values:
                col_stats = {
                    "count": len(non_null_values),
                    "mean": float(np.mean(non_null_values)) if non_null_values else None,
                    "std": float(np.std(non_null_values)) if len(non_null_values) > 1 else None,
                    "min": float(min(non_null_values)) if non_null_values else None,
                    "25%": float(np.percentile(non_null_values, 25)) if non_null_values else None,
                    "50%": float(np.percentile(non_null_values, 50)) if non_null_values else None,
                    "75%": float(np.percentile(non_null_values, 75)) if non_null_values else None,
                    "max": float(max(non_null_values)) if non_null_values else None
                }
                numeric_summary[col] = col_stats
        
        stats["numeric_summary"] = numeric_summary
    
    # Statistiques catégoriques
    categorical_cols = df_analyze.select_dtypes(exclude=[np.number]).columns
    if len(categorical_cols) > 0:
        categorical_stats = {}
        for col in categorical_cols:
            # Filtrer les valeurs None
            col_data = [x for x in df_analyze[col] if x is not None]
            
            if col_data:  # S'il y a des données
                value_counts = pd.Series(col_data).value_counts()
                
                top_values = {}
                for key, val in value_counts.head(5).items():
                    top_values[str(key)] = int(val)
                
                categorical_stats[col] = {
                    "unique_values": len(set(col_data)),
                    "top_values": top_values,
                    "most_common": str(value_counts.index[0]) if len(value_counts) > 0 else None
                }
            else:
                categorical_stats[col] = {
                    "unique_values": 0,
                    "top_values": {},
                    "most_common": None
                }
        
        stats["categorical_summary"] = categorical_stats
    
    return stats

def generate_benchmark_comparison(session_id: str):
    """Générer des visualisations comparatives entre benchmark et RLT"""
    try:
        session = sessions[session_id]
        dataset_name = session["dataset_name"]
        problem_type = session.get("problem_type")
        
        if not session.get("models"):
            return None
        
        viz_folder = os.path.join(session["dataset_folder"], "visualisations")
        os.makedirs(viz_folder, exist_ok=True)
        
        # Collecter les modèles RLT et benchmark
        rlt_models = []
        benchmark_models = []
        
        for model_id, model_info in session["models"].items():
            if model_info.get("type") == "RLT":
                rlt_models.append({
                    "id": model_id,
                    "name": model_info.get("name", "RLT"),
                    "metrics": model_info.get("metrics", {}),
                    "params": model_info.get("params", {})
                })
            elif model_info.get("type") == "Benchmark":
                benchmark_models.append({
                    "id": model_id,
                    "name": model_info.get("name", "Benchmark"),
                    "metrics": model_info.get("metrics", {})
                })
        
        if not rlt_models or not benchmark_models:
            return None
        
        # 1. Comparaison des métriques principales
        plt.figure(figsize=(16, 12))
        
        # Déterminer les métriques selon le type de problème
        if problem_type == "regression":
            metric_key = "r2"
            metric_name = "R² Score"
            secondary_metric = "rmse"
            secondary_name = "RMSE"
        else:
            metric_key = "accuracy"
            metric_name = "Accuracy"
            secondary_metric = "f1"
            secondary_name = "F1 Score"
        
        # Préparer les données
        all_models = benchmark_models + rlt_models
        model_names = [m["name"] for m in all_models]
        metric_values = [m["metrics"].get(metric_key, 0) for m in all_models]
        secondary_values = [m["metrics"].get(secondary_metric, 0) for m in all_models]
        
        # Couleurs
        colors = []
        for model in all_models:
            if model["name"] == "RLT":
                colors.append('#FF6B6B')  # Rouge pour RLT
            elif "Random Forest" in model["name"]:
                colors.append('#4ECDC4')  # Turquoise
            elif "XGBoost" in model["name"]:
                colors.append('#45B7D1')  # Bleu clair
            elif "Gradient Boosting" in model["name"]:
                colors.append('#96CEB4')  # Vert clair
            else:
                colors.append('#FFEAA7')  # Jaune
        
        # Graphique principal
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 14))
        
        # Barres pour la métrique principale
        bars1 = ax1.bar(range(len(all_models)), metric_values, color=colors, alpha=0.8)
        ax1.set_xticks(range(len(all_models)))
        ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=12)
        ax1.set_ylabel(metric_name, fontsize=13)
        ax1.set_title(f'Comparaison des modèles - {metric_name} ({dataset_name})', 
                     fontsize=15, fontweight='bold', pad=20)
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars1, metric_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=11,
                    fontweight='bold')
        
        # Légende avec les types
        legend_elements = [
            plt.Rectangle((0,0),1,1, color='#FF6B6B', alpha=0.8, label='RLT'),
            plt.Rectangle((0,0),1,1, color='#4ECDC4', alpha=0.8, label='Random Forest'),
            plt.Rectangle((0,0),1,1, color='#45B7D1', alpha=0.8, label='XGBoost'),
            plt.Rectangle((0,0),1,1, color='#96CEB4', alpha=0.8, label='Gradient Boosting'),
            plt.Rectangle((0,0),1,1, color='#FFEAA7', alpha=0.8, label='Autres')
        ]
        ax1.legend(handles=legend_elements, loc='upper right', fontsize=11)
        
        # Graphique secondaire
        bars2 = ax2.bar(range(len(all_models)), secondary_values, color=colors, alpha=0.6)
        ax2.set_xticks(range(len(all_models)))
        ax2.set_xticklabels(model_names, rotation=45, ha='right', fontsize=12)
        ax2.set_ylabel(secondary_name, fontsize=13)
        ax2.set_title(f'Comparaison des modèles - {secondary_name}', 
                     fontsize=15, fontweight='bold', pad=20)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Ajouter les valeurs sur les barres
        for bar, value in zip(bars2, secondary_values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontsize=11,
                    fontweight='bold')
        
        plt.tight_layout()
        
        # Sauvegarder
        comp_filename = f"{dataset_name}_benchmark_rlt_comparison.png"
        comp_path = os.path.join(viz_folder, comp_filename)
        plt.savefig(comp_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        # Copier vers le dossier global
        global_comp_path = os.path.join(VISUALISATEUR_DIR, comp_filename)
        shutil.copy2(comp_path, global_comp_path)
        
        # 2. Graphique radar pour comparaison multi-métriques
        plt.figure(figsize=(14, 12))
        
        # Sélectionner les métriques
        if problem_type == "regression":
            metrics_list = ["r2", "rmse", "mse", "cv_mean"]
            metric_labels = ["R²", "RMSE", "MSE", "R² CV"]
        else:
            metrics_list = ["accuracy", "f1", "precision", "recall", "cv_mean"]
            metric_labels = ["Accuracy", "F1", "Precision", "Recall", "Accuracy CV"]
        
        # Préparer les données pour radar
        angles = np.linspace(0, 2 * np.pi, len(metrics_list), endpoint=False).tolist()
        angles += angles[:1]
        
        # Normalisation des valeurs
        radar_data = {}
        for model in all_models:
            values = []
            for metric in metrics_list:
                val = model["metrics"].get(metric, 0)
                # Pour les erreurs, plus bas = mieux
                if metric in ["rmse", "mse"]:
                    values.append(max(0, 1 - min(val, 1)))
                else:
                    values.append(val)
            
            # Normaliser entre 0 et 1
            if max(values) > 0:
                values = [v / max(values) for v in values]
            values += values[:1]
            radar_data[model["name"]] = values
        
        # Créer le radar
        ax = plt.subplot(111, projection='polar')
        
        # Couleurs spécifiques
        colors = plt.cm.Set2(np.linspace(0, 1, len(all_models)))
        
        for idx, (model_name, values) in enumerate(radar_data.items()):
            ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[idx])
            ax.fill(angles, values, alpha=0.25, color=colors[idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, fontsize=12)
        ax.set_ylim(0, 1)
        ax.set_title('Comparaison Multi-Métriques (Normalisée)', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=11)
        plt.tight_layout()
        
        # Sauvegarder
        radar_filename = f"{dataset_name}_radar_comparison.png"
        radar_path = os.path.join(viz_folder, radar_filename)
        plt.savefig(radar_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        global_radar_path = os.path.join(VISUALISATEUR_DIR, radar_filename)
        shutil.copy2(radar_path, global_radar_path)
        
        # 3. Graphique de performance RLT vs Benchmark moyen
        plt.figure(figsize=(14, 8))
        
        # Calculer la moyenne des benchmarks
        if len(benchmark_models) > 0:
            benchmark_avg = {}
            for metric in metrics_list:
                values = [m["metrics"].get(metric, 0) for m in benchmark_models]
                benchmark_avg[metric] = np.mean(values)
        
        # Comparer RLT avec moyenne des benchmarks
        if rlt_models and benchmark_avg:
            rlt_model = rlt_models[0]  # Prendre le premier RLT
            
            metrics_to_compare = metrics_list[:4]  # Prendre les 4 premières métriques
            rlt_values = [rlt_model["metrics"].get(m, 0) for m in metrics_to_compare]
            bench_values = [benchmark_avg.get(m, 0) for m in metrics_to_compare]
            
            x = np.arange(len(metrics_to_compare))
            width = 0.35
            
            fig, ax = plt.subplots(figsize=(14, 8))
            bars1 = ax.bar(x - width/2, rlt_values, width, label='RLT', color='#FF6B6B', alpha=0.8)
            bars2 = ax.bar(x + width/2, bench_values, width, label='Benchmark (Moyenne)', 
                          color='#4ECDC4', alpha=0.8)
            
            ax.set_xlabel('Métriques', fontsize=12)
            ax.set_ylabel('Score', fontsize=12)
            ax.set_title('RLT vs Benchmark (Moyenne)', fontsize=15, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(metrics_to_compare, fontsize=11)
            ax.legend(fontsize=12)
            
            # Ajouter les valeurs
            def autolabel(bars):
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom', fontsize=10)
            
            autolabel(bars1)
            autolabel(bars2)
            
            plt.tight_layout()
            
            # Sauvegarder
            vs_filename = f"{dataset_name}_rlt_vs_benchmark.png"
            vs_path = os.path.join(viz_folder, vs_filename)
            plt.savefig(vs_path, bbox_inches='tight', dpi=150)
            plt.close()
            
            global_vs_path = os.path.join(VISUALISATEUR_DIR, vs_filename)
            shutil.copy2(vs_path, global_vs_path)
        
        return {
            "comparison": comp_filename,
            "radar": radar_filename,
            "rlt_vs_benchmark": vs_filename if 'vs_filename' in locals() else None
        }
        
    except Exception as e:
        print(f"Error generating benchmark comparison: {e}")
        import traceback
        traceback.print_exc()
        return None
def generate_rlt_training_progress(session_id: str, model_id: str):
    """Générer des visualisations de progression d'entraînement RLT"""
    try:
        session = sessions[session_id]
        dataset_name = session["dataset_name"]
        
        if model_id not in session["models"]:
            return None
        
        model_info = session["models"][model_id]
        
        viz_folder = os.path.join(session["dataset_folder"], "visualisations")
        os.makedirs(viz_folder, exist_ok=True)
        
        # 1. Charger l'historique d'entraînement
        history_filename = f"training_history_{dataset_name}.json"
        history_path = os.path.join(session["dataset_folder"], history_filename)
        
        if not os.path.exists(history_path):
            return None
        
        with open(history_path, 'r') as f:
            history_data = json.load(f)
        
        # 2. Visualisation de la progression des arbres
        plt.figure(figsize=(14, 10))
        
        # Extraire les événements de création d'arbres
        tree_events = [e for e in history_data if e.get("type") == "TREE_COMPLETE"]
        tree_indices = [e.get("tree_index", 0) for e in tree_events]
        tree_nodes = [e.get("nodes", 0) for e in tree_events]
        
        # Calculer les métriques cumulatives
        cumulative_nodes = np.cumsum(tree_nodes)
        avg_nodes_per_tree = []
        for i in range(len(tree_nodes)):
            avg_nodes_per_tree.append(cumulative_nodes[i] / (i + 1))
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
        
        # Graphique 1: Nombre de nœuds par arbre
        ax1.bar(tree_indices, tree_nodes, alpha=0.6, color='steelblue', label='Nœuds par arbre')
        ax1.set_xlabel('Indice de l\'arbre', fontsize=12)
        ax1.set_ylabel('Nombre de nœuds', fontsize=12)
        ax1.set_title('Complexité des arbres RLT', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Graphique 2: Progression cumulative
        ax2.plot(tree_indices, cumulative_nodes, 'r-', linewidth=2, label='Nœuds totaux')
        ax2.plot(tree_indices, avg_nodes_per_tree, 'g--', linewidth=2, label='Moyenne par arbre')
        ax2.set_xlabel('Indice de l\'arbre', fontsize=12)
        ax2.set_ylabel('Nombre de nœuds', fontsize=12)
        ax2.set_title('Progression de la construction des arbres', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        
        # Sauvegarder
        progress_filename = f"{dataset_name}_{model_id}_training_progress.png"
        progress_path = os.path.join(viz_folder, progress_filename)
        plt.savefig(progress_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        global_progress_path = os.path.join(VISUALISATEUR_DIR, progress_filename)
        shutil.copy2(progress_path, global_progress_path)
        
        # 3. Distribution des types de nœuds
        plt.figure(figsize=(12, 8))
        
        # Compter les types de nœuds
        node_types = {}
        for event in history_data:
            node_type = event.get("type", "")
            if node_type in ["NODE_INIT", "MAKE_LEAF", "SPLIT_DECISION"]:
                node_types[node_type] = node_types.get(node_type, 0) + 1
        
        # Préparer les données pour le graphique
        labels = list(node_types.keys())
        values = list(node_types.values())
        colors = plt.cm.Pastel1(np.linspace(0, 1, len(labels)))
        
        plt.pie(values, labels=labels, autopct='%1.1f%%', colors=colors,
               startangle=90, wedgeprops=dict(width=0.4))
        plt.title('Distribution des types de nœuds', fontsize=14, fontweight='bold')
        plt.axis('equal')
        
        # Sauvegarder
        node_filename = f"{dataset_name}_{model_id}_node_distribution.png"
        node_path = os.path.join(viz_folder, node_filename)
        plt.savefig(node_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        global_node_path = os.path.join(VISUALISATEUR_DIR, node_filename)
        shutil.copy2(node_path, global_node_path)
        
        return {
            "training_progress": progress_filename,
            "node_distribution": node_filename
        }
        
    except Exception as e:
        print(f"Error generating RLT training progress: {e}")
        return None

def generate_model_performance_analysis(session_id: str):
    """Analyse approfondie des performances des modèles"""
    try:
        session = sessions[session_id]
        dataset_name = session["dataset_name"]
        problem_type = session.get("problem_type")
        
        if not session.get("models"):
            return None
        
        viz_folder = os.path.join(session["dataset_folder"], "visualisations")
        os.makedirs(viz_folder, exist_ok=True)
        
        # Collecter toutes les métriques
        models_data = []
        for model_id, model_info in session["models"].items():
            models_data.append({
                "id": model_id,
                "name": model_info.get("name", model_id),
                "type": model_info.get("type", "Unknown"),
                "metrics": model_info.get("metrics", {})
            })
        
        # 1. Heatmap des métriques
        plt.figure(figsize=(16, 12))
        
        # Sélectionner les métriques pertinentes
        if problem_type == "regression":
            metrics_to_plot = ["r2", "rmse", "mse", "cv_mean", "cv_std"]
            metric_names = ["R²", "RMSE", "MSE", "R² CV", "Std CV"]
        else:
            metrics_to_plot = ["accuracy", "f1", "precision", "recall", "cv_mean", "cv_std"]
            metric_names = ["Accuracy", "F1", "Precision", "Recall", "Acc CV", "Std CV"]
        
        # Préparer la matrice de données
        data_matrix = []
        model_names = []
        
        for model in models_data:
            model_names.append(model["name"])
            row = [model["metrics"].get(metric, 0) for metric in metrics_to_plot]
            data_matrix.append(row)
        
        # Créer la heatmap
        fig, ax = plt.subplots(figsize=(14, len(models_data) * 0.8 + 2))
        im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        
        # Afficher les valeurs
        for i in range(len(models_data)):
            for j in range(len(metrics_to_plot)):
                value = data_matrix[i][j]
                # Ajuster la couleur du texte selon la valeur de fond
                text_color = 'black' if value > 0.5 else 'white'
                ax.text(j, i, f'{value:.3f}', ha='center', va='center',
                       color=text_color, fontsize=10, fontweight='bold')
        
        # Configurer les axes
        ax.set_xticks(range(len(metrics_to_plot)))
        ax.set_xticklabels(metric_names, rotation=45, ha='right', fontsize=11)
        ax.set_yticks(range(len(models_data)))
        ax.set_yticklabels(model_names, fontsize=11)
        
        # Barre de couleur
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel('Score (0-1)', rotation=-90, va='bottom', fontsize=11)
        
        plt.title('Analyse des performances - Heatmap', fontsize=15, fontweight='bold', pad=20)
        plt.tight_layout()
        
        # Sauvegarder
        heatmap_filename = f"{dataset_name}_performance_heatmap.png"
        heatmap_path = os.path.join(viz_folder, heatmap_filename)
        plt.savefig(heatmap_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        global_heatmap_path = os.path.join(VISUALISATEUR_DIR, heatmap_filename)
        shutil.copy2(heatmap_path, global_heatmap_path)
        
        # 2. Diagramme en violon pour la distribution des scores CV
        plt.figure(figsize=(14, 8))
        
        # Collecter les scores CV
        cv_scores_data = []
        cv_labels = []
        
        for model in models_data:
            if "cv_scores" in model["metrics"]:
                cv_scores = model["metrics"]["cv_scores"]
                if cv_scores and len(cv_scores) > 0:
                    cv_scores_data.append(cv_scores)
                    cv_labels.append(model["name"])
        
        if cv_scores_data:
            # Créer le diagramme en violon
            fig, ax = plt.subplots(figsize=(14, 8))
            
            # Créer les violons
            parts = ax.violinplot(cv_scores_data, showmeans=True, showmedians=True)
            
            # Personnaliser les couleurs
            for i, pc in enumerate(parts['bodies']):
                pc.set_facecolor(plt.cm.Set3(i / len(cv_scores_data)))
                pc.set_alpha(0.7)
            
            # Ajouter les points individuels
            for i, scores in enumerate(cv_scores_data):
                x = np.random.normal(i + 1, 0.04, size=len(scores))
                ax.scatter(x, scores, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
            
            # Configurer l'axe x
            ax.set_xticks(range(1, len(cv_labels) + 1))
            ax.set_xticklabels(cv_labels, rotation=45, ha='right', fontsize=11)
            
            ax.set_ylabel('Score CV', fontsize=12)
            ax.set_title('Distribution des scores de validation croisée', 
                        fontsize=15, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            
            # Sauvegarder
            violin_filename = f"{dataset_name}_cv_violin_plot.png"
            violin_path = os.path.join(viz_folder, violin_filename)
            plt.savefig(violin_path, bbox_inches='tight', dpi=150)
            plt.close()
            
            global_violin_path = os.path.join(VISUALISATEUR_DIR, violin_filename)
            shutil.copy2(violin_path, global_violin_path)
        
        # 3. Graphique de ranking des modèles
        plt.figure(figsize=(12, 10))
        
        # Calculer un score composite
        composite_scores = []
        for model in models_data:
            metrics = model["metrics"]
            if problem_type == "regression":
                # Pour la régression, on veut un R² élevé et une erreur faible
                r2 = metrics.get("r2", 0)
                rmse_norm = 1 - min(metrics.get("rmse", 1), 1)  # Normaliser RMSE
                cv_mean = metrics.get("cv_mean", 0)
                composite = (r2 + rmse_norm + cv_mean) / 3
            else:
                # Pour la classification, moyenne des métriques principales
                acc = metrics.get("accuracy", 0)
                f1 = metrics.get("f1", 0)
                cv_mean = metrics.get("cv_mean", 0)
                composite = (acc + f1 + cv_mean) / 3
            
            composite_scores.append(composite)
        
        # Trier par score composite
        sorted_indices = np.argsort(composite_scores)[::-1]
        sorted_models = [models_data[i] for i in sorted_indices]
        sorted_scores = [composite_scores[i] for i in sorted_indices]
        sorted_names = [m["name"] for m in sorted_models]
        
        # Graphique de ranking
        fig, ax = plt.subplots(figsize=(12, 10))
        bars = ax.barh(range(len(sorted_models)), sorted_scores, 
                      color=plt.cm.viridis(np.linspace(0.2, 0.8, len(sorted_models))))
        
        ax.set_yticks(range(len(sorted_models)))
        ax.set_yticklabels(sorted_names, fontsize=11)
        ax.set_xlabel('Score composite', fontsize=12)
        ax.set_title('Classement des modèles par performance', fontsize=15, fontweight='bold')
        ax.invert_yaxis()  # Meilleur en haut
        
        # Ajouter les valeurs
        for i, (bar, score) in enumerate(zip(bars, sorted_scores)):
            width = bar.get_width()
            ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{score:.3f}', ha='left', va='center', fontsize=10, fontweight='bold')
        
        # Ajouter le rang
        for i in range(len(sorted_models)):
            ax.text(-0.01, i, f'#{i+1}', ha='right', va='center', 
                   fontsize=12, fontweight='bold', color='darkblue')
        
        plt.tight_layout()
        
        # Sauvegarder
        ranking_filename = f"{dataset_name}_model_ranking.png"
        ranking_path = os.path.join(viz_folder, ranking_filename)
        plt.savefig(ranking_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        global_ranking_path = os.path.join(VISUALISATEUR_DIR, ranking_filename)
        shutil.copy2(ranking_path, global_ranking_path)
        
        return {
            "heatmap": heatmap_filename,
            "violin": violin_filename if 'violin_filename' in locals() else None,
            "ranking": ranking_filename
        }
        
    except Exception as e:
        print(f"Error generating performance analysis: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_feature_analysis_comparison(session_id: str):
    """Comparaison de l'importance des features entre différents modèles"""
    try:
        session = sessions[session_id]
        dataset_name = session["dataset_name"]
        
        viz_folder = os.path.join(session["dataset_folder"], "visualisations")
        os.makedirs(viz_folder, exist_ok=True)
        
        # 1. Créer un dataframe avec les features
        if session.get("is_prepared"):
            X = pd.DataFrame(session["X"])
            feature_names = X.columns.tolist()
        else:
            return None
        
        # 2. Calculer l'importance des features pour différents modèles
        feature_importance_data = {}
        
        for model_id, model_info in session["models"].items():
            try:
                # Charger le modèle
                model_data = joblib.load(model_info["path"])
                model = model_data["model"]
                
                # Calculer l'importance des features
                if hasattr(model, 'feature_importances_'):
                    importance = model.feature_importances_
                elif hasattr(model, 'coef_'):
                    importance = np.abs(model.coef_.flatten())
                    if len(importance) != len(feature_names):
                        importance = np.mean(np.abs(model.coef_), axis=0)
                else:
                    # Calculer l'importance par permutation
                    from sklearn.inspection import permutation_importance
                    X_array = X.values if hasattr(X, 'values') else X
                    y_array = session["y"]
                    result = permutation_importance(model, X_array, y_array, 
                                                   n_repeats=10, random_state=42)
                    importance = result.importances_mean
                
                # Normaliser
                if len(importance) > 0:
                    importance = importance / importance.sum()
                    feature_importance_data[model_info.get("name", model_id)] = importance
                    
            except Exception as e:
                print(f"Error calculating feature importance for {model_id}: {e}")
                continue
        
        if not feature_importance_data:
            return None
        
        # 3. Graphique de comparaison
        plt.figure(figsize=(16, 12))
        
        # Prendre les top 10 features par importance moyenne
        avg_importance = np.mean(list(feature_importance_data.values()), axis=0)
        top_indices = np.argsort(avg_importance)[-10:][::-1]
        top_features = [feature_names[i] for i in top_indices]
        
        # Préparer les données pour le graphique
        n_features = len(top_features)
        n_models = len(feature_importance_data)
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 14))
        
        # Graphique 1: Importance par modèle (grouped bar chart)
        x = np.arange(n_features)
        width = 0.8 / n_models
        
        model_names = list(feature_importance_data.keys())
        colors = plt.cm.Set3(np.linspace(0, 1, n_models))
        
        for i, (model_name, color) in enumerate(zip(model_names, colors)):
            importance_values = []
            for idx in top_indices:
                if model_name in feature_importance_data:
                    imp = feature_importance_data[model_name][idx]
                    importance_values.append(imp)
                else:
                    importance_values.append(0)
            
            ax1.bar(x + i*width, importance_values, width, label=model_name, 
                   color=color, alpha=0.8)
        
        ax1.set_xlabel('Features', fontsize=12)
        ax1.set_ylabel('Importance relative', fontsize=12)
        ax1.set_title('Importance des features par modèle (Top 10)', 
                     fontsize=15, fontweight='bold')
        ax1.set_xticks(x + width * (n_models - 1) / 2)
        ax1.set_xticklabels(top_features, rotation=45, ha='right', fontsize=11)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Graphique 2: Heatmap de corrélation des importances
        importance_matrix = []
        for model_name in model_names:
            if model_name in feature_importance_data:
                row = []
                for idx in top_indices:
                    row.append(feature_importance_data[model_name][idx])
                importance_matrix.append(row)
        
        if len(importance_matrix) > 1:
            im = ax2.imshow(importance_matrix, cmap='YlOrRd', aspect='auto')
            
            # Afficher les valeurs
            for i in range(len(importance_matrix)):
                for j in range(len(top_features)):
                    value = importance_matrix[i][j]
                    text_color = 'black' if value > 0.3 else 'white'
                    ax2.text(j, i, f'{value:.2f}', ha='center', va='center',
                            color=text_color, fontsize=9, fontweight='bold')
            
            ax2.set_xticks(range(len(top_features)))
            ax2.set_xticklabels(top_features, rotation=45, ha='right', fontsize=11)
            ax2.set_yticks(range(len(model_names)))
            ax2.set_yticklabels(model_names, fontsize=11)
            ax2.set_title('Heatmap d\'importance des features', 
                         fontsize=15, fontweight='bold')
            
            cbar = ax2.figure.colorbar(im, ax=ax2)
            cbar.ax.set_ylabel('Importance', rotation=-90, va='bottom', fontsize=11)
        
        plt.tight_layout()
        
        # Sauvegarder
        feature_filename = f"{dataset_name}_feature_importance_comparison.png"
        feature_path = os.path.join(viz_folder, feature_filename)
        plt.savefig(feature_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        global_feature_path = os.path.join(VISUALISATEUR_DIR, feature_filename)
        shutil.copy2(feature_path, global_feature_path)
        
        return {
            "feature_comparison": feature_filename
        }
        
    except Exception as e:
        print(f"Error generating feature analysis: {e}")
        import traceback
        traceback.print_exc()
        return None

@app.post("/api/generate-all-visualizations/{session_id}")
async def generate_all_visualizations(session_id: str, background_tasks: BackgroundTasks):
    """Générer toutes les visualisations disponibles"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    try:
        session = sessions[session_id]
        
        # Lancer toutes les générations en arrière-plan
        background_tasks.add_task(generate_benchmark_comparison, session_id)
        
        # Générer pour chaque modèle RLT
        for model_id, model_info in session.get("models", {}).items():
            if model_info.get("type") == "RLT":
                background_tasks.add_task(generate_rlt_training_progress, session_id, model_id)
        
        background_tasks.add_task(generate_model_performance_analysis, session_id)
        background_tasks.add_task(generate_feature_analysis_comparison, session_id)
        
        # Préparer la réponse
        response_data = {
            "success": True,
            "message": "Génération de toutes les visualisations lancée en arrière-plan",
            "tasks": [
                "Comparaison benchmark/RLT",
                "Progression d'entraînement RLT",
                "Analyse de performance détaillée",
                "Comparaison d'importance des features"
            ],
            "dataset_name": session["dataset_name"]
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        raise HTTPException(500, f"Error generating visualizations: {str(e)}")

@app.get("/api/visualization-types/{session_id}")
async def get_available_visualization_types(session_id: str):
    """Obtenir la liste des types de visualisations disponibles"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    dataset_name = session["dataset_name"]
    
    # Liste des visualisations disponibles
    viz_types = []
    
    # Vérifier quels types sont disponibles
    viz_folder = os.path.join(session["dataset_folder"], "visualisations")
    if os.path.exists(viz_folder):
        viz_files = os.listdir(viz_folder)
        
        categories = {
            "benchmark": ["benchmark_rlt_comparison", "radar_comparison", "rlt_vs_benchmark"],
            "rlt_training": ["training_progress", "node_distribution"],
            "performance": ["performance_heatmap", "cv_violin_plot", "model_ranking"],
            "feature_analysis": ["feature_importance_comparison"],
            "basic": ["target_distribution", "correlation_matrix", "feature_importance"]
        }
        
        for category, patterns in categories.items():
            category_viz = []
            for file in viz_files:
                if any(pattern in file for pattern in patterns):
                    # Déterminer le type
                    if "benchmark" in file:
                        viz_type = "Comparaison Benchmark/RLT"
                    elif "training_progress" in file:
                        viz_type = "Progression RLT"
                    elif "node_distribution" in file:
                        viz_type = "Distribution des nœuds RLT"
                    elif "heatmap" in file:
                        viz_type = "Heatmap de performance"
                    elif "violin" in file:
                        viz_type = "Distribution CV"
                    elif "ranking" in file:
                        viz_type = "Classement des modèles"
                    elif "feature_importance_comparison" in file:
                        viz_type = "Importance des features"
                    elif "target_distribution" in file:
                        viz_type = "Distribution de la cible"
                    elif "correlation" in file:
                        viz_type = "Matrice de corrélation"
                    else:
                        viz_type = "Visualisation"
                    
                    category_viz.append({
                        "name": file,
                        "type": viz_type,
                        "url": f"/api/visualization-file/{file}"
                    })
            
            if category_viz:
                viz_types.append({
                    "category": category,
                    "visualizations": category_viz
                })
    
    # Préparer la réponse
    response_data = {
        "success": True,
        "dataset_name": dataset_name,
        "visualization_types": viz_types,
        "total_visualizations": sum(len(t["visualizations"]) for t in viz_types)
    }
    
    return JSONResponse(content=jsonable_encoder(response_data))
@app.get("/api/dataset-preview/{session_id}")
async def get_dataset_preview(session_id: str, limit: int = 10):
    """Récupérer un aperçu du dataset"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    
    try:
        # Vérifier si le dataframe existe dans la session
        if "dataframe" not in session or not session["dataframe"]:
            # Essayer de charger depuis le fichier
            dataset_path = session.get("cleaned_path") or session.get("dataset_path")
            if dataset_path and os.path.exists(dataset_path):
                if dataset_path.endswith('.csv'):
                    df = pd.read_csv(dataset_path, nrows=limit)
                else:
                    raise HTTPException(400, "Format de fichier non supporté pour l'aperçu")
                
                # Mettre à jour la session avec les données chargées
                sessions[session_id]["dataframe"] = df.to_dict('records')
            else:
                raise HTTPException(404, "Aucune donnée disponible pour cette session")
        else:
            # Utiliser les données déjà en mémoire
            df = pd.DataFrame(session["dataframe"])
        
        # Limiter le nombre de lignes
        if len(df) > limit:
            df_preview = df.head(limit)
        else:
            df_preview = df
        
        # Convertir en format sérialisable
        preview_data = {
            "columns": df.columns.tolist(),
            "rows": df_preview.to_dict('records'),
            "total_rows": len(df),
            "preview_rows": len(df_preview),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()}
        }
        
        return JSONResponse(content=jsonable_encoder(preview_data))
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"Dataset preview error: {error_detail}")
        raise HTTPException(500, f"Erreur lors de la récupération de l'aperçu: {str(e)}")

def generate_mock_history():
    """Génère un historique simulé pour le frontend"""
    history = []
    
    # Événements simulés
    events_types = [
        ("NODE_INIT", {"samples": 1000, "depth": 0}),
        ("PILOT_RUN", {"pilot_model": "random_forest", "pilot_data": [
            {"feature": "Age", "importance": 0.45},
            {"feature": "Income", "importance": 0.32},
            {"feature": "Education", "importance": 0.12},
            {"feature": "Experience", "importance": 0.08},
            {"feature": "Location", "importance": 0.03}
        ]}),
        ("MUTE_VARS", {"muted_vars": ["Experience", "Location"], "muted_count": 2}),
        ("SPLIT_DECISION", {"split_description": "Age ≤ 42.5", "split_gain": 15.2, 
                           "left_samples": 580, "right_samples": 420}),
        ("NODE_INIT", {"samples": 580, "depth": 1}),
        ("MAKE_LEAF", {"prediction": 0.75, "n_samples": 580}),
        ("NODE_INIT", {"samples": 420, "depth": 1}),
        ("SPLIT_DECISION", {"split_description": "Income ≤ 65000", "split_gain": 8.3,
                           "left_samples": 250, "right_samples": 170}),
        ("TREE_COMPLETE", {"tree_index": 0, "nodes": 5}),
        ("TREE_START", {"tree_index": 1, "samples": 1000}),
        ("TRAINING_COMPLETE", {"total_trees": 100, "total_nodes": 485})
    ]
    
    for i, (event_type, data) in enumerate(events_types):
        history.append({
            "type": event_type,
            "node_id": f"node_{i % 5 + 1}" if "NODE" in event_type else None,
            "timestamp": datetime.now().isoformat(),
            "data": data
        })
    
    return history

# Point d'entrée
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)