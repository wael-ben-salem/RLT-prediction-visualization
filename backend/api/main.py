from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from typing import Dict, Any, List, Optional
from decimal import Decimal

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

# Dossiers
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
MODELS_DIR = os.path.join(BASE_DIR, "data", "models")
VISUALIZATIONS_DIR = os.path.join(BASE_DIR, "data", "visualizations")

for dir_path in [UPLOAD_DIR, MODELS_DIR, VISUALIZATIONS_DIR]:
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



@app.post("/api/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload et analyse d'un dataset"""
    try:
        # Vérifier le type de fichier
        allowed_extensions = ['.csv', '.xlsx', '.xls', '.json', '.parquet']
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(400, f"Format non supporté. Utilisez: {', '.join(allowed_extensions)}")
        
        # Sauvegarder fichier
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_filename = file.filename.replace(" ", "_")
        filename = f"{timestamp}_{safe_filename}"
        filepath = os.path.join(UPLOAD_DIR, filename)
        
        # Lire contenu
        content = await file.read()
        
        # Écrire fichier
        with open(filepath, "wb") as f:
            f.write(content)
        
        # Charger dataframe selon format
        if file_ext == '.csv':
            df = pd.read_csv(filepath, sep=None, engine="python")
        elif file_ext in ['.xlsx', '.xls']:
            df = pd.read_excel(filepath)
        elif file_ext == '.json':
            df = pd.read_json(filepath)
        elif file_ext == '.parquet':
            df = pd.read_parquet(filepath)
        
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
        session_id = f"session_{timestamp}"
        sessions[session_id] = {
            "dataset_path": filepath,
            "dataset_name": file.filename,
            "dataframe": df.to_dict('records'),
            "columns": df.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "metadata": stats,
            "target": None,
            "problem_type": None,
            "is_prepared": False,
            "models": {},
            "created_at": datetime.now().isoformat()
        }
        
        # Préparer la réponse
        response_data = {
            "success": True,
            "session_id": session_id,
            "filename": file.filename,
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
            
            # Mettre à jour la session
            sessions[session_id].update({
                "X": X.to_dict('records'),
                "X_columns": X.columns.tolist(),
                "y": y.tolist(),
                "target": config.target_column,
                "problem_type": problem_type,
                "is_prepared": True,
                "preparation_config": config.dict(),
                "prepared_at": datetime.now().isoformat()
            })
            
            # Préparer la réponse
            response_data = {
                "success": True,
                "message": "Données préparées avec succès",
                "problem_type": problem_type,
                "features_count": len(X.columns),
                "samples_count": len(X)
            }
            
            return JSONResponse(content=jsonable_encoder(response_data))
        else:
            raise HTTPException(400, "Colonne cible non trouvée dans le dataset")
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"Preparation error: {error_detail}")
        raise HTTPException(500, f"Erreur lors de la préparation: {str(e)}")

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
        
        # Convertir config en dict
        rlt_params = config.dict()
        rlt_params["model"] = problem_type
        rlt_params["capture_history"] = True  # Toujours capturer l'historique
        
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
        
        # Sauvegarder le modèle
        model_id = f"rlt_{datetime.now().strftime('%H%M%S')}"
        model_filename = f"{session_id}_{model_id}.pkl"
        model_path = os.path.join(MODELS_DIR, model_filename)
        
        # Sauvegarder avec l'historique
        model_data = {
            "model": rlt,
            "params": rlt_params,
            "metrics": metrics,
            "feature_names": X.columns.tolist(),
            "history": rlt.get_history() if hasattr(rlt, 'get_history') else None
        }
        
        joblib.dump(model_data, model_path)
        
        # Mettre à jour la session
        sessions[session_id]["models"][model_id] = {
            "type": "RLT",
            "name": "RLT",
            "params": rlt_params,
            "metrics": metrics,
            "path": model_path,
            "created_at": datetime.now().isoformat()
        }
        
        # Sauvegarder l'historique séparément pour le frontend
        history_data = rlt.get_history()
        if history_data:
            history_filename = f"{session_id}_{model_id}_history.json"
            history_path = os.path.join(MODELS_DIR, history_filename)
            
            # Convertir l'historique en JSON sérialisable
            try:
                with open(history_path, 'w') as f:
                    json.dump(history_data, f, indent=2, default=str)
                
                sessions[session_id]["models"][model_id]["history_path"] = history_path
            except Exception as e:
                print(f"Error saving history: {e}")
                history_data = None
        
        # Préparer la réponse
        response_data = {
            "success": True,
            "model_id": model_id,
            "model_type": "RLT",
            "metrics": metrics,
            "params": rlt_params,
            "has_history": history_data is not None
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"RLT training error: {error_detail}")
        raise HTTPException(500, f"Erreur lors de l'entraînement RLT: {str(e)}")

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
                model_filename = f"{session_id}_{model_id}.pkl"
                model_path = os.path.join(MODELS_DIR, model_filename)
                
                model_data = {
                    "model": model,
                    "params": {},
                    "metrics": metrics,
                    "feature_names": X.columns.tolist()
                }
                
                joblib.dump(model_data, model_path)
                
                # Mettre à jour session
                sessions[session_id]["models"][model_id] = {
                    "type": "Benchmark",
                    "name": model_name,
                    "params": {},
                    "metrics": metrics,
                    "path": model_path,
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
            "total_trained": len([r for r in results if r["status"] == "success"])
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
            "created_at": model_info.get("created_at")
        })
    
    # Préparer la réponse
    response_data = {
        "session_id": session_id,
        "total_models": len(models_list),
        "models": models_list
    }
    
    return JSONResponse(content=jsonable_encoder(response_data))


@app.get("/api/model-history/{session_id}/{model_id}")
async def get_model_history(session_id: str, model_id: str):
    """Récupérer l'historique d'entraînement d'un modèle RLT"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    if model_id not in sessions[session_id]["models"]:
        raise HTTPException(404, "Modèle non trouvé")
    
    model_info = sessions[session_id]["models"][model_id]
    
    # Charger depuis le fichier d'historique
    if "history_path" in model_info and os.path.exists(model_info["history_path"]):
        try:
            with open(model_info["history_path"], 'r') as f:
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
                "total_events": len(formatted_history)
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
    
    
@app.get("/api/visualizations/{session_id}")
async def get_visualizations(session_id: str):
    """Générer des visualisations pour le dataset"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    
    try:
        # Charger les données
        if session.get("is_prepared"):
            df = pd.DataFrame(session["X"])
            df[session["target"]] = session["y"]
        else:
            df = pd.DataFrame(session["dataframe"])
        
        visualizations = {}
        
        # 1. Distribution de la cible
        if session.get("target"):
            plt.figure(figsize=(10, 6))
            target_col = session["target"]
            
            if session["problem_type"] == "regression":
                sns.histplot(df[target_col], kde=True, color='skyblue')
                plt.title(f"Distribution de {target_col}")
                plt.xlabel(target_col)
                plt.ylabel("Fréquence")
            else:
                value_counts = df[target_col].value_counts()
                plt.bar(value_counts.index.astype(str), value_counts.values, color='lightcoral')
                plt.title(f"Distribution des classes - {target_col}")
                plt.xlabel("Classe")
                plt.ylabel("Nombre d'échantillons")
                plt.xticks(rotation=45)
            
            # Sauvegarder en base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
            plt.close()
            img_buffer.seek(0)
            
            import base64
            visualizations["target_distribution"] = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
        
        # 2. Matrice de corrélation (pour régression)
        if session.get("problem_type") == "regression" and len(df.select_dtypes(include=[np.number]).columns) > 1:
            plt.figure(figsize=(12, 10))
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            # Limiter à 15 colonnes pour éviter les visuels trop grands
            if len(numeric_cols) > 15:
                numeric_cols = numeric_cols[:15]
            
            corr_matrix = df[numeric_cols].corr()
            sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                       center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
            plt.title("Matrice de corrélation")
            plt.tight_layout()
            
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
            plt.close()
            img_buffer.seek(0)
            
            import base64
            visualizations["correlation_matrix"] = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
        
        # 3. Feature importance (si modèle RLT entraîné)
        for model_id, model_info in session["models"].items():
            if model_info["type"] == "RLT":
                try:
                    # Charger le modèle
                    model_data = joblib.load(model_info["path"])
                    model = model_data["model"]
                    
                    # Calculer feature importance (simplifié)
                    feature_names = model_data.get("feature_names", [f"Feature_{i}" for i in range(len(df.columns))])
                    
                    # Pour RLT, on pourrait calculer une importance basée sur les splits
                    # Pour l'instant, on génère un graphique placeholder
                    plt.figure(figsize=(12, 8))
                    
                    # Importance simulée (à remplacer par calcul réel)
                    n_features = len(feature_names)
                    fake_importance = np.random.rand(n_features)
                    fake_importance = fake_importance / fake_importance.sum()
                    
                    indices = np.argsort(fake_importance)[-20:]  # Top 20
                    
                    plt.barh(range(len(indices)), fake_importance[indices])
                    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
                    plt.xlabel("Importance")
                    plt.title(f"Feature Importance - {model_id}")
                    plt.tight_layout()
                    
                    img_buffer = io.BytesIO()
                    plt.savefig(img_buffer, format='png', bbox_inches='tight', dpi=100)
                    plt.close()
                    img_buffer.seek(0)
                    
                    import base64
                    visualizations[f"feature_importance_{model_id}"] = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
                    
                    break  # Juste le premier modèle RLT
                    
                except Exception as e:
                    print(f"Error generating feature importance: {e}")
        
        # Préparer la réponse
        response_data = {
            "success": True,
            "visualizations": visualizations,
            "count": len(visualizations)
        }
        
        return JSONResponse(content=jsonable_encoder(response_data))
        
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"Visualization error: {error_detail}")
        raise HTTPException(500, f"Erreur lors de la génération des visualisations: {str(e)}")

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
        "dataframe_length": len(session["dataframe"]) if session["dataframe"] else 0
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
        "dataset_preview": session.get("dataframe", [])[:10] if session.get("dataframe") else []
    }
    
    return JSONResponse(content=jsonable_encoder(info))
@app.get("/api/dataset-preview/{session_id}")
async def get_dataset_preview(session_id: str, limit: int = 10):
    """Obtenir un aperçu du dataset"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    session = sessions[session_id]
    
    if "dataframe" not in session or not session["dataframe"]:
        raise HTTPException(404, "Dataset non chargé")
    
    df = pd.DataFrame(session["dataframe"])
    
    # Sélectionner les premières lignes
    preview = df.head(limit)
    
    # Convertir en format sérialisable
    preview_data = preview.to_dict('records')
    
    # Informations supplémentaires
    preview_info = {
        "rows": len(preview),
        "columns": preview.columns.tolist(),
        "data": preview_data,
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "column_types": {col: str(dtype) for col, dtype in df.dtypes.items()}
    }
    
    return JSONResponse(content=jsonable_encoder(preview_info))
@app.delete("/api/session/{session_id}")
async def delete_session(session_id: str):
    """Supprimer une session"""
    if session_id not in sessions:
        raise HTTPException(404, "Session non trouvée")
    
    # Supprimer les fichiers associés
    session = sessions[session_id]
    
    # Fichier dataset
    if "dataset_path" in session and os.path.exists(session["dataset_path"]):
        os.remove(session["dataset_path"])
    
    # Fichiers modèles
    for model_id, model_info in session["models"].items():
        if "path" in model_info and os.path.exists(model_info["path"]):
            os.remove(model_info["path"])
        
        if "history_path" in model_info and os.path.exists(model_info["history_path"]):
            os.remove(model_info["history_path"])
    
    # Supprimer de la mémoire
    del sessions[session_id]
    
    # Préparer la réponse
    response_data = {"success": True, "message": "Session supprimée"}
    return JSONResponse(content=jsonable_encoder(response_data))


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