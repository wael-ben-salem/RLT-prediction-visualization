import numpy as np
import pandas as pd
import joblib
import warnings
from typing import Dict, Any, List, Optional
from dataclasses import asdict

from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin
from sklearn.utils import check_X_y, check_array
from sklearn.model_selection import cross_val_score
from joblib import Parallel, delayed

from .builder import RLTBuilder
from .node import RLTNode
from .history_capture import HistoryCollector

class RLT(BaseEstimator):
    def __init__(self, 
                 ntrees=100, 
                 model="regression",
                 pilot_model="random_forest", 
                 mtry=None, 
                 nmin=None, 
                 alpha=0.1, 
                 split_gen="random", 
                 nsplit=1,
                 resample_prob=0.9, 
                 replacement=True,
                 reinforcement=True,
                 muting=-1,
                 protect=None,
                 combsplit=1,
                 combsplit_th=0.25,
                 track_obs=False,
                 importance=True,
                 embed_ntrees=50,
                 embed_mtry=0.5,
                 embed_nmin=None,
                 embed_n_th=None,
                 n_jobs=-1,
                 capture_history=False,  # Nouveau: capture historique
                 random_state=None):
        
        self.ntrees = ntrees
        self.model = model
        self.pilot_model = pilot_model
        
        self.mtry = mtry
        self.nmin = nmin
        self.alpha = alpha
        self.split_gen = split_gen
        self.nsplit = nsplit
        self.resample_prob = resample_prob
        self.replacement = replacement
        
        self.reinforcement = reinforcement
        self.muting = muting
        self.protect = protect
        self.combsplit = combsplit
        self.combsplit_th = combsplit_th
        self.track_obs = track_obs
        self.importance = importance
        
        self.embed_ntrees = embed_ntrees
        self.embed_mtry = embed_mtry
        self.embed_nmin = embed_nmin
        self.embed_n_th = embed_n_th
        self.n_jobs = n_jobs
        self.capture_history = capture_history
        self.random_state = random_state
        
        self.trees_ = []
        self.history_collector_ = None  # Pour stocker l'historique
        self.feature_names_ = None

    def fit(self, X, y, feature_names=None):
        X, y = check_X_y(X, y)
        n_samples, n_features = X.shape
        
        # Store feature names
        if feature_names is not None:
            self.feature_names_ = feature_names
        else:
            self.feature_names_ = [f"x{i}" for i in range(n_features)]
        
        # Defaults
        if self.mtry is None: self.mtry = max(1, int(n_features / 3))
        if self.nmin is None: self.nmin = max(1, int(np.log(n_samples)))
        if self.protect is None: self.protect = int(np.log(n_features))
        if self.embed_nmin is None: self.embed_nmin = int(n_samples**(1/3))
        if self.embed_n_th is None: self.embed_n_th = 4 * self.nmin
        
        # Muting Rate Calculation
        if self.muting == -1:
            if self.reinforcement:
                base_term = np.log(n_features) / n_features if n_features > 1 else 0
                offset = 0.35 
                if n_features <= 50: offset = 0.50
                if n_samples < 100: offset -= 0.10
                real_muting = max(0.0, min(0.9, base_term + offset))
            else:
                real_muting = 0.0
        else:
            real_muting = self.muting

        # Config dictionary for the Pilot model
        embed_config = {
            'ntrees': self.embed_ntrees,
            'mtry': max(1, int(self.embed_mtry * n_features)) if isinstance(self.embed_mtry, float) else self.embed_mtry,
            'nmin': self.embed_nmin,
            'n_th': self.embed_n_th
        }
        
        # Initialize history collector if needed
        if self.capture_history:
            self.history_collector_ = HistoryCollector()
        
        # Seed generation
        if self.random_state is not None:
            np.random.seed(self.random_state)
        seeds = np.random.randint(0, 1e9, self.ntrees)
        
        # Parallel Fit with progress tracking
        def fit_single_tree(seed, tree_idx):
            np.random.seed(seed)
            n_samples = X.shape[0]
            sample_size = int(n_samples * self.resample_prob)
            indices = np.random.choice(n_samples, sample_size, replace=self.replacement)
            
            # Create history collector for this tree
            tree_history = HistoryCollector() if self.capture_history else None
            
            builder = RLTBuilder(
                model_type=self.model,
                nmin=self.nmin,
                mtry=self.mtry,
                alpha=self.alpha,
                nsplit=self.nsplit,
                split_gen=self.split_gen,
                reinforcement=self.reinforcement,
                muting_rate=real_muting,
                protect_n=self.protect,
                combsplit=self.combsplit,
                combsplit_th=self.combsplit_th,
                embed_config=embed_config,
                track_obs=self.track_obs,
                pilot_model=self.pilot_model,
                history_collector=tree_history
            )
            
            tree = builder.fit(X, y, indices)
            
            # Add tree start event
            if tree_history:
                tree_history.add_event({
                    "type": "TREE_START",
                    "tree_index": tree_idx,
                    "samples": sample_size
                }, at_beginning=True)
                
                tree_history.add_event({
                    "type": "TREE_COMPLETE",
                    "tree_index": tree_idx,
                    "nodes": builder.node_count
                })
            
            return tree, tree_history
        
        # Fit trees in parallel
        results = Parallel(n_jobs=self.n_jobs, verbose=0)(
            delayed(fit_single_tree)(seed, i) for i, seed in enumerate(seeds)
        )
        
        self.trees_ = [r[0] for r in results]
        
        # Combine histories if capturing
        if self.capture_history:
            for _, tree_history in results:
                if tree_history:
                    self.history_collector_.extend(tree_history.get_history())
            
            # Add final summary event
            self.history_collector_.add_event({
                "type": "TRAINING_COMPLETE",
                "total_trees": self.ntrees,
                "total_nodes": sum(self._count_nodes(tree) for tree in self.trees_)
            })
        
        return self
    
    def _count_nodes(self, node):
        if node is None:
            return 0
        return 1 + self._count_nodes(node.left) + self._count_nodes(node.right)
    
    def predict(self, X):
        X = check_array(X)
        preds = Parallel(n_jobs=self.n_jobs)(
            delayed(self._predict_tree)(tree, X) for tree in self.trees_
        )
        preds = np.array(preds)
        
        if self.model == "regression":
            return np.mean(preds, axis=0)
        else:
            from scipy.stats import mode
            res, _ = mode(preds, axis=0, keepdims=False)
            return res
        
    def score(self, X, y, sample_weight=None):
        y_pred = self.predict(X)
        if self.model == "regression":
            from sklearn.metrics import r2_score
            return r2_score(y, y_pred, sample_weight=sample_weight)
        else:
            from sklearn.metrics import accuracy_score
            return accuracy_score(y, y_pred, sample_weight=sample_weight)

    def get_history(self):
        """Retourne l'historique du training si capturé"""
        if self.history_collector_:
            return self.history_collector_.get_history()
        return None
    
    def get_tree_structure(self, tree_index=0):
        """Retourne la structure d'un arbre pour visualisation"""
        if tree_index < len(self.trees_):
            return self._tree_to_dict(self.trees_[tree_index])
        return None
    
    def _tree_to_dict(self, node):
        """Convertit un arbre en dictionnaire"""
        if node is None:
            return None
        
        node_dict = asdict(node)
        
        # Convert numpy arrays to lists
        for key, value in node_dict.items():
            if isinstance(value, np.ndarray):
                node_dict[key] = value.tolist()
            elif isinstance(value, np.generic):
                node_dict[key] = value.item()
        
        # Recursively process children
        if node.left:
            node_dict['left'] = self._tree_to_dict(node.left)
        if node.right:
            node_dict['right'] = self._tree_to_dict(node.right)
        
        return node_dict

    def _predict_tree(self, node, X):
        return np.array([self._predict_row(node, row) for row in X])

    def _predict_row(self, node, row):
        if node.is_leaf:
            if node.model is not None:
                return node.model.predict(row.reshape(1, -1))[0]
            return node.prediction
        
        val = 0.0
        if len(node.feature_indices) == 1 and len(node.split_weights) == 1:
            val = row[node.feature_indices[0]]
        else:
            for i, idx in enumerate(node.feature_indices):
                val += row[idx] * node.split_weights[i]
                
        if val <= node.threshold:
            return self._predict_row(node.left, row)
        else:
            return self._predict_row(node.right, row)