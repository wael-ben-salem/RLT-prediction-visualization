import numpy as np
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression, Lasso
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier

from .node import RLTNode

class RLTBuilder:
    def __init__(self, model_type, nmin, mtry, alpha,
                 nsplit, split_gen,
                 reinforcement, muting_rate, protect_n,
                 combsplit, combsplit_th,
                 embed_config,
                 track_obs,
                 pilot_model,
                 history_collector=None):  # Nouveau: collector d'historique
        
        self.model_type = model_type
        self.nmin = nmin
        self.mtry = mtry
        self.alpha = alpha
        self.nsplit = nsplit
        self.split_gen = split_gen
        
        self.reinforcement = reinforcement
        self.muting_rate = muting_rate
        self.protect_n = protect_n
        self.embed_config = embed_config
        
        self.combsplit = combsplit
        self.combsplit_th = combsplit_th
        self.track_obs = track_obs
        self.pilot_model = pilot_model
        self.history_collector = history_collector
        
        self.node_count = 0

    def fit(self, X, y, sample_indices_in_bag, parent_id=None, depth=0):
        return self._fit_recursive(X, y, sample_indices_in_bag, 
                                  muted_set=set(), depth=depth, parent_id=parent_id)

    def _fit_recursive(self, X, y, current_indices, muted_set, depth, parent_id):
        X_curr = X[current_indices]
        y_curr = y[current_indices]
        n_samples = len(current_indices)

        # Capture: NODE_INIT
        node_id = self.node_count
        if self.history_collector:
            self.history_collector.add_event({
                "type": "NODE_INIT",
                "node_id": f"node_{node_id}",
                "samples": n_samples,
                "depth": depth,
                "parent_id": f"node_{parent_id}" if parent_id is not None else None
            })

        is_pure = (len(np.unique(y_curr)) == 1) if self.model_type == "classification" else (np.var(y_curr) < 1e-8)
        
        if n_samples < self.nmin or is_pure or depth > 20:
            leaf_node = self._make_leaf(X_curr, y_curr, current_indices, muted_set, 
                                       node_id, parent_id, depth)
            
            # Capture: MAKE_LEAF
            if self.history_collector:
                self.history_collector.add_event({
                    "type": "MAKE_LEAF",
                    "node_id": f"node_{node_id}",
                    "prediction": float(leaf_node.prediction),
                    "n_samples": n_samples,
                    "has_linear_model": leaf_node.model is not None
                })
            
            return leaf_node

        # --- REINFORCEMENT (Pilot Model) ---
        run_reinforcement = self.reinforcement and (n_samples > self.embed_config['n_th'])
        
        if run_reinforcement:
            allowed = [i for i in range(X.shape[1]) if i not in muted_set]
            if len(allowed) < 2: allowed = list(range(X.shape[1]))
            
            X_embed = X_curr[:, allowed]
            
            # =========================================================
            # DYNAMIC PILOT SELECTION
            # =========================================================
            ntrees = self.embed_config['ntrees']
            embed_est = None
            raw_imps = None
            
            # 1. Random Forest Pilot
            if self.pilot_model == "random_forest":
                if self.model_type == "regression":
                    embed_est = RandomForestRegressor(n_estimators=ntrees, max_depth=3, 
                                                     max_features='sqrt', n_jobs=1, 
                                                     random_state=42)
                else:
                    embed_est = RandomForestClassifier(n_estimators=ntrees, max_depth=3, 
                                                      max_features='sqrt', n_jobs=1, 
                                                      random_state=42)
                embed_est.fit(X_embed, y_curr)
                raw_imps = embed_est.feature_importances_

            # 2. Extra Trees Pilot
            elif self.pilot_model == "extra_trees":
                if self.model_type == "regression":
                    embed_est = ExtraTreesRegressor(n_estimators=ntrees, max_depth=3, 
                                                   max_features='sqrt', n_jobs=1, 
                                                   random_state=42)
                else:
                    embed_est = ExtraTreesClassifier(n_estimators=ntrees, max_depth=3, 
                                                    max_features='sqrt', n_jobs=1, 
                                                    random_state=42)
                embed_est.fit(X_embed, y_curr)
                raw_imps = embed_est.feature_importances_

            # 3. Decision Tree Pilot
            elif self.pilot_model == "decision_tree":
                if self.model_type == "regression":
                    embed_est = DecisionTreeRegressor(max_depth=5, random_state=42)
                else:
                    embed_est = DecisionTreeClassifier(max_depth=5, random_state=42)
                embed_est.fit(X_embed, y_curr)
                raw_imps = embed_est.feature_importances_

            # 4. Linear / Lasso Pilot
            elif self.pilot_model == "linear":
                scaler = StandardScaler()
                X_sc = scaler.fit_transform(X_embed)
                if self.model_type == "regression":
                    embed_est = Lasso(alpha=0.1, max_iter=500, random_state=42)
                    embed_est.fit(X_sc, y_curr)
                    raw_imps = np.abs(embed_est.coef_)
                else:
                    embed_est = LogisticRegression(penalty='l1', solver='liblinear', 
                                                  C=0.5, max_iter=200, random_state=42)
                    embed_est.fit(X_sc, y_curr)
                    if embed_est.coef_.ndim > 1:
                        raw_imps = np.sum(np.abs(embed_est.coef_), axis=0)
                    else:
                        raw_imps = np.abs(embed_est.coef_).flatten()

            # 5. ANN Pilot
            elif self.pilot_model == "ann":
                hidden_layer_sizes = (10,) 
                max_iter = 500
                scaler = StandardScaler()
                X_sc = scaler.fit_transform(X_embed)

                if self.model_type == "regression":
                    embed_est = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes, 
                                             solver='lbfgs', 
                                             max_iter=max_iter, 
                                             activation='relu',
                                             random_state=42)
                else:
                    embed_est = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, 
                                              solver='lbfgs', 
                                              max_iter=max_iter, 
                                              activation='relu',
                                              random_state=42)
                
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    try:
                        embed_est.fit(X_sc, y_curr)
                        first_layer_weights = np.abs(embed_est.coefs_[0])
                        raw_imps = np.sum(first_layer_weights, axis=1)
                    except Exception:
                        raw_imps = np.zeros(X_embed.shape[1])

            # Default fallback
            else:
                if self.model_type == "regression":
                    embed_est = RandomForestRegressor(n_estimators=ntrees, max_depth=3, 
                                                     n_jobs=1, random_state=42)
                else:
                    embed_est = RandomForestClassifier(n_estimators=ntrees, max_depth=3, 
                                                      n_jobs=1, random_state=42)
                embed_est.fit(X_embed, y_curr)
                raw_imps = embed_est.feature_importances_

            # Capture: PILOT_RUN
            if self.history_collector:
                pilot_data = []
                for i, imp in enumerate(raw_imps):
                    if imp > 0.001:  # Seuil minimal
                        pilot_data.append({
                            "feature": f"x{allowed[i]}" if allowed[i] < 10 else f"feature_{allowed[i]}",
                            "importance": float(imp)
                        })
                
                # Trier par importance
                pilot_data.sort(key=lambda x: x["importance"], reverse=True)
                
                self.history_collector.add_event({
                    "type": "PILOT_RUN",
                    "node_id": f"node_{node_id}",
                    "pilot_model": self.pilot_model,
                    "pilot_data": pilot_data[:10]  # Top 10 features
                })

            # =========================================================
            # MUTING LOGIC
            # =========================================================
            if raw_imps is None or np.sum(raw_imps) == 0:
                child_muted_set = muted_set
                candidate_pool = allowed
            else:
                VI = {allowed[i]: imp for i, imp in enumerate(raw_imps)}
                sorted_vars = sorted(VI.keys(), key=lambda k: VI[k], reverse=True)
                
                n_mute = min(max(0, len(allowed) - self.protect_n), int(len(allowed) * self.muting_rate))
                muted_vars = sorted_vars[-n_mute:] if n_mute > 0 else []
                child_muted_set = muted_set.union(set(muted_vars))
                candidate_pool = sorted_vars
                
                # Capture: MUTE_VARS
                if self.history_collector and len(muted_vars) > 0:
                    self.history_collector.add_event({
                        "type": "MUTE_VARS",
                        "node_id": f"node_{node_id}",
                        "muted_count": len(muted_vars),
                        "muted_vars": [f"x{var}" if var < 10 else f"feature_{var}" for var in muted_vars],
                        "protected_count": self.protect_n
                    })
                
        else:
            child_muted_set = muted_set
            candidate_pool = [i for i in range(X.shape[1]) if i not in muted_set]
            if not candidate_pool: candidate_pool = list(range(X.shape[1]))

        # --- SPLITTING ---
        n_try = min(self.mtry, len(candidate_pool))
        split_candidates = candidate_pool[:n_try] if run_reinforcement else np.random.choice(candidate_pool, n_try, replace=False)
        
        best_split = self._find_best_split(X_curr, y_curr, split_candidates)

        if best_split is None:
            leaf_node = self._make_leaf(X_curr, y_curr, current_indices, muted_set, 
                                       node_id, parent_id, depth)
            
            if self.history_collector:
                self.history_collector.add_event({
                    "type": "MAKE_LEAF",
                    "node_id": f"node_{node_id}",
                    "prediction": float(leaf_node.prediction),
                    "reason": "No valid split found"
                })
            
            return leaf_node

        feat_idxs, weights, thr, left_mask, split_gain = best_split
        
        # Capture: SPLIT_DECISION
        if self.history_collector:
            if len(feat_idxs) == 1:
                split_desc = f"x{feat_idxs[0]} ≤ {thr:.3f}"
            else:
                weights_str = " + ".join([f"{w:.2f}*x{idx}" for w, idx in zip(weights, feat_idxs)])
                split_desc = f"{weights_str} ≤ {thr:.3f}"
            
            self.history_collector.add_event({
                "type": "SPLIT_DECISION",
                "node_id": f"node_{node_id}",
                "split_gain": float(split_gain),
                "split_description": split_desc,
                "left_samples": np.sum(left_mask),
                "right_samples": np.sum(~left_mask)
            })
        
        node = RLTNode(node_id=node_id, depth=depth, parent_id=parent_id, 
                      split_gain=split_gain, n_samples=n_samples)
        self.node_count += 1
        node.feature_indices = feat_idxs
        node.split_weights = weights
        node.threshold = thr
        node.muted_vars = muted_set
        
        if run_reinforcement and raw_imps is not None:
            node.pilot_importances = {allowed[i]: float(raw_imps[i]) for i in range(len(allowed))}
        
        node.left = self._fit_recursive(X, y, current_indices[left_mask], 
                                       child_muted_set, depth+1, node_id)
        node.right = self._fit_recursive(X, y, current_indices[~left_mask], 
                                        child_muted_set, depth+1, node_id)
        return node
    
    def _find_best_split(self, X, y, candidates):
        best_gain = -np.inf
        best_cfg = None
        iterations = max(self.nsplit, 10) if (self.combsplit > 1 and len(candidates) >= self.combsplit) else 1
        
        for _ in range(iterations):
            if self.combsplit > 1 and len(candidates) >= self.combsplit:
                c_vars = np.random.choice(candidates, self.combsplit, replace=False)
                c_weights = np.random.choice([-1, 1], size=self.combsplit)
                vals = np.dot(X[:, c_vars], c_weights)
                res = self._optimize_threshold(vals, y)
                if res and res[2] > best_gain:
                    best_gain = res[2]
                    best_cfg = (c_vars.tolist(), c_weights.tolist(), res[0], res[1], res[2])
            else:
                for f in candidates:
                    vals = X[:, f]
                    res = self._optimize_threshold(vals, y)
                    if res and res[2] > best_gain:
                        best_gain = res[2]
                        best_cfg = ([f], [1.0], res[0], res[1], res[2])
        
        return best_cfg

    def _optimize_threshold(self, values, y):
        unique_vals = np.unique(values)
        if len(unique_vals) < 2: return None
        thresholds = unique_vals
        if self.nsplit > 0 and self.split_gen == "random":
             thresholds = np.random.choice(unique_vals, size=min(self.nsplit, len(unique_vals)), replace=False)
        best = -np.inf
        best_t, best_m = None, None
        n = len(y)
        
        for t in thresholds:
            l_mask = values <= t
            n_l = np.sum(l_mask)
            if n_l < self.alpha * n or (n-n_l) < self.alpha * n: continue
            if n_l < self.nmin or (n-n_l) < self.nmin: continue
            
            if self.model_type == "regression":
                gain = np.var(y)*n - (np.var(y[l_mask])*n_l + np.var(y[~l_mask])*(n-n_l))
            else:
                def g(z): return 1.0 - np.sum((np.unique(z, return_counts=True)[1]/len(z))**2)
                gain = g(y) - ((n_l/n)*g(y[l_mask]) + ((n-n_l)/n)*g(y[~l_mask]))
            
            if gain > best: best, best_t, best_m = gain, t, l_mask
        
        return (best_t, best_m, best) if best_t is not None else None

    def _make_leaf(self, X_leaf, y_leaf, current_indices, muted_set, 
                  node_id, parent_id, depth):
        node = RLTNode(node_id=node_id, is_leaf=True, depth=depth, 
                      parent_id=parent_id, n_samples=len(y_leaf))
        self.node_count += 1
        node.muted_vars = muted_set
        if self.track_obs: node.sample_indices = current_indices

        # 1. Base Prediction
        if self.model_type == "regression":
            node.prediction = np.mean(y_leaf)
        else:
            vals, counts = np.unique(y_leaf, return_counts=True)
            node.prediction = vals[np.argmax(counts)]

        # 2. Safety Checks
        if len(y_leaf) < 5 or len(np.unique(y_leaf)) < 2:
            return node

        # 3. Fit Linear Model
        try:
            if self.model_type == "regression":
                if np.std(y_leaf) > 1e-9:
                    model = Ridge(alpha=1.0)
                    model.fit(X_leaf, y_leaf)
                    node.model = model
            else:
                if len(np.unique(y_leaf)) > 1:
                    model = LogisticRegression(max_iter=100, solver='liblinear')
                    model.fit(X_leaf, y_leaf)
                    node.model = model
        except Exception:
            node.model = None

        return node