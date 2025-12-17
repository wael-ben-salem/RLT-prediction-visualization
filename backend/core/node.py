from dataclasses import dataclass, field
from typing import List, Set, Optional, Dict, Any
import numpy as np

@dataclass
class RLTNode:
    node_id: int
    is_leaf: bool = False
    
    # Splitting info
    feature_indices: List[int] = field(default_factory=list) 
    split_weights: List[float] = field(default_factory=list)
    threshold: float = None
    
    # Tree structure
    left: 'RLTNode' = None
    right: 'RLTNode' = None
    
    # Leaf content
    prediction: float = None
    model: object = None      # Stores the Ridge/Logistic Regression object
    
    # Metadata
    muted_vars: Set[int] = field(default_factory=set)
    sample_indices: np.ndarray = None
    n_samples: int = 0
    
    # Pour l'historique
    depth: int = 0
    parent_id: Optional[int] = None
    split_gain: Optional[float] = None
    pilot_importances: Dict[int, float] = field(default_factory=dict)
    
    def to_dict(self):
        """Convert node to dictionary for serialization"""
        return {
            "node_id": self.node_id,
            "is_leaf": self.is_leaf,
            "feature_indices": self.feature_indices,
            "split_weights": self.split_weights,
            "threshold": float(self.threshold) if self.threshold is not None else None,
            "prediction": float(self.prediction) if self.prediction is not None else None,
            "muted_vars": list(self.muted_vars),
            "n_samples": self.n_samples,
            "depth": self.depth,
            "parent_id": self.parent_id,
            "split_gain": float(self.split_gain) if self.split_gain is not None else None,
            "pilot_importances": {str(k): float(v) for k, v in self.pilot_importances.items()},
            "has_linear_model": self.model is not None
        }