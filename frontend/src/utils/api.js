import axios from 'axios';
import { enqueueSnackbar } from 'notistack';

// Configuration axios
const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000';


const api = axios.create({
  baseURL: API_BASE,
  headers: {
    'Content-Type': 'application/json',
    'Accept': 'application/json',
  },
  timeout: 0, // 30 secondes timeout
});

// Fonction utilitaire pour les messages d'erreur
const getErrorMessage = (error) => {
  if (error.response) {
    // Erreur du serveur
    const status = error.response.status;
    const data = error.response.data;
    
    switch (status) {
      case 400:
        return data.message || 'Requête invalide';
      case 401:
        return 'Non autorisé';
      case 403:
        return 'Accès interdit';
      case 404:
        return 'Ressource non trouvée';
      case 422:
        return 'Données invalides';
      case 500:
        return 'Erreur interne du serveur';
      default:
        return data.message || `Erreur ${status}`;
    }
  } else if (error.request) {
    // Pas de réponse du serveur
    return 'Serveur non disponible. Vérifiez votre connexion.';
  } else {
    // Erreur de configuration
    return 'Erreur de configuration de la requête';
  }
};

// Intercepteur pour gérer les erreurs globalement
api.interceptors.response.use(
  (response) => response,
  (error) => {
    const errorMessage = getErrorMessage(error);
    enqueueSnackbar(errorMessage, { variant: 'error' });
    return Promise.reject(error);
  }
);

// ============ CONSTANTES D'API ============

export const PILOT_MODELS = [
  { value: 'random_forest', label: 'Random Forest', description: 'Forêts aléatoires classiques' },
  { value: 'extra_trees', label: 'Extra Trees', description: 'Forêts extrêmement randomisées' },
  { value: 'decision_tree', label: 'Decision Tree', description: 'Arbre de décision unique' },
  { value: 'linear', label: 'Linear/Lasso', description: 'Modèles linéaires avec régularisation' },
  { value: 'ann', label: 'Neural Network', description: 'Réseau de neurones simple' },
];

export const SPLIT_GENERATORS = [
  { value: 'random', label: 'Aléatoire', description: 'Points de split aléatoires' },
  { value: 'best', label: 'Meilleur', description: 'Recherche du meilleur split' },
];

export const BENCHMARK_MODELS = [
  'Random Forest',
  'XGBoost',
  'Gradient Boosting',
  'Decision Tree',
  'Logistic Regression',
  'MLP'
];

export const MISSING_VALUE_STRATEGIES = [
  { value: 'mean', label: 'Moyenne (numérique uniquement)' },
  { value: 'median', label: 'Médiane (numérique uniquement)' },
  { value: 'mode', label: 'Mode (plus fréquent)' },
  { value: 'drop', label: 'Supprimer les lignes' },
];

export const ENCODING_METHODS = [
  { value: 'onehot', label: 'One-Hot Encoding' },
  { value: 'label', label: 'Label Encoding' },
];

export const NORMALIZATION_METHODS = [
  { value: 'standard', label: 'Standard (Z-score)' },
  { value: 'minmax', label: 'Min-Max Scaling' },
];

// ============ FONCTIONS D'API ============

// Vérifier la santé du backend
export const checkBackendHealth = async () => {
  const response = await api.get('/health');
  return response.data;
};

// GESTION DES SESSIONS
// Dans utils/api.js
export const getSessionInfo = async (sessionId) => {
  try {
    const response = await api.get(`/api/session/${sessionId}`);
    // Assurez-vous que la réponse est bien formée
    if (!response.data) {
      throw new Error('No data received from server');
    }
    return response;
  } catch (error) {
    console.error(`Error getting session info for ${sessionId}:`, error);
    
    // Améliorer le message d'erreur
    if (error.response) {
      if (error.response.status === 404) {
        throw new Error(`Session "${sessionId}" not found. Please upload a dataset first.`);
      } else if (error.response.status === 500) {
        throw new Error('Server error. Please try again later.');
      } else {
        throw new Error(`Error ${error.response.status}: ${error.response.data?.detail || 'Unknown error'}`);
      }
    } else if (error.request) {
      throw new Error('No response from server. Please check your connection.');
    } else {
      throw new Error(`Request error: ${error.message}`);
    }
  }
};

export const deleteSession = async (sessionId) => {
  try {
    const response = await api.delete(`/api/session/${sessionId}`);
    return response.data;
  } catch (error) {
    console.error(`Error deleting session ${sessionId}:`, error);
    throw error;
  }
};


// UPLOAD DATASET

export const uploadDataset = async (file) => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await axios.post(`${API_BASE}/api/upload-dataset`, formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    onUploadProgress: (progressEvent) => {
      const percentCompleted = Math.round((progressEvent.loaded * 100) / progressEvent.total);
      console.log(`Upload: ${percentCompleted}%`);
    },
  });

  return response.data;
};
export const getDatasetFiles = async (sessionId, datasetName) => {
  try {
    const response = await api.get(`/api/datasets/${sessionId}/${datasetName}/files`);
    return response.data;
  } catch (error) {
    console.error(`Error getting dataset files for ${datasetName}:`, error);
    throw error;
  }
};



export const buildDatasetFilePaths = (datasetName) => {
  return {
    trainingHistory: `${datasetName}/training_history_${datasetName}.json`,
    treeData: `${datasetName}/tree_data_${datasetName}.json`,
    importance: `${datasetName}/feature_importance_${datasetName}.json`,
    config: `${datasetName}/config_${datasetName}.json`
  };
};

// Fonction pour charger toutes les données d'un dataset
export const loadDatasetData = async (sessionId, datasetName) => {
  try {
    console.log(`Loading dataset data for: ${datasetName}`);
    
    // Construire les chemins de fichiers
    const historyPath = `${datasetName}/training_history_${datasetName}.json`;
    const treePath = `${datasetName}/tree_data_${datasetName}.json`;
    
    console.log(`History path: ${historyPath}`);
    console.log(`Tree data path: ${treePath}`);
    
    // Charger les données avec les chemins personnalisés
    const [historyResponse, treeResponse] = await Promise.all([
      getRLTHistory(sessionId, historyPath).catch(err => {
        console.log(`Failed with custom path ${historyPath}:`, err.message);
        // Essayer sans le chemin personnalisé
        return getRLTHistory(sessionId);
      }),
      getRLTTreeData(sessionId, treePath).catch(err => {
        console.log(`Failed with custom path ${treePath}:`, err.message);
        // Essayer sans le chemin personnalisé
        return getRLTTreeData(sessionId);
      })
    ]);
    
    return {
      history: historyResponse.history || historyResponse,
      treeData: treeResponse.tree_data || treeResponse,
      datasetName,
      success: true
    };
    
  } catch (error) {
    console.error(`Error loading dataset data for ${datasetName}:`, error);
    throw error;
  }
};


export const getDatasetPreview = async (sessionId, limit = 10) => {
  try {
    const response = await api.get(`/api/dataset-preview/${sessionId}?limit=${limit}`);
    return response;
  } catch (error) {
    console.error(`Error getting dataset preview for ${sessionId}:`, error);
    throw error;
  }
};

// PRÉPARATION DES DONNÉES


export const prepareDataset = async (sessionId, config) => {
  try {
    const response = await api.post(`/api/prepare-dataset/${sessionId}`, config);
    return response.data;
  } catch (error) {
    console.error(`Error preparing dataset for ${sessionId}:`, error);
    throw error;
  }
};



export const listSessions = async () => {
  try {
    const response = await api.get('/api/sessions');
    return response.data;
  } catch (error) {
    console.error('Error listing sessions:', error);
    throw error;
  }
};

// RÉCUPÉRATION DES MODÈLES



export const getModels = async (sessionId) => {
  try {
    // URL CORRECTE
    const response = await api.get(`/api/models/${sessionId}`);
    return response.data;
  } catch (error) {
    console.error(`Error getting models for ${sessionId}:`, error);
    
    // Si 404, retourner un objet vide au lieu de throw
    if (error.response && error.response.status === 404) {
      console.warn(`Session ${sessionId} non trouvée pour les modèles`);
      return { models: [], total_models: 0 };
    }
    
    throw error;
  }
};


// ENTRAÎNEMENT RLT

export const trainRLT = async (sessionId, config) => {
  const response = await api.post(`/api/train-rlt/${sessionId}`, config);
  return response.data;
};

// BENCHMARK

export const trainBenchmark = async (sessionId, config) => {
  const response = await api.post(`/api/train-benchmark/${sessionId}`, config);
  return response.data;
};




// HISTORIQUE D'ENTRAÎNEMENT

export const getModelHistory = async (sessionId, modelId) => {
  const response = await api.get(`/api/model-history/${sessionId}/${modelId}`);
  return response.data;
};
// Récupérer les données d'arbre

 // Récupérer les données d'arbre
export const getTreeData = async (sessionId) => {
  const response = await fetch(`${API_BASE}/api/tree-data/${sessionId}`);

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Failed to fetch tree data');
  }

  return response.json();
};

// VISUALISATIONS
export const getVisualizations = async (sessionId) => {
  try {
    // URL CORRECTE - utilisez le bon endpoint
    const response = await api.get(`/api/visualizations/${sessionId}`);
    
    if (response.data && response.data.visualizations) {
      // S'assurer que les URLs sont correctes
      const visualizations = response.data.visualizations.map(viz => {
        // Si l'URL est déjà complète, la laisser
        if (viz.url && viz.url.startsWith('http')) {
          return viz;
        }
        
        // Sinon, construire l'URL complète
        const filename = viz.name || (viz.path ? viz.path.split('/').pop() : '');
        return {
          ...viz,
          url: `${API_BASE}/api/visualization-file/${filename}`,
          id: viz.name || Math.random().toString(36).substr(2, 9)
        };
      });
      
      return {
        ...response.data,
        visualizations
      };
    }
    
    return response.data;
    
  } catch (error) {
    console.error('Erreur API getVisualizations:', error);
    // Si c'est une erreur 404, retourner un tableau vide au lieu de throw
    if (error.response && error.response.status === 404) {
      console.warn(`Session ${sessionId} non trouvée pour les visualisations`);
      return { visualizations: [], count: 0 };
    }
    throw error;
  }
};

export const getVisualizationFile = async (filename) => {
  const response = await fetch(`${API_BASE}/api/visualization-file/${filename}`);

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Failed to fetch visualization file');
  }

  return response.blob();
};

export const getDataStructure = async () => {
  const response = await fetch(`${API_BASE}/api/data-structure`);

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || 'Failed to fetch data structure');
  }

  return response.json();
};
const buildImageUrl = (filename) => {
  // Si c'est déjà une URL complète, la retourner telle quelle
  if (filename.startsWith('http')) {
    return filename;
  }
  
  // Sinon, construire l'URL relative
  const baseUrl = API_BASE.replace(/\/$/, ''); // Retirer le slash final si présent
  const cleanFilename = filename.replace(/^\//, ''); // Retirer le slash initial si présent
  
  return `${baseUrl}/api/visualization-file/${cleanFilename}`;
};


// TÉLÉCHARGEMENT DE MODÈLE

export const downloadModel = async (sessionId, modelId) => {
  const response = await api.get(`/api/download-model/${sessionId}/${modelId}`, {
    responseType: 'blob',
  });

  // Créer une URL pour le blob
  const url = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', `${modelId}.pkl`);
  document.body.appendChild(link);
  link.click();
  link.remove();

  return { success: true };
};

// NOUVELLES FONCTIONS POUR LE FRONTEND

// Récupérer la liste de toutes les sessions
export const getAllSessions = async () => {
  // Note: Dans une vraie implémentation, vous auriez un endpoint pour cela
  // Pour l'instant, nous simulons avec des données locales
  return [
    {
      session_id: 'session_20240101_123456',
      dataset_name: 'housing_prices.csv',
      problem_type: 'regression',
      created_at: '2024-01-01T12:34:56',
      is_prepared: true,
      target: 'price',
      models_count: 3,
      features_count: 12,
      samples_count: 1500,
    },
    {
      session_id: 'session_20240102_093456',
      dataset_name: 'customer_churn.csv',
      problem_type: 'classification',
      created_at: '2024-01-02T09:34:56',
      is_prepared: true,
      target: 'churn',
      models_count: 5,
      features_count: 20,
      samples_count: 10000,
    },
  ];
};


// Exporter les résultats au format CSV
export const exportResultsToCSV = async (sessionId, format = 'csv') => {
  const response = await api.get(`/api/export-results/${sessionId}?format=${format}`, {
    responseType: 'blob',
  });

  const url = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', `results_${sessionId}.${format}`);
  document.body.appendChild(link);
  link.click();
  link.remove();

  return { success: true };
};


// Dans utils/api.js, ajoutez ces fonctions :

// Générer toutes les visualisations
export const generateAllVisualizations = async (sessionId) => {
  try {
    const response = await api.post(`/api/generate-all-visualizations/${sessionId}`);
    return response.data;
  } catch (error) {
    console.error(`Error generating visualizations for ${sessionId}:`, error);
    throw error;
  }
};

// Obtenir les types de visualisations disponibles
export const getVisualizationTypes = async (sessionId) => {
  try {
    const response = await api.get(`/api/visualization-types/${sessionId}`);
    return response.data;
  } catch (error) {
    console.error(`Error getting visualization types for ${sessionId}:`, error);
    throw error;
  }
};

// Générer des visualisations comparatives
export const generateComparisonVisualizations = async (sessionId) => {
  try {
    const response = await api.post(`/api/generate-comparison-visualizations/${sessionId}`);
    return response.data;
  } catch (error) {
    console.error(`Error generating comparison visualizations for ${sessionId}:`, error);
    throw error;
  }
};

// Forcer la génération de visualisations pour un modèle spécifique
export const forceGenerateVisualizations = async (sessionId, modelId) => {
  try {
    const response = await api.post(`/api/force-generate-visualizations/${sessionId}/${modelId}`);
    return response.data;
  } catch (error) {
    console.error(`Error forcing visualization generation for ${modelId}:`, error);
    throw error;
  }
};

// Obtenir l'historique RLT complet
export const getRLTHistory = async (sessionId, filePath = null) => {
  try {
    const params = filePath ? { file_path: filePath } : {};
    const response = await api.get(`/api/rlt-history/${sessionId}`, { params });
    return response.data;
  } catch (error) {
    console.error(`Error getting RLT history for ${sessionId}:`, error);
    throw error;
  }
};


// Obtenir les données d'arbre RLT
export const getRLTTreeData = async (sessionId, filePath = null) => {
  try {
    const params = filePath ? { file_path: filePath } : {};
    const response = await api.get(`/api/rlt-tree-data/${sessionId}`, { params });
    return response.data;
  } catch (error) {
    console.error(`Error getting RLT tree data for ${sessionId}:`, error);
    throw error;
  }
};



export const getAvailableDatasets = async (sessionId) => {
  try {
    const response = await api.get(`/api/datasets/${sessionId}`);
    return response.data;
  } catch (error) {
    console.error(`Error getting datasets for ${sessionId}:`, error);
    throw error;
  }
};



// Obtenir la configuration RLT
export const getRLTConfig = async (sessionId) => {
  try {
    const response = await api.get(`/api/rlt-config/${sessionId}`);
    return response.data;
  } catch (error) {
    console.error(`Error getting RLT config for ${sessionId}:`, error);
    throw error;
  }
};

// Debug du modèle RLT
export const debugRLTModel = async (sessionId) => {
  try {
    const response = await api.get(`/api/debug-rlt/${sessionId}`);
    return response.data;
  } catch (error) {
    console.error(`Error debugging RLT model for ${sessionId}:`, error);
    throw error;
  }
};
// Tester les prédictions avec un modèle
export const testPredictions = async (sessionId, modelId, testData) => {
  const response = await api.post(`/api/test-predictions/${sessionId}/${modelId}`, testData);
  return response.data;
};

// Générer un rapport détaillé
export const generateReport = async (sessionId) => {
  const response = await api.get(`/api/generate-report/${sessionId}`, {
    responseType: 'blob',
  });

  const url = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', `report_${sessionId}.pdf`);
  document.body.appendChild(link);
  link.click();
  link.remove();

  return { success: true };
};

export default api;