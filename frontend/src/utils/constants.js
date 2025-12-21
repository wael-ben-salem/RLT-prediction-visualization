// Constantes pour l'application RLT Dashboard

export const API_CONFIG = {
  BASE_URL: import.meta.env.VITE_API_URL || 'http://localhost:8000',
  TIMEOUT: 0,
  UPLOAD_TIMEOUT: 0,
  MAX_FILE_SIZE: 100 * 1024 * 1024,
};

export const RLT_DEFAULT_PARAMS = {
  // Structure
  ntrees: 100,
  nmin: 10,
  mtry: 5,
  alpha: 0.1,
  
  // Reinforcement
  reinforcement: true,
  PILOT_MODELS: 'random_forest',
  muting: -1, // Auto
  protect: 2,
  
  // Splitting
  split_gen: 'random',
  nsplit: 1,
  combsplit: 1,
  combsplit_th: 0.25,
  
  // Sampling
  resample_prob: 0.9,
  replacement: true,
  
  // Advanced
  embed_ntrees: 50,
  embed_mtry: 0.5,
  track_obs: false,
  importance: true,
  capture_history: true,
  n_jobs: -1,
  random_state: 42,
};

export const DATA_PREP_DEFAULTS = {
  handle_missing: true,
  missing_strategy: 'mean',
  encode_categorical: true,
  encoding_method: 'onehot',
  normalize: true,
  normalization_method: 'standard',
  target_column: '',
};

export const BENCHMARK_DEFAULTS = {
  models: ['Random Forest', 'XGBoost', 'Gradient Boosting', 'Decision Tree', 'Logistic Regression'],
};

export const FILE_TYPES = {
  csv: { name: 'CSV', extensions: ['.csv'], icon: '📊', mime: 'text/csv' },
  excel: { name: 'Excel', extensions: ['.xlsx', '.xls'], icon: '📈', mime: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet' },
  json: { name: 'JSON', extensions: ['.json'], icon: '📄', mime: 'application/json' },
  parquet: { name: 'Parquet', extensions: ['.parquet'], icon: '🗃️', mime: 'application/parquet' },
};

export const PROBLEM_TYPES = {
  regression: {
    label: 'Régression',
    color: '#3b82f6',
    icon: '📈',
    metrics: ['r2', 'mse', 'rmse', 'mae', 'cv_mean', 'cv_std'],
    default_target_type: 'numeric',
  },
  classification: {
    label: 'Classification',
    color: '#8b5cf6',
    icon: '🏷️',
    metrics: ['accuracy', 'f1', 'precision', 'recall', 'cv_mean', 'cv_std'],
    default_target_type: 'categorical',
  },
};

export const TRAINING_STATUS = {
  idle: { label: 'En attente', color: '#6b7280', icon: '⏸️' },
  preparing: { label: 'Préparation', color: '#f59e0b', icon: '🔄' },
  training: { label: 'Entraînement', color: '#3b82f6', icon: '⚙️' },
  evaluating: { label: 'Évaluation', color: '#8b5cf6', icon: '📊' },
  completed: { label: 'Terminé', color: '#10b981', icon: '✅' },
  failed: { label: 'Échec', color: '#ef4444', icon: '❌' },
  benchmarking: { label: 'Benchmark', color: '#9333ea', icon: '📈' },
};

export const CHART_COLORS = [
  '#4f46e5', '#9333ea', '#3b82f6', '#10b981', '#f59e0b',
  '#ef4444', '#8b5cf6', '#06b6d4', '#84cc16', '#f97316',
];

export const METRIC_DISPLAY_NAMES = {
  r2: 'R² Score',
  mse: 'Mean Squared Error',
  rmse: 'Root Mean Squared Error',
  mae: 'Mean Absolute Error',
  cv_mean: 'CV Mean Score',
  cv_std: 'CV Standard Deviation',
  accuracy: 'Accuracy',
  f1: 'F1 Score',
  precision: 'Precision',
  recall: 'Recall',
  mcc: 'Matthews Correlation',
  training_time: 'Training Time (s)',
  inference_time: 'Inference Time (ms)',
  model_size: 'Model Size (MB)',
};

export const MODEL_TYPES = {
  RLT: { label: 'RLT', color: '#4f46e5', description: 'Reinforcement Learning Trees' },
  Benchmark: { label: 'Benchmark', color: '#9333ea', description: 'Traditional ML Models' },
};

// Paramètres RLT avancés pour les experts
export const RLT_ADVANCED_PARAMS = {
  PILOT_MODELS: [
    { value: 'random_forest', label: 'Random Forest', complexity: 'medium' },
    { value: 'extra_trees', label: 'Extra Trees', complexity: 'medium' },
    { value: 'decision_tree', label: 'Decision Tree', complexity: 'low' },
    { value: 'linear', label: 'Linear/Lasso', complexity: 'low' },
    { value: 'ann', label: 'Neural Network', complexity: 'high' },
  ],
  split_generators: [
    { value: 'random', label: 'Random', speed: 'fast' },
    { value: 'best', label: 'Best', speed: 'slow' },
  ],
  muting_strategies: [
    { value: -1, label: 'Auto (Recommandé)', description: 'Calcul automatique basé sur les données' },
    { value: 0, label: 'No Muting', description: 'Désactive le muting' },
    { value: 0.1, label: '10% Muting', description: 'Muting léger' },
    { value: 0.3, label: '30% Muting', description: 'Muting modéré' },
    { value: 0.5, label: '50% Muting', description: 'Muting agressif' },
  ],
  embed_configs: [
    { ntrees: 25, label: 'Rapide', description: 'Pour datasets simples' },
    { ntrees: 50, label: 'Standard', description: 'Équilibre performance/précision' },
    { ntrees: 100, label: 'Précis', description: 'Pour datasets complexes' },
    { ntrees: 200, label: 'Très Précis', description: 'Pour recherches approfondies' },
  ],
};

export const PILOT_MODELS = RLT_ADVANCED_PARAMS.PILOT_MODELS;

export const VALIDATION_METRICS = {
  regression: {
    primary: 'r2',
    secondary: 'rmse',
    tertiary: 'mae',
    higherIsBetter: { r2: true, cv_mean: true },
    lowerIsBetter: { mse: true, rmse: true, mae: true, cv_std: true },
  },
  classification: {
    primary: 'accuracy',
    secondary: 'f1',
    tertiary: 'precision',
    higherIsBetter: { accuracy: true, f1: true, precision: true, recall: true, cv_mean: true },
    lowerIsBetter: { cv_std: true },
  },
};

export const VISUALIZATION_TYPES = {
  performance: { label: 'Performance', types: ['bar', 'line', 'radar'], description: 'Comparaison des métriques de performance' },
  distribution: { label: 'Distribution', types: ['histogram', 'box', 'violin'], description: 'Distribution des données et erreurs' },
  correlation: { label: 'Correlation', types: ['scatter', 'heatmap', 'correlogram'], description: 'Relations entre variables' },
  feature_importance: { label: 'Feature Importance', types: ['bar', 'lollipop', 'waterfall'], description: 'Importance des caractéristiques' },
  training_process: { label: 'Training Process', types: ['timeline', 'tree', 'flow'], description: 'Processus d\'entraînement' },
};

export const EXPORT_FORMATS = {
  csv: { label: 'CSV', icon: '📊' },
  excel: { label: 'Excel', icon: '📈' },
  json: { label: 'JSON', icon: '📄' },
  pdf: { label: 'PDF', icon: '📑' },
  png: { label: 'PNG', icon: '🖼️' },
};

export const DEFAULT_PAGINATION = { page: 1, pageSize: 10, pageSizeOptions: [5, 10, 25, 50] };

export const SESSION_STATUS = {
  raw: { label: 'Raw', color: '#6b7280', icon: '📄' },
  prepared: { label: 'Prepared', color: '#10b981', icon: '✅' },
  training: { label: 'Training', color: '#3b82f6', icon: '⚙️' },
  completed: { label: 'Completed', color: '#8b5cf6', icon: '🎯' },
  error: { label: 'Error', color: '#ef4444', icon: '❌' },
};

export const ERROR_MESSAGES = {
  UPLOAD: { NO_FILE: 'Veuillez sélectionner un fichier à uploader', INVALID_TYPE: 'Type de fichier non supporté. Utilisez CSV, Excel, JSON ou Parquet.', TOO_LARGE: 'Le fichier est trop volumineux. Taille maximale: 100MB', CORRUPTED: 'Le fichier semble corrompu ou illisible' },
  PREPARATION: { NO_TARGET: 'Veuillez sélectionner une colonne cible', INVALID_TARGET: 'La colonne cible sélectionnée n\'existe pas dans le dataset', EMPTY_DATASET: 'Le dataset est vide après le prétraitement' },
  TRAINING: { NO_DATA: 'Aucune donnée préparée disponible pour l\'entraînement', INVALID_PARAMS: 'Paramètres d\'entraînement invalides', TIMEOUT: 'L\'entraînement a pris trop de temps', MEMORY: 'Mémoire insuffisante pour l\'entraînement' },
  GENERAL: { NETWORK: 'Erreur de connexion au serveur', SERVER: 'Erreur interne du serveur', UNKNOWN: 'Une erreur inconnue s\'est produite' },
};

export const SUCCESS_MESSAGES = {
  UPLOAD: 'Dataset uploadé avec succès',
  PREPARATION: 'Données préparées avec succès',
  TRAINING: 'Modèle entraîné avec succès',
  BENCHMARK: 'Benchmark terminé avec succès',
  EXPORT: 'Export terminé avec succès',
  DELETE: 'Suppression effectuée avec succès',
};

export const TOOLTIPS = {
  RLT: {
    ntrees: 'Nombre d\'arbres dans la forêt RLT',
    nmin: 'Nombre minimum d\'échantillons pour créer une feuille',
    mtry: 'Nombre de caractéristiques à considérer pour chaque split',
    alpha: 'Contrôle la taille minimale des nœuds enfants',
    reinforcement: 'Active l\'apprentissage par renforcement pour guider les splits',
    PILOT_MODELS: 'Modèle utilisé pour calculer l\'importance des caractéristiques',
    muting: 'Pourcentage de caractéristiques à ignorer basé sur l\'importance',
    protect: 'Nombre de caractéristiques importantes à protéger du muting',
    split_gen: 'Méthode de génération des points de split',
    nsplit: 'Nombre de points de split à essayer par caractéristique',
    combsplit: 'Nombre de caractéristiques à combiner pour les splits linéaires',
  },
  DATA_PREP: {
    missing_strategy: 'Comment gérer les valeurs manquantes',
    encoding_method: 'Comment encoder les variables catégoriques',
    normalization_method: 'Comment normaliser les variables numériques',
  },
};
