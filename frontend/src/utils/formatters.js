// Formatters pour l'affichage des données

export const formatBytes = (bytes, decimals = 2) => {
  if (bytes === 0) return '0 Bytes';

  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];

  const i = Math.floor(Math.log(bytes) / Math.log(k));

  return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
};

export const formatNumber = (num, decimals = 2) => {
  if (num === null || num === undefined) return 'N/A';
  return Number(num).toLocaleString('fr-FR', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
};



export const formatDuration = (seconds) => {
  if (seconds < 60) {
    return `${Math.round(seconds)}s`;
  } else if (seconds < 3600) {
    const minutes = Math.floor(seconds / 60);
    const secs = Math.round(seconds % 60);
    return `${minutes}m ${secs}s`;
  } else {
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    return `${hours}h ${minutes}m`;
  }
};

export const formatDate = (dateString) => {
  if (!dateString) return 'Unknown date';
  
  try {
    const date = new Date(dateString);
    const now = new Date();
    const diffMs = now - date;
    const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));
    
    if (diffDays === 0) {
      return 'Today';
    } else if (diffDays === 1) {
      return 'Yesterday';
    } else if (diffDays < 7) {
      return `${diffDays} days ago`;
    } else {
      return date.toLocaleDateString('en-US', {
        month: 'short',
        day: 'numeric',
        year: 'numeric'
      });
    }
  } catch (error) {
    return 'Invalid date';
  }
};

export const truncateText = (text, maxLength = 50) => {
  if (text.length <= maxLength) return text;
  return text.substring(0, maxLength) + '...';
};

export const getColorForMetric = (value, maxValue = 1) => {
  const percentage = value / maxValue;
  
  if (percentage >= 0.9) return '#10b981'; // Vert
  if (percentage >= 0.7) return '#3b82f6'; // Bleu
  if (percentage >= 0.5) return '#f59e0b'; // Orange
  return '#ef4444'; // Rouge
};

export const formatPercentage = (value) => {
  if (value === null || value === undefined) return '0%';
  return `${(value * 100).toFixed(2)}%`;
};

  // Ajouter des fonctions utilitaires
export const formatFileSize = (bytes) => {
  if (bytes === 0) return '0 Bytes';
  
  const k = 1024;
  const sizes = ['Bytes', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  
  return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
};

export const getFileIcon = (fileName) => {
  if (fileName.endsWith('.png') || fileName.endsWith('.jpg') || fileName.endsWith('.jpeg')) {
    return 'image';
  } else if (fileName.endsWith('.json')) {
    return 'json';
  } else if (fileName.endsWith('.csv')) {
    return 'table';
  } else if (fileName.endsWith('.pkl')) {
    return 'model';
  }
  return 'file';
};

export const formatEventData = (event) => {
  switch (event.type) {
    case 'NODE_INIT':
      return {
        title: 'Initialisation du nœud',
        description: `Nœud créé avec ${event.data?.samples || 0} échantillons`,
        color: '#6b7280',
        icon: '🔍',
      };
    case 'PILOT_RUN':
      return {
        title: 'Exécution du modèle pilote',
        description: `Modèle: ${event.data?.pilot_model || 'N/A'}`,
        color: '#8b5cf6',
        icon: '🚀',
      };
    case 'MUTE_VARS':
      return {
        title: 'Muting des variables',
        description: `${event.data?.muted_count || 0} variables mutées`,
        color: '#ef4444',
        icon: '🔇',
      };
    case 'SPLIT_DECISION':
      return {
        title: 'Décision de split',
        description: event.data?.split_description || 'Split effectué',
        color: '#3b82f6',
        icon: '⚖️',
      };
    case 'MAKE_LEAF':
      return {
        title: 'Création de feuille',
        description: `Prédiction: ${formatNumber(event.data?.prediction, 3)}`,
        color: '#10b981',
        icon: '🍃',
      };
    case 'TREE_START':
      return {
        title: 'Début de l\'arbre',
        description: `Arbre #${event.data?.tree_index || 0}`,
        color: '#f59e0b',
        icon: '🌳',
      };
    case 'TREE_COMPLETE':
      return {
        title: 'Arbre terminé',
        description: `${event.data?.nodes || 0} nœuds créés`,
        color: '#10b981',
        icon: '✅',
      };
    default:
      return {
        title: event.type,
        description: 'Événement non reconnu',
        color: '#6b7280',
        icon: '❓',
      };
  }


};