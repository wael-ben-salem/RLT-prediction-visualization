import React, { useState, useEffect, useCallback } from 'react';
import { useParams } from 'react-router-dom';
import {
  Box,
  Paper,
  Typography,
  Grid,
  Card,
  CardContent,
  Button,
  IconButton,
  Tooltip,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  Chip,
  Alert,
  Snackbar,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  Menu,
  Tabs,
  Tab,
  Badge,
  List,
  ListItem,
  ListItemIcon,
  ListItemText,
  Divider,
  Collapse,
  CircularProgress,
  TextField,
  Stack,
  Avatar,
  alpha,
  CardActionArea,
} from '@mui/material';
import {
  Download as DownloadIcon,
  Refresh as RefreshIcon,
  Folder as FolderIcon,
  Image as ImageIcon,
  Fullscreen as FullscreenIcon,
  PlayCircle as PlayCircleIcon,
  Close as CloseIcon,
  AutoAwesome as AutoAwesomeIcon,
  Category as CategoryIcon,
  Compare as CompareIcon,
  Insights as InsightsIcon,
  Timeline as TimelineIcon,
  BarChart as BarChartIcon,
  PieChart as PieChartIcon,
  ShowChart as ShowChartIcon,
  BugReport as DebugIcon,
  Settings as SettingsIcon,
  ExpandMore as ExpandMoreIcon,
  ExpandLess as ExpandLessIcon,
  Search as SearchIcon,
  FilterList as FilterIcon,
  ArrowRightAlt as ArrowRightIcon,
  Info as InfoIcon,
  CheckCircle as CheckCircleIcon,
  Warning as WarningIcon,
  Error as ErrorIcon,
} from '@mui/icons-material';
import { 
  getVisualizations, 
  getVisualizationFile, 
  getModels,
  generateAllVisualizations,
  getVisualizationTypes,
  generateComparisonVisualizations,
  forceGenerateVisualizations,
  getRLTHistory,
  getRLTTreeData,
  getRLTConfig,
  debugRLTModel,
  getTreeData,
  getDataStructure,
} from '../utils/api';
import LoadingSpinner from '../components/LoadingSpinner';
import ErrorAlert from '../components/ErrorAlert';
import TrainingPlayer from '../components/TrainingPlayer';



const Visualizations = () => {
  const { sessionId } = useParams();
  const [visualizations, setVisualizations] = useState([]);
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selectedModel, setSelectedModel] = useState('');
  const [snackbar, setSnackbar] = useState({ open: false, message: '', severity: 'info' });
  
  // États pour le TrainingPlayer
  const [trainingDialogOpen, setTrainingDialogOpen] = useState(false);
  const [trainingHistory, setTrainingHistory] = useState(null);
  const [treeData, setTreeData] = useState(null);
  const [selectedDataset, setSelectedDataset] = useState('');
  const [loadingTraining, setLoadingTraining] = useState(false);
  const [anchorEl, setAnchorEl] = useState(null);

  // Nouveaux états
  const [vizTypes, setVizTypes] = useState([]);
  const [activeTab, setActiveTab] = useState(0);
  const [selectedVizCategory, setSelectedVizCategory] = useState('all');
  const [debugInfo, setDebugInfo] = useState(null);
  const [expandedCategories, setExpandedCategories] = useState({});
  const [generating, setGenerating] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [dataStructure, setDataStructure] = useState(null);
  const [loadingDatasets, setLoadingDatasets] = useState(false); 
  const [sortBy, setSortBy] = useState('date');

  // Dialog pour les types de visualisations
  const [vizTypesDialogOpen, setVizTypesDialogOpen] = useState(false);
  const [debugDialogOpen, setDebugDialogOpen] = useState(false);
  const [rltConfigDialogOpen, setRltConfigDialogOpen] = useState(false);
  const [rltConfig, setRltConfig] = useState(null);
  const [dataStructureDialogOpen, setDataStructureDialogOpen] = useState(false);

  // Détecter les datasets disponibles dans les visualisations
 // Détecter les datasets disponibles dans les visualisations
const detectAvailableDatasets = () => {
  const datasets = new Map();
  
  visualizations.forEach(viz => {
    // Extraire le nom de dataset du chemin de fichier
    const name = viz.name.toLowerCase();
    const url = viz.url.toLowerCase();
    
    // Chercher des patterns spécifiques de datasets
    // Pattern 1: winequality_white dans le nom
    if (name.includes('winequality_white') || url.includes('winequality_white')) {
      const datasetName = 'winequality_white';
      if (!datasets.has(datasetName)) {
        datasets.set(datasetName, {
          id: datasetName,
          name: 'Wine Quality White',
          count: 0,
          files: []
        });
      }
      const dataset = datasets.get(datasetName);
      dataset.count++;
      if (viz.name) dataset.files.push(viz.name);
    }
    
    // Pattern 2: winequality_red
    if (name.includes('winequality_red') || url.includes('winequality_red')) {
      const datasetName = 'winequality_red';
      if (!datasets.has(datasetName)) {
        datasets.set(datasetName, {
          id: datasetName,
          name: 'Wine Quality Red',
          count: 0,
          files: []
        });
      }
      const dataset = datasets.get(datasetName);
      dataset.count++;
      if (viz.name) dataset.files.push(viz.name);
    }
    
    // Pattern 3: Extraire le nom avant les suffixes communs
    const suffixPatterns = [
      '_feature_importance',
      '_correlation',
      '_distribution',
      '_comparison',
      '_predictions',
      '_residuals',
      '_training_history',
      '_tree_data',
      '_feature_importance.png',
      '.png',
      '.jpg',
      '.json'
    ];
    
    let cleanName = name;
    suffixPatterns.forEach(suffix => {
      cleanName = cleanName.replace(suffix, '');
    });
    
    // Si le nom nettoyé a une longueur raisonnable et contient des underscores
    if (cleanName.length >= 5 && cleanName.length <= 50 && cleanName.includes('_')) {
      // Vérifier s'il ressemble à un nom de dataset
      const parts = cleanName.split('_');
      if (parts.length >= 2 && parts.every(part => part.length > 2)) {
        const possibleDataset = cleanName;
        if (!datasets.has(possibleDataset)) {
          datasets.set(possibleDataset, {
            id: possibleDataset,
            name: possibleDataset.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()),
            count: 0,
            files: []
          });
        }
        const dataset = datasets.get(possibleDataset);
        dataset.count++;
        if (viz.name) dataset.files.push(viz.name);
      }
    }
  });
  
  // Filtrer pour ne garder que les datasets avec plusieurs fichiers
  const filteredDatasets = Array.from(datasets.values())
    .filter(dataset => dataset.count >= 2) // Au moins 2 fichiers pour être considéré
    .sort((a, b) => b.count - a.count);
  
  return filteredDatasets;
};

  // Fonction pour créer une image de fallback locale
  const createFallbackImage = (text, type = 'default') => {
    const canvas = document.createElement('canvas');
    canvas.width = 300;
    canvas.height = 200;
    const ctx = canvas.getContext('2d');
    
    // Couleur de fond selon le type
    const bgColors = {
      feature: '#e3f2fd',
      distribution: '#f3e5f5',
      correlation: '#e8f5e8',
      comparison: '#fff3e0',
      performance: '#fce4ec',
      training: '#e8eaf6',
      default: '#f5f5f5'
    };
    
    ctx.fillStyle = bgColors[type] || bgColors.default;
    ctx.fillRect(0, 0, 300, 200);
    
    ctx.strokeStyle = '#ddd';
    ctx.lineWidth = 1;
    ctx.strokeRect(0, 0, 300, 200);
    
    // Icône selon le type
    const icons = {
      feature: '📊',
      distribution: '📈',
      correlation: '🔗',
      comparison: '⚖️',
      performance: '🏆',
      training: '⚙️',
      default: '📊'
    };
    
    ctx.fillStyle = '#666';
    ctx.font = '48px Arial';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(icons[type] || icons.default, 150, 60);
    
    // Texte
    ctx.font = '14px Arial, sans-serif';
    const maxLength = 30;
    const displayText = text.length > maxLength ? 
      text.substring(0, maxLength) + '...' : text;
    
    // Ajuster la taille du texte si nécessaire
    let fontSize = 14;
    if (displayText.length > 25) fontSize = 12;
    if (displayText.length > 40) fontSize = 10;
    
    ctx.font = `${fontSize}px Arial, sans-serif`;
    ctx.fillText(displayText, 150, 120);
    
    // Type en bas
    ctx.font = '10px Arial, sans-serif';
    ctx.fillStyle = '#999';
    ctx.fillText(type.toUpperCase(), 150, 180);
    
    return canvas.toDataURL('image/png');
  };

 const loadData = useCallback(async () => {
  try {
    setLoading(true);
    setError('');
    
    // Charger les données avec gestion d'erreur
    let vizData = { visualizations: [], count: 0 };
    let modelsData = { models: [], total_models: 0 };
    
    try {
      vizData = await getVisualizations(sessionId);
    } catch (vizErr) {
      console.warn('Erreur lors du chargement des visualisations:', vizErr);
      // Continuer même si les visualisations échouent
    }
    
    try {
      modelsData = await getModels(sessionId);
    } catch (modelsErr) {
      console.warn('Erreur lors du chargement des modèles:', modelsErr);
      // Continuer même si les modèles échouent
    }
    
    // Transformer les URLs pour utiliser le backend local
    const transformedViz = (vizData.visualizations || []).map(viz => ({
      ...viz,
      id: viz.id || viz.name || Math.random().toString(36).substr(2, 9),
      url: viz.url || (viz.name ? `${API_BASE}/api/visualization-file/${viz.name}` : ''),
      timestamp: viz.timestamp || new Date().toISOString(),
      type: getVizType(viz.name)
    }));
    
    // Trier les visualisations
    const sortedViz = sortVisualizations(transformedViz, sortBy);
    
    setVisualizations(sortedViz);
    setModels(modelsData.models || []);
    
    if (modelsData.models.length > 0) {
      setSelectedModel(modelsData.models[0].model_id);
    }
    
  } catch (err) {
    console.error('Erreur générale lors du chargement des données:', err);
    setError(err.message || 'Erreur lors du chargement des données');
    setSnackbar({
      open: true,
      message: 'Erreur lors du chargement des données',
      severity: 'error'
    });
  } finally {
    setLoading(false);
  }
}, [sessionId, sortBy]);


  // Trier les visualisations
  const sortVisualizations = (vizArray, sortMethod) => {
    const sorted = [...vizArray];
    
    switch (sortMethod) {
      case 'name':
        return sorted.sort((a, b) => a.name.localeCompare(b.name));
      case 'type':
        return sorted.sort((a, b) => a.type.localeCompare(b.type));
      case 'size':
        // Trier par taille (si disponible)
        return sorted.sort((a, b) => (b.size || 0) - (a.size || 0));
      case 'date':
      default:
        // Trier par date (plus récent d'abord)
        return sorted.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
    }
  };

  // Charger au montage
  useEffect(() => {
    loadData();
  }, [loadData]);

  // Nouvelle fonction pour générer toutes les visualisations
  const handleGenerateAllVisualizations = async () => {
    try {
      setGenerating(true);
      const response = await generateAllVisualizations(sessionId);
      
      setSnackbar({
        open: true,
        message: response.message || 'Génération lancée avec succès',
        severity: 'success'
      });
      
      // Recharger après un délai
      setTimeout(() => {
        loadData();
      }, 5000);
      
    } catch (err) {
      setSnackbar({
        open: true,
        message: `Erreur: ${err.message}`,
        severity: 'error'
      });
    } finally {
      setGenerating(false);
    }
  };

  // Afficher les types de visualisations
  const handleShowVisualizationTypes = async () => {
    try {
      const response = await getVisualizationTypes(sessionId);
      setVizTypes(response.visualization_types || []);
      setVizTypesDialogOpen(true);
    } catch (err) {
      setSnackbar({
        open: true,
        message: `Erreur: ${err.message}`,
        severity: 'error'
      });
    }
  };

  // Générer des comparaisons
  const handleGenerateComparison = async () => {
    try {
      setGenerating(true);
      const response = await generateComparisonVisualizations(sessionId);
      
      setSnackbar({
        open: true,
        message: response.message || 'Comparaisons générées avec succès',
        severity: 'success'
      });
      
      // Recharger après un délai
      setTimeout(() => {
        loadData();
      }, 3000);
      
    } catch (err) {
      setSnackbar({
        open: true,
        message: `Erreur: ${err.message}`,
        severity: 'error'
      });
    } finally {
      setGenerating(false);
    }
  };

  // Forcer la génération pour un modèle spécifique
  const handleForceGenerateForModel = async (modelId) => {
    try {
      setGenerating(true);
      const response = await forceGenerateVisualizations(sessionId, modelId);
      
      setSnackbar({
        open: true,
        message: response.message || 'Génération lancée pour le modèle',
        severity: 'success'
      });
      
      // Recharger après un délai
      setTimeout(() => {
        loadData();
      }, 3000);
      
    } catch (err) {
      setSnackbar({
        open: true,
        message: `Erreur: ${err.message}`,
        severity: 'error'
      });
    } finally {
      setGenerating(false);
    }
  };

  // Obtenir la configuration RLT
  const handleGetRLTConfig = async () => {
    try {
      const response = await getRLTConfig(sessionId);
      setRltConfig(response);
      setRltConfigDialogOpen(true);
    } catch (err) {
      setSnackbar({
        open: true,
        message: `Erreur: ${err.message}`,
        severity: 'error'
      });
    }
  };

  // Debug du modèle RLT
  const handleDebugRLT = async () => {
    try {
      const response = await debugRLTModel(sessionId);
      setDebugInfo(response);
      setDebugDialogOpen(true);
    } catch (err) {
      setSnackbar({
        open: true,
        message: `Erreur: ${err.message}`,
        severity: 'error'
      });
    }
  };

 // Charger les données d'entraînement pour le Training Player
const loadTrainingData = async (datasetName) => {
  try {
    setLoadingTraining(true);
    setLoadingDatasets(true);  // <-- AJOUTEZ CECI
    setSelectedDataset(datasetName);
    console.log(`Loading training data for dataset: ${datasetName}`);
    
    // Utiliser la nouvelle fonction pour charger les données
    const datasetData = await loadDatasetData(sessionId, datasetName);
    
    console.log('Dataset data loaded:', datasetData);
    
    if (datasetData.success) {
      setTrainingHistory(datasetData.history);
      setTreeData(datasetData.treeData);
      setTrainingDialogOpen(true);
      
      setSnackbar({
        open: true,
        message: `Training Player chargé pour ${datasetName}`,
        severity: 'success'
      });
    } else {
      throw new Error('Failed to load dataset data');
    }
    
  } catch (err) {
    console.error('Erreur lors du chargement des données d\'entraînement:', err);
    
    // Essayer avec les chemins par défaut
    try {
      console.log('Trying default paths...');
      
      const [historyData, treeData] = await Promise.all([
        getRLTHistory(sessionId),
        getRLTTreeData(sessionId)
      ]);
      
      setTrainingHistory(historyData.history || historyData);
      setTreeData(treeData?.tree_data || treeData);
      setTrainingDialogOpen(true);
      
      setSnackbar({
        open: true,
        message: `Training Player chargé (version par défaut)`,
        severity: 'warning'
      });
    } catch (fallbackError) {
      setSnackbar({
        open: true,
        message: `Impossible de charger les données d'entraînement: ${err.message}`,
        severity: 'error'
      });
    }
  } finally {
    setLoadingTraining(false);
    setLoadingDatasets(false);  // <-- AJOUTEZ CECI
  }
};

  // Gérer l'expansion des catégories
  const handleToggleCategory = (category) => {
    setExpandedCategories(prev => ({
      ...prev,
      [category]: !prev[category]
    }));
  };

  // Obtenir le type de visualisation
  const getVizType = (name) => {
    const nameLower = name.toLowerCase();
    if (nameLower.includes('feature_importance')) return 'feature';
    if (nameLower.includes('target_distribution')) return 'distribution';
    if (nameLower.includes('correlation')) return 'correlation';
    if (nameLower.includes('comparison') || nameLower.includes('benchmark')) return 'comparison';
    if (nameLower.includes('predictions_vs_real')) return 'performance';
    if (nameLower.includes('residuals')) return 'performance';
    if (nameLower.includes('confusion_matrix')) return 'performance';
    if (nameLower.includes('training_progress')) return 'training';
    if (nameLower.includes('node_distribution')) return 'training';
    if (nameLower.includes('heatmap')) return 'performance';
    if (nameLower.includes('radar')) return 'comparison';
    if (nameLower.includes('ranking')) return 'performance';
    if (nameLower.includes('table')) return 'summary';
    return 'other';
  };

  // Grouper les visualisations par type
  const groupVisualizationsByType = () => {
    const groups = {
      feature: { name: 'Features Importance', icon: <BarChartIcon />, count: 0, viz: [] },
      distribution: { name: 'Distributions', icon: <PieChartIcon />, count: 0, viz: [] },
      correlation: { name: 'Correlations', icon: <TimelineIcon />, count: 0, viz: [] },
      comparison: { name: 'Comparaisons', icon: <CompareIcon />, count: 0, viz: [] },
      performance: { name: 'Performances', icon: <ShowChartIcon />, count: 0, viz: [] },
      training: { name: 'Entraînement', icon: <PlayCircleIcon />, count: 0, viz: [] },
      summary: { name: 'Résumés', icon: <InsightsIcon />, count: 0, viz: [] },
      other: { name: 'Autres', icon: <ImageIcon />, count: 0, viz: [] }
    };
    
    visualizations.forEach(viz => {
      const type = viz.type || getVizType(viz.name);
      if (groups[type]) {
        groups[type].count++;
        groups[type].viz.push(viz);
      }
    });
    
    // Filtrer les groupes vides
    return Object.entries(groups)
      .filter(([_, group]) => group.count > 0)
      .reduce((acc, [key, group]) => ({ ...acc, [key]: group }), {});
  };

  // Filtrer les visualisations par recherche
  const filteredVisualizations = visualizations.filter(viz => {
    if (!searchTerm) return true;
    
    const searchLower = searchTerm.toLowerCase();
    return (
      viz.name.toLowerCase().includes(searchLower) ||
      viz.type.toLowerCase().includes(searchLower) ||
      (viz.tags && viz.tags.some(tag => tag.toLowerCase().includes(searchLower)))
    );
  });

  // Formater le nom de la visualisation
  const formatVizName = (name) => {
    return name
      .replace(/_/g, ' ')
      .replace('.png', '')
      .replace('.jpg', '')
      .replace('.jpeg', '')
      .replace('.svg', '')
      .replace(/\b\w/g, l => l.toUpperCase());
  };

  // Obtenir la couleur pour le type
  const getTypeColor = (type) => {
    const colors = {
      feature: '#2196f3',
      distribution: '#9c27b0',
      correlation: '#4caf50',
      comparison: '#ff9800',
      performance: '#f44336',
      training: '#673ab7',
      summary: '#009688',
      other: '#757575'
    };
    return colors[type] || colors.other;
  };

  // Obtenir l'icône pour le type
  const getTypeIcon = (type) => {
    const icons = {
      feature: <BarChartIcon />,
      distribution: <PieChartIcon />,
      correlation: <TimelineIcon />,
      comparison: <CompareIcon />,
      performance: <ShowChartIcon />,
      training: <PlayCircleIcon />,
      summary: <InsightsIcon />,
      other: <ImageIcon />
    };
    return icons[type] || icons.other;
  };

  // Télécharger une visualisation
  const handleDownloadVisualization = async (viz) => {
    try {
      const blob = await getVisualizationFile(viz.name);
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = viz.name;
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
      
      setSnackbar({
        open: true,
        message: `Téléchargement de "${formatVizName(viz.name)}" réussi`,
        severity: 'success'
      });
    } catch (err) {
      console.error('Erreur lors du téléchargement:', err);
      setSnackbar({
        open: true,
        message: `Erreur lors du téléchargement: ${err.message}`,
        severity: 'error'
      });
    }
  };

  const handleCloseSnackbar = () => {
    setSnackbar({ ...snackbar, open: false });
  };

  const availableDatasets = detectAvailableDatasets();
  const groupedViz = groupVisualizationsByType();

  if (loading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '50vh' }}>
        <LoadingSpinner message="Chargement des visualisations..." />
      </Box>
    );
  }

  if (error) {
    return (
      <Box sx={{ p: 3 }}>
        <ErrorAlert error={error} onRetry={loadData} />
      </Box>
    );
  }

  return (
    <Box sx={{ p: 3 }}>
      {/* Header avec bouton Check Training */}
      <Box sx={{ mb: 4 }}>
        <Box sx={{ 
          display: 'flex', 
          justifyContent: 'space-between', 
          alignItems: 'flex-start', 
          flexWrap: 'wrap', 
          gap: 2 
        }}>
          <Box>
            <Typography variant="h4" fontWeight={600} gutterBottom>
              Tableau de Bord des Visualisations
            </Typography>
            <Typography variant="body1" color="text.secondary">
              Explorez les performances des modèles et les insights du dataset
            </Typography>
          </Box>
          
          <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
            {/* Bouton Check Training avec menu si plusieurs datasets */}
            {availableDatasets.length > 0 && (
              <>
               <Button
  variant="contained"
  color="secondary"
  startIcon={<PlayCircleIcon />}
  onClick={(e) => setAnchorEl(e.currentTarget)}
  disabled={loadingTraining || loadingDatasets || availableDatasets.length === 0}
>
  {loadingTraining ? 'Chargement...' : 'Training Player'}
  {availableDatasets.length > 0 && (
    <Badge 
      badgeContent={availableDatasets.length} 
      color="primary"
      sx={{ ml: 1 }}
    >
      <ArrowRightIcon />
    </Badge>
  )}
</Button>

{/* Menu des datasets */}
<Menu
  anchorEl={anchorEl}
  open={Boolean(anchorEl)}
  onClose={() => setAnchorEl(null)}
  PaperProps={{
    sx: { 
      maxHeight: 400,
      minWidth: 250
    }
  }}
>
  <MenuItem disabled sx={{ backgroundColor: 'action.hover' }}>
    <ListItemIcon>
      <FolderIcon fontSize="small" />
    </ListItemIcon>
    <ListItemText 
      primary="Sélectionner un dataset" 
      secondary={availableDatasets.length === 0 ? 'Aucun dataset détecté' : `${availableDatasets.length} dataset(s)`}
    />
  </MenuItem>
  <Divider />
  
  {loadingDatasets ? (
    <MenuItem disabled>
      <ListItemIcon>
        <CircularProgress size={20} />
      </ListItemIcon>
      <ListItemText primary="Chargement des datasets..." />
    </MenuItem>
  ) : availableDatasets.length === 0 ? (
    <MenuItem disabled>
      <ListItemIcon>
        <WarningIcon fontSize="small" color="warning" />
      </ListItemIcon>
      <ListItemText 
        primary="Aucun dataset détecté" 
        secondary="Entraînez un modèle pour générer des données"
      />
    </MenuItem>
  ) : (
    availableDatasets.map((dataset) => (
      <MenuItem 
        key={dataset.id}
        onClick={() => {
          setAnchorEl(null);
          loadTrainingData(dataset.id);
        }}
        sx={{ 
          textTransform: 'capitalize',
          '&:hover': {
            backgroundColor: 'action.hover'
          }
        }}
      >
        <ListItemIcon>
          <PlayCircleIcon fontSize="small" color="secondary" />
        </ListItemIcon>
        <ListItemText 
          primary={
            <Typography variant="body2" fontWeight={500}>
              {dataset.name}
            </Typography>
          }
          secondary={
            <Typography variant="caption" color="text.secondary">
              {dataset.count} fichier(s)
              {dataset.files && dataset.files.length > 0 && 
                ` • ${dataset.files[0].substring(0, 20)}...`
              }
            </Typography>
          }
        />
        <Chip 
          label={dataset.id}
          size="small"
          sx={{ 
            ml: 1,
            fontSize: '0.6rem',
            height: 20
          }}
        />
      </MenuItem>
    ))
  )}
</Menu>

              </>
            )}
            
            <Button
              variant="contained"
              color="primary"
              startIcon={generating ? <CircularProgress size={20} color="inherit" /> : <AutoAwesomeIcon />}
              onClick={handleGenerateAllVisualizations}
              disabled={generating}
            >
              {generating ? 'Génération...' : 'Générer tout'}
            </Button>
            
            <Button
              variant="outlined"
              startIcon={<CategoryIcon />}
              onClick={handleShowVisualizationTypes}
            >
              Types
            </Button>
            
            <Button
              variant="outlined"
              startIcon={<CompareIcon />}
              onClick={handleGenerateComparison}
              disabled={generating}
            >
              Comparaisons
            </Button>
            
            <Tooltip title="Actualiser">
              <IconButton onClick={loadData} disabled={loading}>
                <RefreshIcon />
              </IconButton>
            </Tooltip>
            
            <Button
              variant="outlined"
              startIcon={<FolderIcon />}
              onClick={() => setDataStructureDialogOpen(true)}
            >
              Structure
            </Button>
          </Box>
        </Box>
      </Box>

      {/* Barre de recherche et filtres */}
      <Paper sx={{ p: 2, mb: 3 }}>
        <Stack direction="row" spacing={2} alignItems="center">
          <TextField
            size="small"
            placeholder="Rechercher des visualisations..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
            InputProps={{
              startAdornment: <SearchIcon color="action" sx={{ mr: 1 }} />
            }}
            sx={{ flexGrow: 1 }}
          />
          
          <FormControl size="small" sx={{ minWidth: 150 }}>
            <InputLabel>Trier par</InputLabel>
            <Select
              value={sortBy}
              label="Trier par"
              onChange={(e) => setSortBy(e.target.value)}
            >
              <MenuItem value="date">Date (récent)</MenuItem>
              <MenuItem value="name">Nom (A-Z)</MenuItem>
              <MenuItem value="type">Type</MenuItem>
            </Select>
          </FormControl>
          
          <Tooltip title="Filtrer par catégorie">
            <IconButton>
              <FilterIcon />
            </IconButton>
          </Tooltip>
        </Stack>
      </Paper>

      {/* Statistiques */}
      <Grid container spacing={2} sx={{ mb: 3 }}>
        <Grid item xs={6} sm={4} md={2}>
          <Card>
            <CardContent sx={{ textAlign: 'center', py: 2 }}>
              <Typography variant="h4" color="primary">
                {visualizations.length}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Visualisations
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        
        <Grid item xs={6} sm={4} md={2}>
          <Card>
            <CardContent sx={{ textAlign: 'center', py: 2 }}>
              <Typography variant="h4" color="secondary">
                {models.length}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Modèles
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        
        {Object.entries(groupedViz).map(([type, group], index) => (
          <Grid item xs={6} sm={4} md={2} key={type}>
            <Card>
              <CardContent sx={{ textAlign: 'center', py: 2 }}>
                <Typography variant="h4" sx={{ color: getTypeColor(type) }}>
                  {group.count}
                </Typography>
                <Typography variant="body2" color="text.secondary">
                  {group.name}
                </Typography>
              </CardContent>
            </Card>
          </Grid>
        ))}
      </Grid>

      {/* Vue par catégories */}
      <Paper sx={{ p: 3, mb: 3 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 2 }}>
          <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <CategoryIcon /> Visualisations par Catégorie
          </Typography>
          <Chip 
            label={`${filteredVisualizations.length} résultat(s)`}
            color="primary"
            variant="outlined"
          />
        </Box>
        
        {Object.entries(groupedViz).map(([type, group]) => (
          <Card key={type} sx={{ mb: 2 }}>
            <CardActionArea onClick={() => handleToggleCategory(type)}>
              <CardContent>
                <Box sx={{ 
                  display: 'flex', 
                  alignItems: 'center', 
                  justifyContent: 'space-between',
                  cursor: 'pointer',
                  '&:hover': { backgroundColor: alpha(getTypeColor(type), 0.04) }
                }}>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
                    <Avatar sx={{ 
                      bgcolor: alpha(getTypeColor(type), 0.1),
                      color: getTypeColor(type)
                    }}>
                      {getTypeIcon(type)}
                    </Avatar>
                    <Box>
                      <Typography variant="subtitle1" fontWeight={600}>
                        {group.name}
                      </Typography>
                      <Typography variant="caption" color="text.secondary">
                        {group.count} visualisation(s)
                      </Typography>
                    </Box>
                  </Box>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    <Chip 
                      label={type}
                      size="small"
                      sx={{ 
                        bgcolor: alpha(getTypeColor(type), 0.1),
                        color: getTypeColor(type)
                      }}
                    />
                    {expandedCategories[type] ? <ExpandLessIcon /> : <ExpandMoreIcon />}
                  </Box>
                </Box>
              </CardContent>
            </CardActionArea>
            
            <Collapse in={expandedCategories[type]}>
              <Box sx={{ p: 2, pt: 0 }}>
                {group.viz.filter(v => 
                  filteredVisualizations.some(fv => fv.id === v.id)
                ).length === 0 ? (
                  <Typography color="text.secondary" sx={{ textAlign: 'center', py: 3 }}>
                    Aucune visualisation dans cette catégorie
                  </Typography>
                ) : (
                  <Grid container spacing={2}>
                    {group.viz
                      .filter(v => filteredVisualizations.some(fv => fv.id === v.id))
                      .slice(0, 6)
                      .map((viz) => (
                        <Grid item xs={12} sm={6} md={4} key={viz.id}>
                          <Card variant="outlined">
                            <Box sx={{ p: 2 }}>
                              <img 
                                src={viz.url} 
                                alt={viz.name}
                                style={{ 
                                  width: '100%',
                                  height: 150,
                                  objectFit: 'cover',
                                  borderRadius: 8
                                }}
                                onError={(e) => {
                                  e.target.onerror = null;
                                  e.target.src = createFallbackImage(viz.name, type);
                                }}
                              />
                              <Box sx={{ mt: 1.5 }}>
                                <Typography variant="body2" noWrap>
                                  {formatVizName(viz.name)}
                                </Typography>
                                <Box sx={{ display: 'flex', justifyContent: 'space-between', mt: 1 }}>
                                  <Button
                                    size="small"
                                    startIcon={<FullscreenIcon />}
                                    onClick={() => window.open(viz.url, '_blank')}
                                  >
                                    Voir
                                  </Button>
                                  <Button
                                    size="small"
                                    startIcon={<DownloadIcon />}
                                    onClick={() => handleDownloadVisualization(viz)}
                                  >
                                    Télécharger
                                  </Button>
                                </Box>
                              </Box>
                            </Box>
                          </Card>
                        </Grid>
                    ))}
                    
                    {group.viz.filter(v => 
                      filteredVisualizations.some(fv => fv.id === v.id)
                    ).length > 6 && (
                      <Grid item xs={12}>
                        <Box sx={{ textAlign: 'center', mt: 2 }}>
                          <Button 
                            variant="text"
                            endIcon={<ArrowRightIcon />}
                            onClick={() => {
                              setActiveTab(0);
                              setSelectedVizCategory(type);
                            }}
                          >
                            Voir toutes les {group.count} visualisations {group.name.toLowerCase()}
                          </Button>
                        </Box>
                      </Grid>
                    )}
                  </Grid>
                )}
              </Box>
            </Collapse>
          </Card>
        ))}
        
        {Object.keys(groupedViz).length === 0 && (
          <Box sx={{ textAlign: 'center', py: 8 }}>
            <ImageIcon sx={{ fontSize: 60, color: 'text.secondary', mb: 2 }} />
            <Typography variant="h6" color="text.secondary" gutterBottom>
              Aucune visualisation disponible
            </Typography>
            <Typography variant="body2" color="text.secondary" paragraph>
              Entraînez un modèle pour générer des visualisations
            </Typography>
            <Button
              variant="contained"
              onClick={() => window.location.href = `/train/${sessionId}`}
              startIcon={<AutoAwesomeIcon />}
            >
              Entraîner un Modèle
            </Button>
          </Box>
        )}
      </Paper>

      {/* Section modèles */}
      {models.length > 0 && (
        <Paper sx={{ p: 3, mb: 3 }}>
          <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <ShowChartIcon /> Performances par Modèle
          </Typography>
          
          <FormControl fullWidth sx={{ mb: 3 }}>
            <InputLabel>Sélectionner un Modèle</InputLabel>
            <Select
              value={selectedModel}
              label="Sélectionner un Modèle"
              onChange={(e) => setSelectedModel(e.target.value)}
            >
              {models.map(model => (
                <MenuItem key={model.model_id} value={model.model_id}>
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    {model.type === 'RLT' ? 
                      <AutoAwesomeIcon color="primary" fontSize="small" /> : 
                      <BarChartIcon color="secondary" fontSize="small" />
                    }
                    <Box>
                      <Typography variant="body2">{model.name}</Typography>
                      <Typography variant="caption" color="text.secondary">
                        {model.type} • CV: {model.metrics?.cv_mean?.toFixed(3) || 'N/A'}
                      </Typography>
                    </Box>
                  </Box>
                </MenuItem>
              ))}
            </Select>
          </FormControl>
          
          {selectedModel && (
            <Grid container spacing={3}>
              <Grid item xs={12} md={4}>
                <Card>
                  <CardContent>
                    <Typography variant="subtitle1" gutterBottom>
                      Actions du Modèle
                    </Typography>
                    <Button
                      fullWidth
                      variant="contained"
                      sx={{ mb: 1 }}
                      onClick={() => handleForceGenerateForModel(selectedModel)}
                      disabled={generating}
                      startIcon={generating ? <CircularProgress size={20} /> : <AutoAwesomeIcon />}
                    >
                      {generating ? 'Génération...' : 'Générer Visualisations'}
                    </Button>
                    <Button
                      fullWidth
                      variant="outlined"
                      startIcon={<InfoIcon />}
                      onClick={() => {
                        const model = models.find(m => m.model_id === selectedModel);
                        if (model) {
                          setSnackbar({
                            open: true,
                            message: `Modèle: ${model.name}, Type: ${model.type}, Métriques chargées`,
                            severity: 'info'
                          });
                        }
                      }}
                    >
                      Voir Détails
                    </Button>
                  </CardContent>
                </Card>
              </Grid>
              
              <Grid item xs={12} md={8}>
                <Card>
                  <CardContent>
                    <Typography variant="subtitle1" gutterBottom>
                      Visualisations du Modèle
                    </Typography>
                    {visualizations.filter(v => 
                      v.name.includes(selectedModel) || 
                      v.name.includes(models.find(m => m.model_id === selectedModel)?.name || '')
                    ).length > 0 ? (
                      <Grid container spacing={2}>
                        {visualizations
                          .filter(v => 
                            v.name.includes(selectedModel) || 
                            v.name.includes(models.find(m => m.model_id === selectedModel)?.name || '')
                          )
                          .slice(0, 3)
                          .map(viz => (
                            <Grid item xs={12} sm={6} md={4} key={viz.id}>
                              <Card variant="outlined">
                                <CardContent sx={{ p: 1.5 }}>
                                  <img 
                                    src={viz.url} 
                                    alt={viz.name}
                                    style={{ 
                                      width: '100%',
                                      height: 100,
                                      objectFit: 'cover',
                                      borderRadius: 4
                                    }}
                                  />
                                  <Typography variant="caption" noWrap>
                                    {formatVizName(viz.name)}
                                  </Typography>
                                </CardContent>
                              </Card>
                            </Grid>
                          ))
                        }
                      </Grid>
                    ) : (
                      <Typography color="text.secondary" sx={{ textAlign: 'center', py: 3 }}>
                        Aucune visualisation spécifique à ce modèle
                      </Typography>
                    )}
                  </CardContent>
                </Card>
              </Grid>
            </Grid>
          )}
        </Paper>
      )}

      {/* Dialog pour les types de visualisations */}
      <Dialog
        open={vizTypesDialogOpen}
        onClose={() => setVizTypesDialogOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>Types de Visualisations Disponibles</DialogTitle>
        <DialogContent>
          {vizTypes.length > 0 ? (
            <List>
              {vizTypes.map((category, idx) => (
                <React.Fragment key={idx}>
                  <ListItem>
                    <ListItemIcon>
                      <CategoryIcon color="primary" />
                    </ListItemIcon>
                    <ListItemText
                      primary={category.category?.toUpperCase() || 'Catégorie'}
                      secondary={`${category.visualizations?.length || 0} visualisation(s)`}
                    />
                  </ListItem>
                  <Divider />
                  {category.visualizations?.map((viz, vizIdx) => (
                    <ListItem key={vizIdx}>
                      <ListItemIcon>
                        {getTypeIcon(viz.type?.toLowerCase() || 'other')}
                      </ListItemIcon>
                      <ListItemText
                        primary={viz.type || 'Visualisation'}
                        secondary={viz.name || 'Sans nom'}
                      />
                      <IconButton 
                        size="small"
                        onClick={() => window.open(viz.url, '_blank')}
                      >
                        <FullscreenIcon />
                      </IconButton>
                    </ListItem>
                  ))}
                </React.Fragment>
              ))}
            </List>
          ) : (
            <Typography color="text.secondary" sx={{ textAlign: 'center', py: 3 }}>
              Aucun type de visualisation disponible
            </Typography>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setVizTypesDialogOpen(false)}>Fermer</Button>
        </DialogActions>
      </Dialog>

      {/* Dialog pour la configuration RLT */}
      <Dialog
        open={rltConfigDialogOpen}
        onClose={() => setRltConfigDialogOpen(false)}
        maxWidth="sm"
        fullWidth
      >
        <DialogTitle>Configuration RLT</DialogTitle>
        <DialogContent>
          {rltConfig ? (
            <Box sx={{ mt: 2 }}>
              <Typography variant="subtitle2" gutterBottom color="primary">
                Paramètres de Configuration:
              </Typography>
              <List dense>
                {Object.entries(rltConfig.config || {}).map(([key, value]) => (
                  <ListItem key={key} sx={{ py: 0.5 }}>
                    <ListItemText
                      primary={
                        <Typography variant="body2" fontWeight={500}>
                          {key.replace(/_/g, ' ')}
                        </Typography>
                      }
                      secondary={
                        <Typography variant="body2" color="text.secondary">
                          {typeof value === 'object' ? JSON.stringify(value) : String(value)}
                        </Typography>
                      }
                    />
                  </ListItem>
                ))}
              </List>
            </Box>
          ) : (
            <Typography color="text.secondary" sx={{ textAlign: 'center', py: 3 }}>
              Chargement de la configuration...
            </Typography>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setRltConfigDialogOpen(false)}>Fermer</Button>
        </DialogActions>
      </Dialog>

      {/* Dialog pour la structure des données */}
      <Dialog
        open={dataStructureDialogOpen}
        onClose={() => setDataStructureDialogOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>Structure des Données</DialogTitle>
        <DialogContent>
          {dataStructure ? (
            <Box sx={{ mt: 2 }}>
              {dataStructure.data && Object.entries(dataStructure.data).map(([category, items]) => (
                <Box key={category} sx={{ mb: 3 }}>
                  <Typography variant="subtitle1" gutterBottom color="primary" sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                    <FolderIcon fontSize="small" />
                    {category}
                    <Chip 
                      label={Array.isArray(items) ? items.length : Object.keys(items).length} 
                      size="small" 
                      color="primary" 
                      variant="outlined"
                    />
                  </Typography>
                  
                  {Array.isArray(items) ? (
                    <List dense>
                      {items.map((item, idx) => (
                        <ListItem key={idx}>
                          <ListItemText
                            primary={item.name || item}
                            secondary={typeof item === 'object' ? JSON.stringify(item) : null}
                          />
                        </ListItem>
                      ))}
                    </List>
                  ) : (
                    <Typography variant="body2" color="text.secondary">
                      {JSON.stringify(items, null, 2)}
                    </Typography>
                  )}
                  <Divider sx={{ mt: 2 }} />
                </Box>
              ))}
            </Box>
          ) : (
            <Typography color="text.secondary" sx={{ textAlign: 'center', py: 3 }}>
              Chargement de la structure des données...
            </Typography>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDataStructureDialogOpen(false)}>Fermer</Button>
        </DialogActions>
      </Dialog>

      {/* Dialog pour le debug RLT */}
      <Dialog
        open={debugDialogOpen}
        onClose={() => setDebugDialogOpen(false)}
        maxWidth="lg"
        fullWidth
      >
        <DialogTitle>Debug RLT Model</DialogTitle>
        <DialogContent>
          {debugInfo ? (
            <Box sx={{ mt: 2 }}>
              <pre style={{ 
                backgroundColor: '#f5f5f5', 
                padding: '16px', 
                borderRadius: '4px',
                overflow: 'auto',
                maxHeight: '400px',
                fontSize: '12px'
              }}>
                {JSON.stringify(debugInfo, null, 2)}
              </pre>
            </Box>
          ) : (
            <Typography color="text.secondary" sx={{ textAlign: 'center', py: 3 }}>
              Chargement des informations de debug...
            </Typography>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDebugDialogOpen(false)}>Fermer</Button>
        </DialogActions>
      </Dialog>

      {/* Dialog pour le Training Player */}
      <Dialog
        open={trainingDialogOpen}
        onClose={() => setTrainingDialogOpen(false)}
        maxWidth="xl"
        fullWidth
        PaperProps={{
          style: {
            height: '90vh',
            maxHeight: '900px',
            margin: '20px'
          }
        }}
      >
        <DialogTitle sx={{ 
          display: 'flex', 
          justifyContent: 'space-between', 
          alignItems: 'center',
          backgroundColor: '#f5f5f5',
          borderBottom: '1px solid #e0e0e0',
          py: 2,
          px: 3
        }}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
            <PlayCircleIcon color="secondary" />
            <Box>
              <Typography variant="h6" fontWeight={600}>
                Training Player
              </Typography>
              <Typography variant="body2" color="text.secondary">
                {selectedDataset.replace(/_/g, ' ')} - Visualisation étape par étape
              </Typography>
            </Box>
          </Box>
          <IconButton 
            onClick={() => setTrainingDialogOpen(false)}
            size="small"
          >
            <CloseIcon />
          </IconButton>
        </DialogTitle>
        
        <DialogContent sx={{ p: 0, position: 'relative', height: 'calc(100% - 130px)' }}>
          {trainingHistory ? (
            <Box sx={{ height: '100%', width: '100%' }}>
              <TrainingPlayer 
                history={trainingHistory} 
                datasetName={selectedDataset}
                treeData={treeData}
              />
            </Box>
          ) : loadingTraining ? (
            <Box sx={{ 
              display: 'flex', 
              justifyContent: 'center', 
              alignItems: 'center', 
              height: '100%' 
            }}>
              <LoadingSpinner message="Chargement du training player..." />
            </Box>
          ) : (
            <Box sx={{ 
              display: 'flex', 
              justifyContent: 'center', 
              alignItems: 'center', 
              height: '100%' 
            }}>
              <Typography color="text.secondary">
                Aucune donnée d'entraînement disponible
              </Typography>
            </Box>
          )}
        </DialogContent>
        
        <DialogActions sx={{ 
          backgroundColor: '#f5f5f5',
          borderTop: '1px solid #e0e0e0',
          py: 2,
          px: 3
        }}>
          <Typography variant="body2" color="text.secondary" sx={{ flexGrow: 1 }}>
            {trainingHistory 
              ? `${trainingHistory.length} étapes d'entraînement` 
              : 'Chargement des données...'}
          </Typography>
          <Button 
            variant="outlined" 
            onClick={() => setTrainingDialogOpen(false)}
          >
            Fermer
          </Button>
        </DialogActions>
      </Dialog>

      {/* Snackbar pour les notifications */}
      <Snackbar
        open={snackbar.open}
        autoHideDuration={6000}
        onClose={handleCloseSnackbar}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }}
      >
        <Alert onClose={handleCloseSnackbar} severity={snackbar.severity} sx={{ width: '100%' }}>
          {snackbar.message}
        </Alert>
      </Snackbar>
    </Box>
  );
};

export default Visualizations;