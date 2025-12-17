import React, { useState, useEffect } from 'react';
import {
  Box,
  Paper,
  Typography,
  
 
  IconButton,
  Tooltip,
  CircularProgress,
  Alert,
  Button,
  Chip,
  Card,
  CardContent,
  Grid,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  TextField,
  InputAdornment,
  Accordion,
  AccordionSummary,
  AccordionDetails,
} from '@mui/material';

import TreeView from '@mui/lab/TreeView';
import TreeItem from '@mui/lab/TreeItem';

import {
  Folder as FolderIcon,
  InsertDriveFile as FileIcon,
  Image as ImageIcon,
  DataObject as JsonIcon,
  TableChart as TableIcon,
  Code as CodeIcon,
  Refresh as RefreshIcon,
  Visibility as ViewIcon,
  Download as DownloadIcon,
  Delete as DeleteIcon,
  Add as AddIcon,
  ExpandMore as ExpandMoreIcon,
  Search as SearchIcon,
  FolderOpen as FolderOpenIcon,
  Storage as StorageIcon,
} from '@mui/icons-material';
import api  from '../utils/api';
import { formatFileSize } from '../utils/formatters';

const DataExplorer = ({ sessionId }) => {
  const [structure, setStructure] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [searchTerm, setSearchTerm] = useState('');
  const [expanded, setExpanded] = useState(['datasets']);
  const [selectedFile, setSelectedFile] = useState(null);
  const [fileContent, setFileContent] = useState(null);
  const [previewOpen, setPreviewOpen] = useState(false);

  useEffect(() => {
    if (sessionId) {
      loadDataStructure();
    }
  }, [sessionId]);

  const loadDataStructure = async () => {
    try {
      setLoading(true);
      const data = await getDataStructure();

      setStructure(data.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleRefresh = () => {
    loadDataStructure();
  };

  const handleExpand = (event, nodeIds) => {
    setExpanded(nodeIds);
  };

  const handleFileSelect = async (file) => {
    setSelectedFile(file);
    
    // Si c'est une image, ouvrir directement la prévisualisation
    if (file.name.match(/\.(png|jpg|jpeg|gif)$/i)) {
      openFilePreview(file);
    } else if (file.name.endsWith('.json') || file.name.endsWith('.csv')) {
      // Pour les fichiers texte, charger le contenu
      try {
        const content = await loadFileContent(file);
        setFileContent(content);
        setPreviewOpen(true);
      } catch (err) {
        setError(err.message);
      }
    }
  };

  const loadFileContent = async (file) => {
    // Pour l'instant, on retourne des informations basiques
    // Dans une version réelle, on ferait un appel API pour lire le fichier
    return {
      type: file.type,
      name: file.name,
      size: file.size,
      lastModified: new Date().toISOString(),
      preview: `Contenu du fichier ${file.name}`,
    };
  };

  const openFilePreview = (file) => {
    // Pour les images, ouvrir dans une nouvelle fenêtre
    if (file.path) {
      window.open(`${api.API_BASE}/api/visualization-file/${file.name}`, '_blank');
    }
  };

  const handleDownloadFile = (file) => {
    // Logique de téléchargement
    console.log('Downloading:', file);
  };

  const renderTreeItems = (data, parentPath = '') => {
    if (!data) return null;

    return Object.entries(data).map(([key, value]) => {
      const nodeId = parentPath ? `${parentPath}.${key}` : key;
      
      if (Array.isArray(value)) {
        // C'est une liste de fichiers
        return (
          <TreeItem
            key={nodeId}
            nodeId={nodeId}
            label={
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <FolderIcon color="primary" />
                <Typography variant="body2">
                  {key.charAt(0).toUpperCase() + key.slice(1)}
                </Typography>
                <Chip label={value.length} size="small" />
              </Box>
            }
          >
            {value.map((file, index) => {
              const fileNodeId = `${nodeId}.file${index}`;
              let icon = <FileIcon />;
              
              if (file.name.match(/\.(png|jpg|jpeg|gif)$/i)) {
                icon = <ImageIcon color="secondary" />;
              } else if (file.name.endsWith('.json')) {
                icon = <JsonIcon color="warning" />;
              } else if (file.name.endsWith('.csv')) {
                icon = <TableIcon color="info" />;
              } else if (file.name.endsWith('.pkl')) {
                icon = <CodeIcon color="error" />;
              }

              return (
                <TreeItem
                  key={fileNodeId}
                  nodeId={fileNodeId}
                  label={
                    <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', width: '100%' }}>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                        {icon}
                        <Typography variant="body2">
                          {file.name}
                        </Typography>
                      </Box>
                      <Box sx={{ display: 'flex', gap: 0.5 }}>
                        <Tooltip title="View">
                          <IconButton
                            size="small"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleFileSelect(file);
                            }}
                          >
                            <ViewIcon fontSize="small" />
                          </IconButton>
                        </Tooltip>
                        <Tooltip title="Download">
                          <IconButton
                            size="small"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDownloadFile(file);
                            }}
                          >
                            <DownloadIcon fontSize="small" />
                          </IconButton>
                        </Tooltip>
                      </Box>
                    </Box>
                  }
                />
              );
            })}
          </TreeItem>
        );
      } else if (typeof value === 'object') {
        // C'est un sous-dossier
        return (
          <TreeItem
            key={nodeId}
            nodeId={nodeId}
            label={
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <FolderOpenIcon color="action" />
                <Typography variant="body2">
                  {key}
                </Typography>
              </Box>
            }
          >
            {renderTreeItems(value, nodeId)}
          </TreeItem>
        );
      }
      
      return null;
    });
  };

  if (loading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '300px' }}>
        <CircularProgress />
      </Box>
    );
  }

  if (error) {
    return (
      <Alert severity="error" sx={{ m: 2 }}>
        {error}
      </Alert>
    );
  }

  return (
    <Box>
      {/* Header */}
      <Box sx={{ mb: 3 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 2 }}>
          <Typography variant="h5" fontWeight={600}>
            Data Explorer
          </Typography>
          <Box sx={{ display: 'flex', gap: 1 }}>
            <TextField
              size="small"
              placeholder="Search files..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              InputProps={{
                startAdornment: (
                  <InputAdornment position="start">
                    <SearchIcon fontSize="small" />
                  </InputAdornment>
                ),
              }}
            />
            <Tooltip title="Refresh">
              <IconButton onClick={handleRefresh}>
                <RefreshIcon />
              </IconButton>
            </Tooltip>
          </Box>
        </Box>

        <Typography variant="body2" color="text.secondary">
          Explorez les datasets, modèles et visualisations générés
        </Typography>
      </Box>

      {/* Structure Overview */}
      <Grid container spacing={3} sx={{ mb: 3 }}>
        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent sx={{ textAlign: 'center' }}>
              <StorageIcon sx={{ fontSize: 40, color: 'primary.main', mb: 1 }} />
              <Typography variant="h4">
                {structure?.datasets?.length || 0}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Datasets
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent sx={{ textAlign: 'center' }}>
              <ImageIcon sx={{ fontSize: 40, color: 'secondary.main', mb: 1 }} />
              <Typography variant="h4">
                {structure?.visualisateur?.length || 0}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Visualizations
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent sx={{ textAlign: 'center' }}>
              <JsonIcon sx={{ fontSize: 40, color: 'warning.main', mb: 1 }} />
              <Typography variant="h4">
                {structure?.history?.length || 0}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                History Files
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={12} sm={6} md={3}>
          <Card>
            <CardContent sx={{ textAlign: 'center' }}>
              <CodeIcon sx={{ fontSize: 40, color: 'error.main', mb: 1 }} />
              <Typography variant="h4">
                {structure?.models?.length || 0}
              </Typography>
              <Typography variant="body2" color="text.secondary">
                Models
              </Typography>
            </CardContent>
          </Card>
        </Grid>
      </Grid>

      {/* Tree View */}
      <Paper sx={{ p: 2 }}>
        <TreeView
          expanded={expanded}
          onNodeToggle={handleExpand}
          defaultCollapseIcon={<ExpandMoreIcon />}
          defaultExpandIcon={<ExpandMoreIcon />}
          sx={{ height: 400, overflowY: 'auto' }}
        >
          {renderTreeItems(structure)}
        </TreeView>
      </Paper>

      {/* File Preview Dialog */}
      <Dialog 
        open={previewOpen} 
        onClose={() => setPreviewOpen(false)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            {selectedFile?.name.endsWith('.json') ? (
              <JsonIcon color="warning" />
            ) : selectedFile?.name.endsWith('.csv') ? (
              <TableIcon color="info" />
            ) : (
              <FileIcon />
            )}
            <Typography variant="h6">{selectedFile?.name}</Typography>
          </Box>
        </DialogTitle>
        <DialogContent dividers>
          {fileContent ? (
            <Box sx={{ fontFamily: 'monospace', fontSize: '0.875rem', whiteSpace: 'pre-wrap' }}>
              {JSON.stringify(fileContent, null, 2)}
            </Box>
          ) : (
            <Typography color="text.secondary">No content available</Typography>
          )}
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setPreviewOpen(false)}>Close</Button>
          <Button 
            variant="contained" 
            onClick={() => handleDownloadFile(selectedFile)}
            startIcon={<DownloadIcon />}
          >
            Download
          </Button>
        </DialogActions>
      </Dialog>

      {/* File Details Panel */}
      {selectedFile && !previewOpen && (
        <Paper sx={{ mt: 3, p: 2 }}>
          <Typography variant="h6" gutterBottom>
            File Details
          </Typography>
          <Grid container spacing={2}>
            <Grid item xs={12} sm={6}>
              <Typography variant="body2" color="text.secondary">
                Name:
              </Typography>
              <Typography variant="body1">{selectedFile.name}</Typography>
            </Grid>
            <Grid item xs={12} sm={6}>
              <Typography variant="body2" color="text.secondary">
                Type:
              </Typography>
              <Typography variant="body1">
                {selectedFile.name.split('.').pop().toUpperCase()}
              </Typography>
            </Grid>
            <Grid item xs={12} sm={6}>
              <Typography variant="body2" color="text.secondary">
                Size:
              </Typography>
              <Typography variant="body1">
                {selectedFile.size ? formatFileSize(selectedFile.size) : 'Unknown'}
              </Typography>
            </Grid>
            <Grid item xs={12} sm={6}>
              <Typography variant="body2" color="text.secondary">
                Last Modified:
              </Typography>
              <Typography variant="body1">
                {new Date(selectedFile.lastModified || Date.now()).toLocaleString()}
              </Typography>
            </Grid>
          </Grid>
          <Box sx={{ mt: 2, display: 'flex', gap: 1 }}>
            <Button
              variant="contained"
              startIcon={<ViewIcon />}
              onClick={() => openFilePreview(selectedFile)}
            >
              Open
            </Button>
            <Button
              variant="outlined"
              startIcon={<DownloadIcon />}
              onClick={() => handleDownloadFile(selectedFile)}
            >
              Download
            </Button>
          </Box>
        </Paper>
      )}
    </Box>
  );
};

export default DataExplorer;