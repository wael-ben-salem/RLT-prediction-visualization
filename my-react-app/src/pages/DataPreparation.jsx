import React, { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import {
  Box,
  Paper,
  Typography,
  Grid,
  Card,
  CardContent,
  Button,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  TextField,
  Switch,
  FormControlLabel,
  Alert,
  LinearProgress,
  Chip,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Tab,
  Tabs,
} from '@mui/material';
import {
  DataObject as DataIcon,
  Settings as SettingsIcon,
  CheckCircle as CheckIcon,
  Warning as WarningIcon,
  ShowChart as ChartIcon,
  TableChart as TableIcon,
  Download as DownloadIcon,
  ArrowForward as ArrowForwardIcon,
} from '@mui/icons-material';
import { prepareDataset, getSessionInfo, getDatasetPreview } from '../utils/api'; // Ajoutez getDatasetPreview
import { formatNumber, formatPercentage } from '../utils/formatters';
import LoadingSpinner from '../components/LoadingSpinner';
import ErrorAlert from '../components/ErrorAlert';

const DataPreparation = () => {
  const { sessionId } = useParams();
  const navigate = useNavigate();
  
  const [sessionInfo, setSessionInfo] = useState(null); // Renommez session en sessionInfo
  const [datasetPreview, setDatasetPreview] = useState(null); // Ajoutez cet état
  const [availableColumns, setAvailableColumns] = useState([]); // Ajoutez cet état
  const [loading, setLoading] = useState(true);
  const [preparing, setPreparing] = useState(false);
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState(0);
  const [stats, setStats] = useState(null);
  
  const [config, setConfig] = useState({
    handle_missing: true,
    missing_strategy: 'mean',
    encode_categorical: true,
    encoding_method: 'onehot',
    normalize: true,
    normalization_method: 'standard',
    target_column: '',
  });

  useEffect(() => {
    loadSessionInfo();
  }, [sessionId]);

  const loadSessionInfo = async () => {
  try {
    setLoading(true);
    const response = await getSessionInfo(sessionId);
    
    if (!response.data) {
      throw new Error('No data received from server');
    }
    
    setSessionInfo(response.data);
    
    // Afficher les colonnes disponibles pour la cible
    // Utilisez 'columns' au lieu de 'raw_columns'
    const columns = response.data.columns || response.data.raw_columns || [];
    if (columns.length > 0) {
      setAvailableColumns(columns);
    }
    
    // Charger l'aperçu du dataset
    try {
      const previewResponse = await getDatasetPreview(sessionId);
      setDatasetPreview(previewResponse.data);
    } catch (previewError) {
      console.error('Error loading preview:', previewError);
      // Continuer même si le preview échoue
    }
    
    // Charger les stats depuis les metadata ou directement depuis response.data
    if (response.data.metadata) {
      setStats(response.data.metadata);
    } else {
      // Si pas de metadata, créer des stats basiques depuis les données de la session
      const basicStats = {
        rows: response.data.samples_count || 0,
        columns: response.data.features_count || columns.length || 0,
        columns_list: columns,
        dtypes: {}, // On n'a pas cette info directement
        missing_values: {},
        missing_percentage: {},
        total_missing: 0,
        total_missing_percentage: 0,
        potential_targets: response.data.potential_targets || []
      };
      setStats(basicStats);
    }
    
  } catch (error) {
    console.error('Error loading session info:', error);
    setError(error.message || 'Failed to load session information');
  } finally {
    setLoading(false);
  }
};


  const renderTargetSuggestions = () => {
    if (!sessionInfo?.potential_targets || sessionInfo.potential_targets.length === 0) return null;
    
    return (
      <Box sx={{ mb: 3 }}>
        <Typography variant="subtitle2" gutterBottom>
          Target Column Suggestions:
        </Typography>
        <Grid container spacing={1}>
          {sessionInfo.potential_targets.map((target, index) => (
            <Grid item key={index}>
              <Chip
                label={`${target.name} (${target.type})`}
                color={config.target_column === target.name ? "primary" : "default"}
                onClick={() => setConfig(prev => ({ ...prev, target_column: target.name }))}
                variant={config.target_column === target.name ? "filled" : "outlined"}
                sx={{ mr: 1, mb: 1 }}
              />
            </Grid>
          ))}
        </Grid>
      </Box>
    );
  };

  const handleConfigChange = (key, value) => {
    setConfig(prev => ({ ...prev, [key]: value }));
  };

  const handlePrepare = async () => {
    if (!config.target_column) {
      setError('Please select a target column');
      return;
    }

    setPreparing(true);
    setError('');

    try {
      const result = await prepareDataset(sessionId, config);
      
      if (result.success) {
        // Mettre à jour la session
        await loadSessionInfo();
        
        // Naviguer vers la page d'entraînement
        setTimeout(() => {
          navigate(`/train/${sessionId}`);
        }, 0);
      }
    } catch (err) {
      setError(err.message || 'Failed to prepare data');
    } finally {
      setPreparing(false);
    }
  };

  if (loading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '50vh' }}>
        <LoadingSpinner message="Loading session data..." />
      </Box>
    );
  }

  if (error && !sessionInfo) {
    return (
      <Box sx={{ p: 3 }}>
        <ErrorAlert error={error} onRetry={loadSessionInfo} />
      </Box>
    );
  }

  if (!sessionInfo) {
    return (
      <Box sx={{ p: 3 }}>
        <Alert severity="error">
          No session information found. Please go back and select a valid session.
        </Alert>
      </Box>
    );
  }

  const numericColumns = Object.entries(stats?.dtypes || {})
    .filter(([_, dtype]) => dtype.includes('int') || dtype.includes('float'))
    .map(([col]) => col);

  const categoricalColumns = Object.entries(stats?.dtypes || {})
    .filter(([_, dtype]) => !dtype.includes('int') && !dtype.includes('float'))
    .map(([col]) => col);

  return (
    <Box>
      {/* Header */}
      <Box sx={{ mb: 4 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', mb: 2 }}>
          <Box>
            <Typography variant="h4" fontWeight={600} gutterBottom>
              Data Preparation
            </Typography>
            <Typography variant="body1" color="text.secondary">
              {sessionInfo.dataset_name || 'Dataset'} • {sessionId}
            </Typography>
          </Box>
          {sessionInfo.is_prepared && (
            <Chip
              icon={<CheckIcon />}
              label="Data Prepared"
              color="success"
              variant="outlined"
            />
          )}
        </Box>

        {stats && (
          <Grid container spacing={2} sx={{ mb: 3 }}>
            <Grid item>
              <Chip
                label={`${stats.rows?.toLocaleString() || 0} rows`}
                variant="outlined"
              />
            </Grid>
            <Grid item>
              <Chip
                label={`${stats.columns || 0} columns`}
                variant="outlined"
              />
            </Grid>
            <Grid item>
              <Chip
                label={`${numericColumns.length} numeric`}
                color="primary"
                variant="outlined"
              />
            </Grid>
            <Grid item>
              <Chip
                label={`${categoricalColumns.length} categorical`}
                color="secondary"
                variant="outlined"
              />
            </Grid>
            <Grid item>
              <Chip
                label={`${formatPercentage(stats.total_missing_percentage / 100)} missing`}
                color={stats.total_missing_percentage > 5 ? 'warning' : 'default'}
                variant="outlined"
              />
            </Grid>
          </Grid>
        )}
      </Box>

      {renderTargetSuggestions()}

      <Grid container spacing={3}>
        {/* Configuration Panel */}
        <Grid item xs={12} md={4}>
          <Paper sx={{ p: 3, height: '100%' }}>
            <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
              <SettingsIcon /> Preparation Settings
            </Typography>

            <Box sx={{ mb: 3 }}>
              <FormControl fullWidth sx={{ mb: 2 }}>
                <InputLabel>Target Column *</InputLabel>
                <Select
                  value={config.target_column}
                  label="Target Column *"
                  onChange={(e) => handleConfigChange('target_column', e.target.value)}
                  disabled={sessionInfo.is_prepared}
                >
                  <MenuItem value="">
                    <em>Select a target column</em>
                  </MenuItem>
                  {availableColumns.map((col) => (
                    <MenuItem key={col} value={col}>
                      {col}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>

              <Alert severity="info" sx={{ mb: 2 }}>
                The target column will be used for model training. Choose the variable you want to predict.
              </Alert>
            </Box>

            <Typography variant="subtitle2" gutterBottom>
              Missing Values
            </Typography>
            <Box sx={{ mb: 3 }}>
              <FormControlLabel
                control={
                  <Switch
                    checked={config.handle_missing}
                    onChange={(e) => handleConfigChange('handle_missing', e.target.checked)}
                    disabled={sessionInfo.is_prepared}
                  />
                }
                label="Handle missing values"
                sx={{ mb: 1 }}
              />
              {config.handle_missing && (
                <FormControl fullWidth size="small">
                  <InputLabel>Strategy</InputLabel>
                  <Select
                    value={config.missing_strategy}
                    label="Strategy"
                    onChange={(e) => handleConfigChange('missing_strategy', e.target.value)}
                    disabled={sessionInfo.is_prepared}
                  >
                    <MenuItem value="mean">Mean (numeric only)</MenuItem>
                    <MenuItem value="median">Median (numeric only)</MenuItem>
                    <MenuItem value="mode">Mode (most frequent)</MenuItem>
                    <MenuItem value="drop">Drop rows with missing values</MenuItem>
                  </Select>
                </FormControl>
              )}
            </Box>

            <Typography variant="subtitle2" gutterBottom>
              Categorical Encoding
            </Typography>
            <Box sx={{ mb: 3 }}>
              <FormControlLabel
                control={
                  <Switch
                    checked={config.encode_categorical}
                    onChange={(e) => handleConfigChange('encode_categorical', e.target.checked)}
                    disabled={sessionInfo.is_prepared}
                  />
                }
                label="Encode categorical variables"
                sx={{ mb: 1 }}
              />
              {config.encode_categorical && (
                <FormControl fullWidth size="small">
                  <InputLabel>Encoding Method</InputLabel>
                  <Select
                    value={config.encoding_method}
                    label="Encoding Method"
                    onChange={(e) => handleConfigChange('encoding_method', e.target.value)}
                    disabled={sessionInfo.is_prepared}
                  >
                    <MenuItem value="onehot">One-Hot Encoding</MenuItem>
                    <MenuItem value="label">Label Encoding</MenuItem>
                  </Select>
                </FormControl>
              )}
            </Box>

            <Typography variant="subtitle2" gutterBottom>
              Normalization
            </Typography>
            <Box sx={{ mb: 3 }}>
              <FormControlLabel
                control={
                  <Switch
                    checked={config.normalize}
                    onChange={(e) => handleConfigChange('normalize', e.target.checked)}
                    disabled={sessionInfo.is_prepared}
                  />
                }
                label="Normalize features"
                sx={{ mb: 1 }}
              />
              {config.normalize && (
                <FormControl fullWidth size="small">
                  <InputLabel>Normalization Method</InputLabel>
                  <Select
                    value={config.normalization_method}
                    label="Normalization Method"
                    onChange={(e) => handleConfigChange('normalization_method', e.target.value)}
                    disabled={sessionInfo.is_prepared}
                  >
                    <MenuItem value="standard">Standard (Z-score)</MenuItem>
                    <MenuItem value="minmax">Min-Max Scaling</MenuItem>
                  </Select>
                </FormControl>
              )}
            </Box>

            {preparing && (
              <Box sx={{ mb: 2 }}>
                <LinearProgress />
                <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
                  Preparing data...
                </Typography>
              </Box>
            )}

            <Button
              variant="contained"
              fullWidth
              size="large"
              onClick={handlePrepare}
              disabled={preparing || !config.target_column || sessionInfo.is_prepared}
              endIcon={<ArrowForwardIcon />}
            >
              {sessionInfo.is_prepared ? 'Already Prepared' : (preparing ? 'Preparing...' : 'Prepare & Continue')}
            </Button>

            {error && (
              <Alert severity="error" sx={{ mt: 2 }}>
                {error}
              </Alert>
            )}
          </Paper>
        </Grid>

        {/* Dataset Preview & Stats */}
        <Grid item xs={12} md={8}>
          <Paper sx={{ height: '100%' }}>
            <Tabs
              value={activeTab}
              onChange={(_, newValue) => setActiveTab(newValue)}
              sx={{ borderBottom: 1, borderColor: 'divider' }}
            >
              <Tab icon={<TableIcon />} label="Preview" />
              <Tab icon={<ChartIcon />} label="Statistics" />
              <Tab icon={<WarningIcon />} label="Missing Values" />
            </Tabs>

            {activeTab === 0 && (
              <Box sx={{ p: 3 }}>
                <Typography variant="subtitle1" gutterBottom>
                  Dataset Preview {datasetPreview && `(${datasetPreview.total_rows} rows × ${datasetPreview.total_columns} columns)`}
                </Typography>
                {datasetPreview ? (
                  <TableContainer sx={{ maxHeight: 400, border: 1, borderColor: 'divider', borderRadius: 1 }}>
                    <Table size="small" stickyHeader>
                      <TableHead>
                        <TableRow>
                          {datasetPreview.columns.map((col) => (
                            <TableCell key={col}>
                              <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                                {col === config.target_column && (
                                  <Chip label="Target" size="small" color="primary" />
                                )}
                                {col}
                                <Typography variant="caption" color="text.secondary">
                                  ({datasetPreview.column_types[col]})
                                </Typography>
                              </Box>
                            </TableCell>
                          ))}
                        </TableRow>
                      </TableHead>
                      <TableBody>
                        {datasetPreview.data.map((row, rowIndex) => (
                          <TableRow key={rowIndex}>
                            {datasetPreview.columns.map((col, colIndex) => (
                              <TableCell key={colIndex}>
                                {row[col] !== null && row[col] !== undefined ? 
                                  typeof row[col] === 'object' ? 
                                    JSON.stringify(row[col]) : 
                                    row[col].toString() 
                                  : 
                                  <span style={{ color: '#999', fontStyle: 'italic' }}>null</span>
                                }
                              </TableCell>
                            ))}
                          </TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </TableContainer>
                ) : (
                  <Alert severity="info">
                    Dataset preview not available
                  </Alert>
                )}
              </Box>
            )}

            {activeTab === 1 && stats && (
              <Box sx={{ p: 3 }}>
                <Typography variant="subtitle1" gutterBottom>
                  Column Statistics
                </Typography>
                <TableContainer sx={{ maxHeight: 400, overflow: 'auto' }}>
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell>Column</TableCell>
                        <TableCell>Type</TableCell>
                        <TableCell>Missing</TableCell>
                        <TableCell>Unique</TableCell>
                        <TableCell>Stats</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {stats.columns_list?.slice(0, 20).map((col) => {
                        const dtype = stats.dtypes[col] || 'unknown';
                        const missing = stats.missing_values?.[col] || 0;
                        const missingPct = stats.missing_percentage?.[col] || 0;
                        
                        return (
                          <TableRow key={col}>
                            <TableCell>
                              <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5 }}>
                                {col === config.target_column && (
                                  <Chip label="T" size="small" color="primary" />
                                )}
                                {col}
                              </Box>
                            </TableCell>
                            <TableCell>
                              <Chip
                                label={dtype}
                                size="small"
                                color={dtype.includes('int') || dtype.includes('float') ? 'primary' : 'secondary'}
                              />
                            </TableCell>
                            <TableCell>
                              <Box>
                                <Typography variant="body2">
                                  {missing} ({formatNumber(missingPct)}%)
                                </Typography>
                                {missingPct > 5 && (
                                  <WarningIcon fontSize="small" color="warning" sx={{ verticalAlign: 'middle', ml: 0.5 }} />
                                )}
                              </Box>
                            </TableCell>
                            <TableCell>
                              {stats.categorical_summary?.[col]?.unique_values || 
                               stats.numeric_summary?.[col]?.count || 'N/A'}
                            </TableCell>
                            <TableCell>
                              {stats.numeric_summary?.[col] ? (
                                <Typography variant="caption">
                                  Mean: {formatNumber(stats.numeric_summary[col]['50%'])}
                                </Typography>
                              ) : (
                                <Typography variant="caption" color="text.secondary">
                                  {stats.categorical_summary?.[col]?.most_common || 'N/A'}
                                </Typography>
                              )}
                            </TableCell>
                          </TableRow>
                        );
                      })}
                    </TableBody>
                  </Table>
                </TableContainer>
              </Box>
            )}

            {activeTab === 2 && stats && (
              <Box sx={{ p: 3 }}>
                <Typography variant="subtitle1" gutterBottom>
                  Missing Values Analysis
                </Typography>
                
                <Grid container spacing={2} sx={{ mb: 3 }}>
                  <Grid item xs={12} md={6}>
                    <Card variant="outlined">
                      <CardContent>
                        <Typography variant="h3" color="primary" align="center">
                          {stats.total_missing?.toLocaleString() || 0}
                        </Typography>
                        <Typography variant="body2" color="text.secondary" align="center">
                          Total Missing Values
                        </Typography>
                      </CardContent>
                    </Card>
                  </Grid>
                  <Grid item xs={12} md={6}>
                    <Card variant="outlined">
                      <CardContent>
                        <Typography variant="h3" color="primary" align="center">
                          {formatNumber(stats.total_missing_percentage || 0)}%
                        </Typography>
                        <Typography variant="body2" color="text.secondary" align="center">
                          Overall Missing Percentage
                        </Typography>
                      </CardContent>
                    </Card>
                  </Grid>
                </Grid>

                <Typography variant="subtitle2" gutterBottom>
                  Columns with Most Missing Values
                </Typography>
                <TableContainer>
                  <Table size="small">
                    <TableHead>
                      <TableRow>
                        <TableCell>Column</TableCell>
                        <TableCell>Missing Values</TableCell>
                        <TableCell>Percentage</TableCell>
                        <TableCell>Type</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {Object.entries(stats.missing_percentage || {})
                        .sort(([, a], [, b]) => b - a)
                        .slice(0, 10)
                        .map(([col, percentage]) => (
                          <TableRow key={col}>
                            <TableCell>{col}</TableCell>
                            <TableCell>{stats.missing_values?.[col] || 0}</TableCell>
                            <TableCell>
                              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                                {formatNumber(percentage)}%
                                {percentage > 20 && (
                                  <WarningIcon fontSize="small" color="warning" />
                                )}
                              </Box>
                            </TableCell>
                            <TableCell>
                              <Chip
                                label={stats.dtypes[col] || 'unknown'}
                                size="small"
                                color={stats.dtypes[col]?.includes('int') || stats.dtypes[col]?.includes('float') 
                                  ? 'primary' 
                                  : 'secondary'}
                              />
                            </TableCell>
                          </TableRow>
                        ))}
                    </TableBody>
                  </Table>
                </TableContainer>
              </Box>
            )}
          </Paper>
        </Grid>
      </Grid>
    </Box>
  );
};

export default DataPreparation;