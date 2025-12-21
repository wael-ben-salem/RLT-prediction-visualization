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
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Chip,
  IconButton,
  Tooltip,
  Tabs,
  Tab,
  Divider,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
} from '@mui/material';
import {
  BarChart as ChartIcon,
  Download as DownloadIcon,
  Info as InfoIcon,
  TrendingUp as TrendingUpIcon,
  Speed as SpeedIcon,
  CompareArrows as CompareIcon,
  FilterList as FilterIcon,
  Sort as SortIcon,
} from '@mui/icons-material';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip as RechartsTooltip,
  Legend,
  ResponsiveContainer,
  LineChart,
  Line,
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ScatterChart,
  Scatter,
} from 'recharts';
import { getModels, downloadModel } from '../utils/api';
import { formatNumber, getColorForMetric } from '../utils/formatters';
import LoadingSpinner from '../components/LoadingSpinner';
import ErrorAlert from '../components/ErrorAlert';

const ModelComparison = () => {
  const { sessionId } = useParams();
  const navigate = useNavigate();
  
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState(0);
  const [selectedModels, setSelectedModels] = useState([]);
  const [sortBy, setSortBy] = useState('cv_mean');
  const [sortOrder, setSortOrder] = useState('desc');

  useEffect(() => {
    loadModels();
  }, [sessionId]);

  const loadModels = async () => {
    try {
      setLoading(true);
      const data = await getModels(sessionId);
      setModels(data.models || []);
      
      // Sélectionner tous les modèles par défaut
      setSelectedModels(data.models?.map(m => m.model_id) || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadModel = async (modelId) => {
    try {
      await downloadModel(sessionId, modelId);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleModelSelect = (modelId) => {
    setSelectedModels(prev =>
      prev.includes(modelId)
        ? prev.filter(id => id !== modelId)
        : [...prev, modelId]
    );
  };

  const handleSort = (column) => {
    if (sortBy === column) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc');
    } else {
      setSortBy(column);
      setSortOrder('desc');
    }
  };

  const filteredModels = models
    .filter(model => selectedModels.includes(model.model_id))
    .sort((a, b) => {
      const aValue = a.metrics?.[sortBy] || 0;
      const bValue = b.metrics?.[sortBy] || 0;
      return sortOrder === 'desc' ? bValue - aValue : aValue - bValue;
    });

  const chartData = filteredModels.map(model => ({
    name: model.name,
    cv_mean: model.metrics?.cv_mean || 0,
    cv_std: model.metrics?.cv_std || 0,
    ...(model.metrics || {}),
  }));

  if (loading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '50vh' }}>
        <LoadingSpinner message="Loading models..." />
      </Box>
    );
  }

  if (error) {
    return (
      <Box sx={{ p: 3 }}>
        <ErrorAlert error={error} onRetry={loadModels} />
      </Box>
    );
  }

  return (
    <Box>
      {/* Header */}
      <Box sx={{ mb: 4 }}>
        <Typography variant="h4" fontWeight={600} gutterBottom>
          Model Comparison
        </Typography>
        <Typography variant="body1" color="text.secondary">
          Compare performance metrics across all trained models
        </Typography>
      </Box>

      <Grid container spacing={3}>
        {/* Left Panel - Model Selection & Controls */}
        <Grid item xs={12} md={3}>
          <Paper sx={{ p: 3, height: '100%' }}>
            <Typography variant="h6" gutterBottom>
              Model Selection
            </Typography>

            <Box sx={{ mb: 3 }}>
              <Typography variant="body2" color="text.secondary" gutterBottom>
                Select models to compare:
              </Typography>
              
              {models.map(model => (
                <Card
                  key={model.model_id}
                  variant="outlined"
                  sx={{
                    mb: 1,
                    cursor: 'pointer',
                    backgroundColor: selectedModels.includes(model.model_id)
                      ? 'primary.lighter'
                      : 'transparent',
                    borderColor: selectedModels.includes(model.model_id)
                      ? 'primary.main'
                      : 'divider',
                    '&:hover': {
                      borderColor: 'primary.main',
                    },
                  }}
                  onClick={() => handleModelSelect(model.model_id)}
                >
                  <CardContent sx={{ py: 1, px: 2 }}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <Box>
                        <Typography variant="body2">{model.name}</Typography>
                        <Typography variant="caption" color="text.secondary">
                          {model.type}
                        </Typography>
                      </Box>
                      <Chip
                        label={formatNumber(model.metrics?.cv_mean, 3)}
                        size="small"
                        color={model.type === 'RLT' ? 'primary' : 'default'}
                      />
                    </Box>
                  </CardContent>
                </Card>
              ))}
            </Box>

            <Divider sx={{ my: 2 }} />

            <Box sx={{ mb: 3 }}>
              <Typography variant="body2" color="text.secondary" gutterBottom>
                Sort By:
              </Typography>
              <FormControl fullWidth size="small">
                <InputLabel>Metric</InputLabel>
                <Select
                  value={sortBy}
                  label="Metric"
                  onChange={(e) => setSortBy(e.target.value)}
                >
                  <MenuItem value="cv_mean">CV Mean Score</MenuItem>
                  <MenuItem value="cv_std">CV Std</MenuItem>
                  <MenuItem value="r2">R² Score</MenuItem>
                  <MenuItem value="accuracy">Accuracy</MenuItem>
                  <MenuItem value="f1">F1 Score</MenuItem>
                  <MenuItem value="mse">MSE</MenuItem>
                </Select>
              </FormControl>
            </Box>

            <Button
              variant="outlined"
              fullWidth
              onClick={() => navigate(`/visualize/${sessionId}`)}
              startIcon={<ChartIcon />}
            >
              View Visualizations
            </Button>
          </Paper>
        </Grid>

        {/* Right Panel - Comparison */}
        <Grid item xs={12} md={9}>
          <Paper sx={{ p: 3 }}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
              <Typography variant="h6">
                Model Performance Comparison
              </Typography>
              
              <Tabs value={activeTab} onChange={(_, val) => setActiveTab(val)} size="small">
                <Tab label="Table View" />
                <Tab label="Chart View" />
                <Tab label="Radar View" />
              </Tabs>
            </Box>

            {activeTab === 0 && (
              <TableContainer>
                <Table>
                  <TableHead>
                    <TableRow>
                      <TableCell>
                        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                          Model
                          <Tooltip title="Sort">
                            <IconButton size="small" onClick={() => handleSort('name')}>
                              <SortIcon fontSize="small" />
                            </IconButton>
                          </Tooltip>
                        </Box>
                      </TableCell>
                      <TableCell align="right">
                        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, justifyContent: 'flex-end' }}>
                          CV Mean
                          <Tooltip title="Sort">
                            <IconButton size="small" onClick={() => handleSort('cv_mean')}>
                              <SortIcon fontSize="small" />
                            </IconButton>
                          </Tooltip>
                        </Box>
                      </TableCell>
                      <TableCell align="right">CV Std</TableCell>
                      <TableCell align="right">R² / Accuracy</TableCell>
                      <TableCell align="right">F1 Score</TableCell>
                      <TableCell align="right">MSE / Precision</TableCell>
                      <TableCell align="center">Actions</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {filteredModels.map((model) => (
                      <TableRow key={model.model_id}>
                        <TableCell>
                          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                            <Chip
                              label={model.type}
                              size="small"
                              color={model.type === 'RLT' ? 'primary' : 'default'}
                            />
                            <Typography variant="body2">{model.name}</Typography>
                          </Box>
                        </TableCell>
                        <TableCell align="right">
                          <Typography
                            variant="body2"
                            sx={{
                              color: getColorForMetric(model.metrics?.cv_mean || 0),
                              fontWeight: 600,
                            }}
                          >
                            {formatNumber(model.metrics?.cv_mean, 4)}
                          </Typography>
                        </TableCell>
                        <TableCell align="right">
                          <Typography variant="body2" color="text.secondary">
                            {formatNumber(model.metrics?.cv_std, 4)}
                          </Typography>
                        </TableCell>
                        <TableCell align="right">
                          <Typography variant="body2">
                            {formatNumber(model.metrics?.r2 || model.metrics?.accuracy, 4)}
                          </Typography>
                        </TableCell>
                        <TableCell align="right">
                          <Typography variant="body2">
                            {formatNumber(model.metrics?.f1, 4)}
                          </Typography>
                        </TableCell>
                        <TableCell align="right">
                          <Typography variant="body2">
                            {formatNumber(model.metrics?.mse || model.metrics?.precision, 4)}
                          </Typography>
                        </TableCell>
                        <TableCell align="center">
                          <Tooltip title="Download model">
                            <IconButton
                              size="small"
                              onClick={() => handleDownloadModel(model.model_id)}
                            >
                              <DownloadIcon fontSize="small" />
                            </IconButton>
                          </Tooltip>
                          <Tooltip title="View details">
                            <IconButton size="small">
                              <InfoIcon fontSize="small" />
                            </IconButton>
                          </Tooltip>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            )}

            {activeTab === 1 && (
              <Box sx={{ height: 400 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" />
                    <YAxis />
                    <RechartsTooltip />
                    <Legend />
                    <Bar dataKey="cv_mean" fill="#4f46e5" name="CV Mean" />
                    <Bar dataKey="cv_std" fill="#9333ea" name="CV Std" />
                    {chartData[0]?.r2 !== undefined && (
                      <Bar dataKey="r2" fill="#3b82f6" name="R² Score" />
                    )}
                    {chartData[0]?.accuracy !== undefined && (
                      <Bar dataKey="accuracy" fill="#10b981" name="Accuracy" />
                    )}
                  </BarChart>
                </ResponsiveContainer>
              </Box>
            )}

            {activeTab === 2 && (
              <Box sx={{ height: 400 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <RadarChart data={chartData}>
                    <PolarGrid />
                    <PolarAngleAxis dataKey="name" />
                    <PolarRadiusAxis />
                    {chartData.map((_, index) => (
                      <Radar
                        key={index}
                        name={`Model ${index + 1}`}
                        dataKey={Object.keys(chartData[index] || {}).find(k => k !== 'name') || 'cv_mean'}
                        stroke={`hsl(${index * 60}, 70%, 50%)`}
                        fill={`hsl(${index * 60}, 70%, 50%, 0.2)`}
                        fillOpacity={0.6}
                      />
                    ))}
                    <Legend />
                  </RadarChart>
                </ResponsiveContainer>
              </Box>
            )}
          </Paper>
        </Grid>
      </Grid>
    </Box>
  );
};

export default ModelComparison;