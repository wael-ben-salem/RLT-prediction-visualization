import React, { useState, useEffect } from 'react';
import { useParams } from 'react-router-dom';
import {
  Box,
  Paper,
  Typography,
  Grid,
  Card,
  CardContent,
  Button,
  Tabs,
  Tab,
  IconButton,
  Tooltip,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  CircularProgress,
} from '@mui/material';
import {
  BarChart as BarChartIcon,
  ShowChart as LineChartIcon,
  ScatterPlot as ScatterPlotIcon,
  PieChart as PieChartIcon,
  Radar as RadarIcon,
  TableChart as TableIcon,
  Download as DownloadIcon,
  Refresh as RefreshIcon,
  Fullscreen as FullscreenIcon,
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
  PieChart,
  Pie,
  Cell,
  ScatterChart,
  Scatter,
  RadarChart,
  Radar,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
} from 'recharts';
import { getVisualizations, getModels } from '../utils/api';
import LoadingSpinner from '../components/LoadingSpinner';
import ErrorAlert from '../components/ErrorAlert';

const COLORS = ['#4f46e5', '#9333ea', '#3b82f6', '#10b981', '#f59e0b', '#ef4444'];

const Visualizations = () => {
  const { sessionId } = useParams();
  const [visualizations, setVisualizations] = useState({});
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState(0);
  const [selectedModel, setSelectedModel] = useState('');

  useEffect(() => {
    loadData();
  }, [sessionId]);

  const loadData = async () => {
    try {
      setLoading(true);
      const [vizData, modelsData] = await Promise.all([
        getVisualizations(sessionId),
        getModels(sessionId)
      ]);
      
      setVisualizations(vizData.visualizations || {});
      setModels(modelsData.models || []);
      
      if (modelsData.models.length > 0) {
        setSelectedModel(modelsData.models[0].model_id);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const renderVisualization = (type) => {
    switch (type) {
      case 'bar':
        return (
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={sampleData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <RechartsTooltip />
              <Legend />
              <Bar dataKey="value" fill="#4f46e5" />
              <Bar dataKey="target" fill="#9333ea" />
            </BarChart>
          </ResponsiveContainer>
        );
      
      case 'line':
        return (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={sampleData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <RechartsTooltip />
              <Legend />
              <Line type="monotone" dataKey="value" stroke="#4f46e5" />
              <Line type="monotone" dataKey="target" stroke="#9333ea" />
            </LineChart>
          </ResponsiveContainer>
        );
      
      case 'scatter':
        return (
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart>
              <CartesianGrid />
              <XAxis type="number" dataKey="x" name="Feature 1" />
              <YAxis type="number" dataKey="y" name="Feature 2" />
              <RechartsTooltip cursor={{ strokeDasharray: '3 3' }} />
              <Scatter name="Data Points" data={scatterData} fill="#4f46e5" />
            </ScatterChart>
          </ResponsiveContainer>
        );
      
      case 'pie':
        return (
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={pieData}
                cx="50%"
                cy="50%"
                labelLine={false}
                label={({ name, percent }) => `${name}: ${(percent * 100).toFixed(0)}%`}
                outerRadius={80}
                fill="#8884d8"
                dataKey="value"
              >
                {pieData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                ))}
              </Pie>
              <RechartsTooltip />
            </PieChart>
          </ResponsiveContainer>
        );
      
      case 'radar':
        return (
          <ResponsiveContainer width="100%" height="100%">
            <RadarChart data={radarData}>
              <PolarGrid />
              <PolarAngleAxis dataKey="subject" />
              <PolarRadiusAxis />
              <Radar
                name="Model Performance"
                dataKey="value"
                stroke="#4f46e5"
                fill="#4f46e5"
                fillOpacity={0.6}
              />
            </RadarChart>
          </ResponsiveContainer>
        );
      
      default:
        return (
          <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '100%' }}>
            <Typography color="text.secondary">Select a visualization type</Typography>
          </Box>
        );
    }
  };

  if (loading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '50vh' }}>
        <LoadingSpinner message="Loading visualizations..." />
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

  const sampleData = [
    { name: 'Jan', value: 4000, target: 2400 },
    { name: 'Feb', value: 3000, target: 1398 },
    { name: 'Mar', value: 2000, target: 9800 },
    { name: 'Apr', value: 2780, target: 3908 },
    { name: 'May', value: 1890, target: 4800 },
    { name: 'Jun', value: 2390, target: 3800 },
  ];

  const scatterData = Array.from({ length: 100 }, (_, i) => ({
    x: Math.random() * 100,
    y: Math.random() * 100,
    z: Math.random() * 100,
  }));

  const pieData = [
    { name: 'Category A', value: 400 },
    { name: 'Category B', value: 300 },
    { name: 'Category C', value: 300 },
    { name: 'Category D', value: 200 },
  ];

  const radarData = [
    { subject: 'Accuracy', value: 0.85 },
    { subject: 'Precision', value: 0.78 },
    { subject: 'Recall', value: 0.92 },
    { subject: 'F1 Score', value: 0.84 },
    { subject: 'AUC', value: 0.88 },
  ];

  return (
    <Box>
      {/* Header */}
      <Box sx={{ mb: 4 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <Box>
            <Typography variant="h4" fontWeight={600} gutterBottom>
              Visualizations
            </Typography>
            <Typography variant="body1" color="text.secondary">
              Explore model performance and dataset insights through interactive charts
            </Typography>
          </Box>
          
          <Box sx={{ display: 'flex', gap: 1 }}>
            <FormControl size="small" sx={{ minWidth: 200 }}>
              <InputLabel>Select Model</InputLabel>
              <Select
                value={selectedModel}
                label="Select Model"
                onChange={(e) => setSelectedModel(e.target.value)}
              >
                {models.map(model => (
                  <MenuItem key={model.model_id} value={model.model_id}>
                    {model.name} ({model.type})
                  </MenuItem>
                ))}
              </Select>
            </FormControl>
            
            <Tooltip title="Refresh">
              <IconButton onClick={loadData}>
                <RefreshIcon />
              </IconButton>
            </Tooltip>
          </Box>
        </Box>
      </Box>

      {/* Visualization Tabs */}
      <Paper sx={{ p: 3, mb: 3 }}>
        <Tabs
          value={activeTab}
          onChange={(_, val) => setActiveTab(val)}
          sx={{ borderBottom: 1, borderColor: 'divider', mb: 3 }}
        >
          <Tab icon={<BarChartIcon />} label="Performance Comparison" />
          <Tab icon={<LineChartIcon />} label="Training History" />
          <Tab icon={<ScatterPlotIcon />} label="Feature Analysis" />
          <Tab icon={<PieChartIcon />} label="Distribution" />
          <Tab icon={<RadarIcon />} label="Model Metrics" />
        </Tabs>

        <Grid container spacing={3}>
          {/* Main Chart */}
          <Grid item xs={12} md={8}>
            <Card sx={{ height: 400 }}>
              <CardContent sx={{ height: '100%', p: 2 }}>
                {renderVisualization(['bar', 'line', 'scatter', 'pie', 'radar'][activeTab])}
              </CardContent>
            </Card>
          </Grid>

          {/* Side Panel */}
          <Grid item xs={12} md={4}>
            <Card sx={{ height: 400, overflow: 'auto' }}>
              <CardContent>
                <Typography variant="h6" gutterBottom>
                  Visualization Details
                </Typography>
                
                <Box sx={{ mb: 3 }}>
                  <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                    Selected Model
                  </Typography>
                  <Typography variant="body1" fontWeight={500}>
                    {models.find(m => m.model_id === selectedModel)?.name || 'No model selected'}
                  </Typography>
                </Box>

                <Box sx={{ mb: 3 }}>
                  <Typography variant="subtitle2" color="text.secondary" gutterBottom>
                    Metrics Summary
                  </Typography>
                  {selectedModel && models.find(m => m.model_id === selectedModel)?.metrics ? (
                    Object.entries(models.find(m => m.model_id === selectedModel)?.metrics || {}).map(([key, value]) => (
                      <Box key={key} sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                        <Typography variant="caption" color="text.secondary">
                          {key}:
                        </Typography>
                        <Typography variant="caption" fontWeight={500}>
                          {typeof value === 'number' ? value.toFixed(4) : String(value)}
                        </Typography>
                      </Box>
                    ))
                  ) : (
                    <Typography variant="body2" color="text.secondary">
                      No metrics available
                    </Typography>
                  )}
                </Box>

                <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
                  <Button
                    variant="outlined"
                    size="small"
                    startIcon={<DownloadIcon />}
                  >
                    Export Chart
                  </Button>
                  <Button
                    variant="outlined"
                    size="small"
                    startIcon={<FullscreenIcon />}
                  >
                    Fullscreen
                  </Button>
                </Box>
              </CardContent>
            </Card>
          </Grid>
        </Grid>
      </Paper>

      {/* Additional Visualizations */}
      <Typography variant="h6" gutterBottom>
        Additional Insights
      </Typography>
      
      <Grid container spacing={3}>
        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="subtitle1" gutterBottom>
                Feature Importance
              </Typography>
              <Box sx={{ height: 300 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={[
                      { feature: 'Feature 1', importance: 0.45 },
                      { feature: 'Feature 2', importance: 0.32 },
                      { feature: 'Feature 3', importance: 0.18 },
                      { feature: 'Feature 4', importance: 0.12 },
                      { feature: 'Feature 5', importance: 0.08 },
                    ]}
                    layout="vertical"
                  >
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis type="number" />
                    <YAxis type="category" dataKey="feature" />
                    <RechartsTooltip />
                    <Bar dataKey="importance" fill="#4f46e5" />
                  </BarChart>
                </ResponsiveContainer>
              </Box>
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card>
            <CardContent>
              <Typography variant="subtitle1" gutterBottom>
                Error Distribution
              </Typography>
              <Box sx={{ height: 300 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={[
                      { bin: '-3σ', count: 50 },
                      { bin: '-2σ', count: 150 },
                      { bin: '-1σ', count: 500 },
                      { bin: '0', count: 800 },
                      { bin: '+1σ', count: 500 },
                      { bin: '+2σ', count: 150 },
                      { bin: '+3σ', count: 50 },
                    ]}
                  >
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="bin" />
                    <YAxis />
                    <RechartsTooltip />
                    <Line type="monotone" dataKey="count" stroke="#ef4444" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </Box>
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
};

export default Visualizations;