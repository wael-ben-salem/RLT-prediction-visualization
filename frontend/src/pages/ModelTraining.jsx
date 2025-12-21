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
  Slider,
  Alert,
  LinearProgress,
  Chip,
  Tab,
  Tabs,
  Divider,
  IconButton,
  Tooltip,
  Stepper,
  Step,
  StepLabel,
  StepContent,
  Accordion,
  AccordionSummary,
  AccordionDetails,
  List,
  ListItem,
  ListItemIcon,
  ListItemText,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
} from '@mui/material';
import {
  PlayArrow as PlayIcon,
  Pause as PauseIcon,
  Settings as SettingsIcon,
  Science as ScienceIcon,
  CompareArrows as CompareIcon,
  History as HistoryIcon,
  ExpandMore as ExpandMoreIcon,
  Info as InfoIcon,
  Speed as SpeedIcon,
  Timeline as TimelineIcon,
  BarChart as ChartIcon,
  Download as DownloadIcon,
} from '@mui/icons-material';
import { trainRLT, trainBenchmark, getModelHistory, getSessionInfo } from '../utils/api';
import TrainingPlayer from '../components/TrainingPlayer';

import LoadingSpinner from '../components/LoadingSpinner';
import ErrorAlert from '../components/ErrorAlert';
import { 
  RLT_DEFAULT_PARAMS, 
  PILOT_MODELS, 
  BENCHMARK_DEFAULTS,
  TRAINING_STATUS,
} from '../utils/constants';
import { formatNumber } from '../utils/formatters';

const ModelTraining = () => {
  const { sessionId } = useParams();
  const navigate = useNavigate();
  
  const [session, setSession] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  
  const [activeTab, setActiveTab] = useState(0);
  const [trainingStatus, setTrainingStatus] = useState('idle');
  const [trainingProgress, setTrainingProgress] = useState(0);
  
  const [rltParams, setRltParams] = useState(RLT_DEFAULT_PARAMS);
  const [benchmarkConfig, setBenchmarkConfig] = useState(BENCHMARK_DEFAULTS);
  
  const [trainingResult, setTrainingResult] = useState(null);
  const [trainingHistory, setTrainingHistory] = useState(null);
  const [benchmarkResults, setBenchmarkResults] = useState([]);
  
  const [activeStep, setActiveStep] = useState(0);

  useEffect(() => {
    loadSessionInfo();
  }, [sessionId]);

  const loadSessionInfo = async () => {
    try {
      setLoading(true);
      const response = await getSessionInfo(sessionId);
      setSession(response.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleRltParamChange = (param, value) => {
    setRltParams(prev => ({ ...prev, [param]: value }));
  };

  const handleBenchmarkChange = (model, checked) => {
    setBenchmarkConfig(prev => ({
      ...prev,
      models: checked
        ? [...prev.models, model]
        : prev.models.filter(m => m !== model)
    }));
  };

  const handleTrainRLT = async () => {
    setTrainingStatus('training');
    setTrainingProgress(0);
    setError('');

    try {
      // Simulation de progression
      const progressInterval = setInterval(() => {
        setTrainingProgress(prev => {
          if (prev >= 90) {
            clearInterval(progressInterval);
            return prev;
          }
          return prev + 10;
        });
      }, 500);

      const result = await trainRLT(sessionId, rltParams);
      
      clearInterval(progressInterval);
      setTrainingProgress(100);
      setTrainingResult(result);
      setTrainingStatus('completed');

      // Charger l'historique
      if (result.has_history) {
        const history = await getModelHistory(sessionId, result.model_id);
        setTrainingHistory(history.history);
      }

      // Changer l'onglet pour voir les résultats
      setActiveTab(2);
    } catch (err) {
      setError(err.message);
      setTrainingStatus('failed');
    }
  };

  const handleRunBenchmark = async () => {
    setTrainingStatus('benchmarking');
    setTrainingProgress(0);
    setError('');

    try {
      const result = await trainBenchmark(sessionId, benchmarkConfig);
      
      if (result.success) {
        setBenchmarkResults(result.results);
        setTrainingStatus('completed');
        setActiveTab(3);
      }
    } catch (err) {
      setError(err.message);
      setTrainingStatus('failed');
    }
  };

  const trainingSteps = [
    {
      label: 'Configuration',
      description: 'Set RLT hyperparameters and training options',
    },
    {
      label: 'Training',
      description: 'Training RLT models with reinforcement learning',
    },
    {
      label: 'Evaluation',
      description: 'Calculate performance metrics and validate results',
    },
    {
      label: 'Completion',
      description: 'Model ready for deployment and comparison',
    },
  ];

  if (loading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '50vh' }}>
        <LoadingSpinner message="Loading session..." />
      </Box>
    );
  }

  if (error && !session) {
    return (
      <Box sx={{ p: 3 }}>
        <ErrorAlert error={error} onRetry={loadSessionInfo} />
      </Box>
    );
  }

  // Vérifier que les paramètres RLT sont définis
  const safePilotModel = rltParams?.pilot_model || 'random_forest';
  const safeReinforcement = rltParams?.reinforcement !== undefined ? rltParams.reinforcement : true;

  return (
    <Box>
      {/* Header */}
      <Box sx={{ mb: 4 }}>
        <Typography variant="h4" fontWeight={600} gutterBottom>
          Model Training
        </Typography>
        <Typography variant="body1" color="text.secondary">
          {session?.dataset_name || 'Dataset'} • {session?.problem_type === 'regression' ? 'Regression' : 'Classification'}
        </Typography>
      </Box>

      {/* Stepper */}
      <Paper sx={{ p: 3, mb: 3 }}>
        <Stepper activeStep={activeStep} alternativeLabel>
          {trainingSteps.map((step, index) => (
            <Step key={step.label} completed={index < activeStep}>
              <StepLabel>{step.label}</StepLabel>
            </Step>
          ))}
        </Stepper>
      </Paper>

      <Grid container spacing={3}>
        {/* Left Panel - Configuration */}
        <Grid item xs={12} md={4}>
          <Paper sx={{ p: 3, height: '100%' }}>
            <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
              <SettingsIcon /> Training Configuration
            </Typography>

            <Tabs
              value={activeTab}
              onChange={(_, newValue) => setActiveTab(newValue)}
              sx={{ borderBottom: 1, borderColor: 'divider', mb: 2 }}
            >
              <Tab label="RLT" />
              <Tab label="Benchmark" />
              <Tab label="Results" />
              <Tab label="Comparison" />
            </Tabs>

            {activeTab === 0 && (
              <Box>
                <Accordion defaultExpanded>
                  <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                    <Typography variant="subtitle2">Basic Parameters</Typography>
                  </AccordionSummary>
                  <AccordionDetails>
                    <Grid container spacing={2}>
                      <Grid item xs={12}>
                        <TextField
                          fullWidth
                          label="Number of Trees"
                          type="number"
                          value={rltParams.ntrees || 100}
                          onChange={(e) => handleRltParamChange('ntrees', parseInt(e.target.value))}
                          InputProps={{ inputProps: { min: 10, max: 1000 } }}
                        />
                      </Grid>
                      <Grid item xs={6}>
                        <TextField
                          fullWidth
                          label="n_min"
                          type="number"
                          value={rltParams.nmin || 10}
                          onChange={(e) => handleRltParamChange('nmin', parseInt(e.target.value))}
                        />
                      </Grid>
                      <Grid item xs={6}>
                        <TextField
                          fullWidth
                          label="m_try"
                          type="number"
                          value={rltParams.mtry || 5}
                          onChange={(e) => handleRltParamChange('mtry', parseInt(e.target.value))}
                        />
                      </Grid>
                      <Grid item xs={12}>
                        <Typography gutterBottom>Alpha: {rltParams.alpha || 0.1}</Typography>
                        <Slider
                          value={rltParams.alpha || 0.1}
                          onChange={(_, val) => handleRltParamChange('alpha', val)}
                          min={0}
                          max={0.5}
                          step={0.01}
                          marks
                        />
                      </Grid>
                    </Grid>
                  </AccordionDetails>
                </Accordion>

                <Accordion>
                  <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                    <Typography variant="subtitle2">Reinforcement Settings</Typography>
                  </AccordionSummary>
                  <AccordionDetails>
                    <Grid container spacing={2}>
                      <Grid item xs={12}>
                        <FormControlLabel
                          control={
                            <Switch
                              checked={safeReinforcement}
                              onChange={(e) => handleRltParamChange('reinforcement', e.target.checked)}
                            />
                          }
                          label="Enable Reinforcement Learning"
                        />
                      </Grid>
                      {safeReinforcement && (
                        <>
                          <Grid item xs={12}>
                            <FormControl fullWidth>
                              <InputLabel>Pilot Model</InputLabel>
                              <Select
                                value={safePilotModel}
                                label="Pilot Model"
                                onChange={(e) => handleRltParamChange('pilot_model', e.target.value)}
                              >
                                {PILOT_MODELS.map(model => (
                                  <MenuItem key={model.value} value={model.value}>
                                    {model.label}
                                  </MenuItem>
                                ))}
                              </Select>
                            </FormControl>
                          </Grid>
                          <Grid item xs={6}>
                            <TextField
                              fullWidth
                              label="Protect"
                              type="number"
                              value={rltParams.protect || 2}
                              onChange={(e) => handleRltParamChange('protect', parseInt(e.target.value))}
                            />
                          </Grid>
                          <Grid item xs={6}>
                            <TextField
                              fullWidth
                              label="Muting"
                              type="number"
                              value={rltParams.muting || -1}
                              onChange={(e) => handleRltParamChange('muting', parseFloat(e.target.value))}
                            />
                          </Grid>
                        </>
                      )}
                    </Grid>
                  </AccordionDetails>
                </Accordion>

                <Accordion>
                  <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                    <Typography variant="subtitle2">Advanced Settings</Typography>
                  </AccordionSummary>
                  <AccordionDetails>
                    <Grid container spacing={2}>
                      <Grid item xs={12}>
                        <FormControl fullWidth>
                          <InputLabel>Split Generator</InputLabel>
                          <Select
                            value={rltParams.split_gen || 'random'}
                            label="Split Generator"
                            onChange={(e) => handleRltParamChange('split_gen', e.target.value)}
                          >
                            <MenuItem value="random">Random</MenuItem>
                            <MenuItem value="best">Best</MenuItem>
                          </Select>
                        </FormControl>
                      </Grid>
                      <Grid item xs={6}>
                        <TextField
                          fullWidth
                          label="n_split"
                          type="number"
                          value={rltParams.nsplit || 1}
                          onChange={(e) => handleRltParamChange('nsplit', parseInt(e.target.value))}
                        />
                      </Grid>
                      <Grid item xs={6}>
                        <TextField
                          fullWidth
                          label="Comb Split"
                          type="number"
                          value={rltParams.combsplit || 1}
                          onChange={(e) => handleRltParamChange('combsplit', parseInt(e.target.value))}
                        />
                      </Grid>
                    </Grid>
                  </AccordionDetails>
                </Accordion>

                <Box sx={{ mt: 3 }}>
                  {trainingStatus === 'training' && (
                    <Box sx={{ mb: 2 }}>
                      <LinearProgress variant="determinate" value={trainingProgress} />
                      <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
                        Training... {trainingProgress}%
                      </Typography>
                    </Box>
                  )}

                  <Button
                    variant="contained"
                    fullWidth
                    size="large"
                    onClick={handleTrainRLT}
                    disabled={trainingStatus === 'training'}
                    startIcon={<PlayIcon />}
                  >
                    {trainingStatus === 'training' ? 'Training...' : 'Train RLT Model'}
                  </Button>
                </Box>
              </Box>
            )}

            {activeTab === 1 && (
              <Box>
                <Typography variant="subtitle2" gutterBottom>
                  Select Benchmark Models
                </Typography>
                
                {['Random Forest', 'XGBoost', 'Gradient Boosting', 'Decision Tree', 'Logistic Regression', 'MLP'].map(model => (
                  <FormControlLabel
                    key={model}
                    control={
                      <Switch
                        checked={benchmarkConfig.models.includes(model)}
                        onChange={(e) => handleBenchmarkChange(model, e.target.checked)}
                      />
                    }
                    label={model}
                    sx={{ display: 'block', mb: 1 }}
                  />
                ))}

                <Button
                  variant="outlined"
                  fullWidth
                  sx={{ mt: 3 }}
                  onClick={handleRunBenchmark}
                  disabled={trainingStatus === 'benchmarking' || benchmarkConfig.models.length === 0}
                  startIcon={<CompareIcon />}
                >
                  Run Benchmark
                </Button>
              </Box>
            )}

            {activeTab === 2 && trainingResult && (
              <Box>
                <Card variant="outlined" sx={{ mb: 2 }}>
                  <CardContent>
                    <Typography variant="subtitle2" gutterBottom>
                      Training Results
                    </Typography>
                    
                    {Object.entries(trainingResult.metrics || {}).map(([key, value]) => (
                      <Box key={key} sx={{ display: 'flex', justifyContent: 'space-between', mb: 1 }}>
                        <Typography variant="caption" color="text.secondary">
                          {key}:
                        </Typography>
                        <Typography variant="caption" fontWeight={500}>
                          {typeof value === 'number' ? formatNumber(value, 4) : String(value)}
                        </Typography>
                      </Box>
                    ))}
                  </CardContent>
                </Card>

                <Button
                  variant="outlined"
                  fullWidth
                  startIcon={<DownloadIcon />}
                  onClick={() => navigate(`/compare/${sessionId}`)}
                >
                  View Detailed Comparison
                </Button>
              </Box>
            )}

            {activeTab === 3 && benchmarkResults.length > 0 && (
              <Box>
                <Typography variant="subtitle2" gutterBottom>
                  Benchmark Results
                </Typography>
                
                {benchmarkResults.map((result, idx) => (
                  <Card key={idx} variant="outlined" sx={{ mb: 1 }}>
                    <CardContent sx={{ py: 1 }}>
                      <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <Typography variant="body2">{result.model}</Typography>
                        {result.metrics && (
                          <Chip
                            label={formatNumber(Object.values(result.metrics)[0], 3)}
                            size="small"
                            color="primary"
                          />
                        )}
                      </Box>
                    </CardContent>
                  </Card>
                ))}
              </Box>
            )}

            {error && (
              <Alert severity="error" sx={{ mt: 2 }}>
                {error}
              </Alert>
            )}
          </Paper>
        </Grid>

        {/* Right Panel - Visualization & Results */}
        <Grid item xs={12} md={8}>
          {activeTab === 0 && (
            <Paper sx={{ p: 3, height: '600px' }}>
              <Typography variant="h6" gutterBottom>
                RLT Training Overview
              </Typography>
              <Typography variant="body2" color="text.secondary" paragraph>
                Configure your RLT model with reinforcement learning. The model will use pilot models to guide tree construction.
              </Typography>
              
              <Grid container spacing={2} sx={{ mt: 2 }}>
                <Grid item xs={4}>
                  <Card>
                    <CardContent sx={{ textAlign: 'center' }}>
                      <Typography variant="h4" color="primary">
                        {rltParams.ntrees || 100}
                      </Typography>
                      <Typography variant="body2" color="text.secondary">
                        Trees
                      </Typography>
                    </CardContent>
                  </Card>
                </Grid>
                <Grid item xs={4}>
                  <Card>
                    <CardContent sx={{ textAlign: 'center' }}>
                      <Typography variant="h4" color="secondary">
                        {safePilotModel.replace('_', ' ')}
                      </Typography>
                      <Typography variant="body2" color="text.secondary">
                        Pilot Model
                      </Typography>
                    </CardContent>
                  </Card>
                </Grid>
                <Grid item xs={4}>
                  <Card>
                    <CardContent sx={{ textAlign: 'center' }}>
                      <Typography variant="h4" color="success.main">
                        {safeReinforcement ? 'Yes' : 'No'}
                      </Typography>
                      <Typography variant="body2" color="text.secondary">
                        Reinforcement
                      </Typography>
                    </CardContent>
                  </Card>
                </Grid>
              </Grid>
            </Paper>
          )}

          {activeTab === 2 && trainingHistory && (
            <Paper sx={{ p: 3 }}>
              <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                <TimelineIcon /> Training Animation
              </Typography>
              <TrainingPlayer history={trainingHistory} />
            </Paper>
          )}

          {activeTab === 2 && !trainingHistory && trainingResult && (
            <Paper sx={{ p: 3 }}>
              <Typography variant="h6" gutterBottom>
                Training Complete
              </Typography>
              
              <Alert severity="success" sx={{ mb: 3 }}>
                RLT model trained successfully! Ready for evaluation and comparison.
              </Alert>

              <Grid container spacing={3}>
                // Ajouter cette section après l'entraînement dans ModelTraining.jsx
{trainingResult && (
  <Paper sx={{ p: 3, mt: 3 }}>
    <Typography variant="h6" gutterBottom>
      Training Results & Files Generated
    </Typography>
    
    <Grid container spacing={2}>
      <Grid item xs={12} md={6}>
        <Card variant="outlined">
          <CardContent>
            <Typography variant="subtitle2" gutterBottom>
              Generated Files
            </Typography>
            <List dense>
              <ListItem>
                <ListItemIcon>
                  <CodeIcon fontSize="small" />
                </ListItemIcon>
                <ListItemText 
                  primary="Model File" 
                  secondary={trainingResult.base_models_folder ? `Saved in: ${trainingResult.base_models_folder}` : 'Model saved'} 
                />
              </ListItem>
              {trainingResult.history_files?.training && (
                <ListItem>
                  <ListItemIcon>
                    <HistoryIcon fontSize="small" />
                  </ListItemIcon>
                  <ListItemText 
                    primary="Training History" 
                    secondary={`File: ${trainingResult.history_files.training}`} 
                  />
                </ListItem>
              )}
              {trainingResult.history_files?.tree && (
                <ListItem>
                  <ListItemIcon>
                    <AccountTreeIcon fontSize="small" />
                  </ListItemIcon>
                  <ListItemText 
                    primary="Tree Data" 
                    secondary={`File: ${trainingResult.history_files.tree}`} 
                  />
                </ListItem>
              )}
            </List>
          </CardContent>
        </Card>
      </Grid>
      
      <Grid item xs={12} md={6}>
        <Card variant="outlined">
          <CardContent>
            <Typography variant="subtitle2" gutterBottom>
              Quick Actions
            </Typography>
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
              <Button
                variant="outlined"
                startIcon={<VisibilityIcon />}
                onClick={() => navigate(`/visualize/${sessionId}`)}
              >
                View Visualizations
              </Button>
              <Button
                variant="outlined"
                startIcon={<FolderIcon />}
                onClick={() => navigate(`/explorer/${sessionId}`)}
              >
                Explore Files
              </Button>
              <Button
                variant="outlined"
                startIcon={<CompareArrowsIcon />}
                onClick={() => navigate(`/compare/${sessionId}`)}
              >
                Compare Models
              </Button>
            </Box>
          </CardContent>
        </Card>
      </Grid>
    </Grid>
  </Paper>
)}
                <Grid item xs={12} md={6}>
                  <Card>
                    <CardContent>
                      <Typography variant="subtitle1" gutterBottom>
                        Performance Metrics
                      </Typography>
                      
                      {Object.entries(trainingResult.metrics || {}).map(([key, value]) => (
                        <Box key={key} sx={{ mb: 2 }}>
                          <Typography variant="caption" color="text.secondary" display="block">
                            {key.toUpperCase()}
                          </Typography>
                          <LinearProgress 
                            variant="determinate" 
                            value={typeof value === 'number' ? value * 100 : 0}
                            sx={{ height: 8, borderRadius: 4 }}
                          />
                          <Typography variant="body2" sx={{ mt: 0.5 }}>
                            {typeof value === 'number' ? formatNumber(value, 4) : String(value)}
                          </Typography>
                        </Box>
                      ))}
                    </CardContent>
                  </Card>
                </Grid>

                <Grid item xs={12} md={6}>
                  <Card>
                    <CardContent>
                      <Typography variant="subtitle1" gutterBottom>
                        Next Steps
                      </Typography>
                      
                      <List disablePadding>
                        {[
                          { text: 'Compare with benchmark models', icon: <CompareIcon /> },
                          { text: 'Generate visualizations', icon: <ChartIcon /> },
                          { text: 'Download trained model', icon: <DownloadIcon /> },
                          { text: 'Deploy model for predictions', icon: <ScienceIcon /> },
                        ].map((item, index) => (
                          <ListItem key={index} sx={{ px: 0, py: 1 }}>
                            <ListItemIcon sx={{ minWidth: 40 }}>
                              {item.icon}
                            </ListItemIcon>
                            <ListItemText primary={item.text} />
                          </ListItem>
                        ))}
                      </List>

                      <Button
                        variant="contained"
                        fullWidth
                        sx={{ mt: 2 }}
                        onClick={() => navigate(`/compare/${sessionId}`)}
                      >
                        Compare Models
                      </Button>
                    </CardContent>
                  </Card>
                </Grid>
              </Grid>
            </Paper>
          )}

          {activeTab === 3 && benchmarkResults.length > 0 && (
            <Paper sx={{ p: 3 }}>
              <Typography variant="h6" gutterBottom>
                Benchmark Results Comparison
              </Typography>
              
              <TableContainer>
                <Table>
                  <TableHead>
                    <TableRow>
                      <TableCell>Model</TableCell>
                      <TableCell align="right">CV Mean</TableCell>
                      <TableCell align="right">CV Std</TableCell>
                      <TableCell align="right">Training Time</TableCell>
                      <TableCell align="center">Status</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {benchmarkResults.map((result, idx) => (
                      <TableRow key={idx}>
                        <TableCell>
                          <Typography variant="body2">{result.model}</Typography>
                        </TableCell>
                        <TableCell align="right">
                          {result.metrics?.cv_mean ? formatNumber(result.metrics.cv_mean, 4) : 'N/A'}
                        </TableCell>
                        <TableCell align="right">
                          {result.metrics?.cv_std ? formatNumber(result.metrics.cv_std, 4) : 'N/A'}
                        </TableCell>
                        <TableCell align="right">-</TableCell>
                        <TableCell align="center">
                          <Chip
                            label={result.status}
                            size="small"
                            color={result.status === 'success' ? 'success' : 'error'}
                          />
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </Paper>
          )}
        </Grid>
      </Grid>
    </Box>
  );
};

export default ModelTraining;