import React, { useState, useEffect } from 'react';
import {
  Box,
  Grid,
  Paper,
  Typography,
  Card,
  CardContent,
  CardActions,
  Button,
  Chip,
  Avatar,
  IconButton,
  LinearProgress,
  Divider,
  List,
  ListItem,
  ListItemIcon,
  ListItemText,
  Alert,
  CircularProgress,
} from '@mui/material';
import {
  CloudUpload as UploadIcon,
  Folder as FolderIcon,
  BarChart as ChartIcon,
  TrendingUp as TrendingUpIcon,
  Science as ScienceIcon,
  Storage as StorageIcon,
  ModelTraining as TrainIcon,
  Compare as CompareIcon,
  ArrowForward as ArrowForwardIcon,
  History as HistoryIcon,
  Download as DownloadIcon,
  Refresh as RefreshIcon,
  Warning as WarningIcon,
  CheckCircle as CheckCircleIcon,
} from '@mui/icons-material';
import { useNavigate } from 'react-router-dom';
import { getSessionInfo, listSessions, getModels, trainRLT } from '../utils/api';
import { formatDate, formatNumber, formatPercentage } from '../utils/formatters';
import LoadingSpinner from '../components/LoadingSpinner';
import { enqueueSnackbar } from 'notistack';

const Dashboard = () => {
  const navigate = useNavigate();
  const [recentSessions, setRecentSessions] = useState([]);
  const [stats, setStats] = useState({
    totalSessions: 0,
    totalModels: 0,
    avgAccuracy: 0,
    totalTrainingTime: 0,
    preparedSessions: 0,
    trainingSessions: 0,
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [systemHealth, setSystemHealth] = useState('unknown');
  const [quickTrainLoading, setQuickTrainLoading] = useState(false);

  useEffect(() => {
    loadDashboardData();
  }, []);

  const loadDashboardData = async () => {
    try {
      setLoading(true);
      setError(null);
      await loadRecentSessions();
      await loadSystemHealth();
    } catch (err) {
      console.error('Error loading dashboard data:', err);
      setError(err.message);
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  };

  const loadRecentSessions = async () => {
    try {
      // Récupérer toutes les sessions depuis l'API
      const response = await listSessions();
      const sessions = response.sessions || [];
      
      // Trier par date de création (les plus récentes en premier)
      const sortedSessions = sessions.sort((a, b) => 
        new Date(b.created_at) - new Date(a.created_at)
      ).slice(0, 5); // Limiter aux 5 plus récentes
      
      setRecentSessions(sortedSessions);
      
      // Calculer les statistiques
      const totalModels = sessions.reduce((sum, session) => 
        sum + (session.models_count || 0), 0
      );
      
      const preparedSessions = sessions.filter(s => s.is_prepared).length;
      const trainingSessions = sessions.filter(s => s.models_count > 0).length;
      
      // Calculer la précision moyenne (simulée pour l'instant)
      const avgAccuracy = sessions.length > 0 ? 0.85 : 0;
      
      setStats({
        totalSessions: sessions.length,
        totalModels,
        avgAccuracy,
        totalTrainingTime: sessions.length * 2, // minutes par session
        preparedSessions,
        trainingSessions,
      });
      
    } catch (err) {
      console.error('Error loading sessions:', err);
      throw err;
    }
  };

  const loadSystemHealth = async () => {
    try {
      // Vérifier la santé du backend
      const healthCheck = await fetch(`${import.meta.env.VITE_API_URL || 'http://localhost:8000'}/health`);
      if (healthCheck.ok) {
        setSystemHealth('healthy');
      } else {
        setSystemHealth('unhealthy');
      }
    } catch {
      setSystemHealth('unhealthy');
    }
  };

  const handleQuickTrain = async () => {
    if (!recentSessions || recentSessions.length === 0) {
      enqueueSnackbar('No sessions available for training', { variant: 'warning' });
      navigate('/upload');
      return;
    }

    // Trouver la première session préparée
    const preparedSession = recentSessions.find(s => s.is_prepared);
    if (!preparedSession) {
      enqueueSnackbar('No prepared sessions found. Please prepare a dataset first.', { variant: 'warning' });
      navigate(`/prepare/${recentSessions[0].session_id}`);
      return;
    }

    setQuickTrainLoading(true);
    try {
      // Paramètres par défaut pour l'entraînement rapide
      const quickTrainParams = {
        ntrees: 50,
        pilot_model: 'random_forest',
        nmin: 10,
        mtry: 5,
        alpha: 0.1,
        reinforcement: true,
        muting: -1,
        protect: 2,
        combsplit: 1,
        split_gen: 'random',
        nsplit: 1,
        resample_prob: 0.9,
        capture_history: true,
      };

      const result = await trainRLT(preparedSession.session_id, quickTrainParams);
      
      enqueueSnackbar('Quick training started successfully!', { variant: 'success' });
      
      // Naviguer vers la page de résultats
      navigate(`/train/${preparedSession.session_id}`);
      
    } catch (err) {
      console.error('Quick train error:', err);
      enqueueSnackbar(`Quick training failed: ${err.message}`, { variant: 'error' });
    } finally {
      setQuickTrainLoading(false);
    }
  };

  const handleRefresh = () => {
    setRefreshing(true);
    loadDashboardData();
  };

  if (loading && !refreshing) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', height: '50vh' }}>
        <LoadingSpinner message="Loading dashboard..." />
      </Box>
    );
  }

  const quickActions = [
    {
      title: 'Upload Dataset',
      description: 'Start with a new dataset',
      icon: <UploadIcon />,
      color: '#4f46e5',
      path: '/upload',
      onClick: () => navigate('/upload'),
    },
    {
      title: 'View Sessions',
      description: 'Manage your existing sessions',
      icon: <FolderIcon />,
      color: '#9333ea',
      path: '/sessions',
      onClick: () => navigate('/sessions'),
    },
    {
      title: 'Quick Train',
      description: 'Train a model with default settings',
      icon: quickTrainLoading ? <CircularProgress size={24} /> : <TrainIcon />,
      color: '#3b82f6',
      path: recentSessions[0] ? `/train/${recentSessions[0].session_id}` : '/upload',
      onClick: handleQuickTrain,
      disabled: quickTrainLoading,
    },
    {
      title: 'Compare Models',
      description: 'Compare model performance',
      icon: <CompareIcon />,
      color: '#10b981',
      path: recentSessions[0] ? `/compare/${recentSessions[0].session_id}` : '/sessions',
      onClick: () => {
        if (recentSessions[0]?.models_count > 0) {
          navigate(`/compare/${recentSessions[0].session_id}`);
        } else {
          enqueueSnackbar('No trained models available for comparison', { variant: 'warning' });
        }
      },
    },
  ];

  const statsCards = [
    {
      title: 'Total Sessions',
      value: stats.totalSessions,
      icon: <FolderIcon />,
      color: '#4f46e5',
      description: 'Active sessions',
      trend: stats.totalSessions > 0 ? 'up' : 'neutral',
    },
    {
      title: 'Models Trained',
      value: stats.totalModels,
      icon: <ScienceIcon />,
      color: '#9333ea',
      description: 'Across all sessions',
      trend: stats.totalModels > 0 ? 'up' : 'neutral',
    },
    {
      title: 'Prepared Sessions',
      value: stats.preparedSessions,
      icon: <CheckCircleIcon />,
      color: '#10b981',
      description: 'Ready for training',
      trend: 'neutral',
    },
    {
      title: 'System Health',
      value: systemHealth === 'healthy' ? 'Online' : 'Offline',
      icon: systemHealth === 'healthy' ? <CheckCircleIcon /> : <WarningIcon />,
      color: systemHealth === 'healthy' ? '#10b981' : '#ef4444',
      description: 'Backend status',
      trend: 'neutral',
    },
  ];

  return (
    <Box>
      {/* Header avec bouton refresh */}
      <Box sx={{ mb: 4, display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <Box>
          <Typography variant="h4" fontWeight={600} gutterBottom>
            RLT Dashboard
          </Typography>
          <Typography variant="body1" color="text.secondary">
            Real-time dashboard with {stats.totalSessions} active sessions
          </Typography>
        </Box>
        <Button
          variant="outlined"
          startIcon={<RefreshIcon />}
          onClick={handleRefresh}
          disabled={refreshing}
          sx={{ textTransform: 'none' }}
        >
          {refreshing ? 'Refreshing...' : 'Refresh'}
        </Button>
      </Box>

      {error && (
        <Alert severity="error" sx={{ mb: 3 }}>
          {error}
          <Button color="inherit" size="small" onClick={loadDashboardData} sx={{ ml: 2 }}>
            Retry
          </Button>
        </Alert>
      )}

      {/* Quick Stats */}
      <Grid container spacing={3} sx={{ mb: 4 }}>
        {statsCards.map((stat, index) => (
          <Grid item xs={12} sm={6} md={3} key={index}>
            <Card>
              <CardContent>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                  <Box>
                    <Typography variant="body2" color="text.secondary" gutterBottom>
                      {stat.title}
                    </Typography>
                    <Typography variant="h4" fontWeight={600}>
                      {stat.value}
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      {stat.description}
                    </Typography>
                  </Box>
                  <Avatar
                    sx={{
                      bgcolor: stat.color + '20',
                      color: stat.color,
                      width: 48,
                      height: 48,
                    }}
                  >
                    {stat.icon}
                  </Avatar>
                </Box>
                {stat.trend !== 'neutral' && (
                  <Box sx={{ mt: 2, display: 'flex', alignItems: 'center' }}>
                    <Chip
                      label={stat.trend === 'up' ? 'Active' : 'Inactive'}
                      size="small"
                      color={stat.trend === 'up' ? 'success' : 'default'}
                      variant="outlined"
                      sx={{ mr: 1 }}
                    />
                  </Box>
                )}
              </CardContent>
            </Card>
          </Grid>
        ))}
      </Grid>

      {/* Quick Actions */}
      <Typography variant="h6" fontWeight={600} gutterBottom sx={{ mb: 2 }}>
        Quick Actions
      </Typography>
      <Grid container spacing={2} sx={{ mb: 4 }}>
        {quickActions.map((action, index) => (
          <Grid item xs={12} sm={6} md={3} key={index}>
            <Paper
              sx={{
                p: 3,
                height: '100%',
                cursor: action.disabled ? 'default' : 'pointer',
                transition: 'all 0.2s',
                opacity: action.disabled ? 0.7 : 1,
                '&:hover': {
                  transform: action.disabled ? 'none' : 'translateY(-4px)',
                  boxShadow: action.disabled ? 'none' : '0 12px 24px rgba(0, 0, 0, 0.1)',
                },
              }}
              onClick={action.disabled ? undefined : action.onClick}
            >
              <Box sx={{ display: 'flex', alignItems: 'center', mb: 2 }}>
                <Avatar
                  sx={{
                    bgcolor: action.color + '20',
                    color: action.color,
                    mr: 2,
                  }}
                >
                  {action.icon}
                </Avatar>
                <Box>
                  <Typography variant="subtitle1" fontWeight={600}>
                    {action.title}
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    {action.description}
                  </Typography>
                </Box>
              </Box>
              <Button
                size="small"
                endIcon={<ArrowForwardIcon />}
                sx={{ color: action.color, textTransform: 'none' }}
                disabled={action.disabled}
              >
                {action.disabled ? 'Loading...' : 'Get Started'}
              </Button>
            </Paper>
          </Grid>
        ))}
      </Grid>

      {/* Recent Sessions */}
      <Grid container spacing={3}>
        <Grid item xs={12} md={8}>
          <Card>
            <CardContent>
              <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
                <Typography variant="h6" fontWeight={600}>
                  Recent Sessions
                </Typography>
                <Box sx={{ display: 'flex', gap: 1 }}>
                  <Button
                    size="small"
                    onClick={() => navigate('/sessions')}
                    endIcon={<ArrowForwardIcon />}
                    sx={{ textTransform: 'none' }}
                  >
                    View All
                  </Button>
                </Box>
              </Box>

              {recentSessions.length === 0 ? (
                <Alert severity="info">
                  No sessions found. Start by uploading a dataset.
                  <Button 
                    color="inherit" 
                    size="small" 
                    onClick={() => navigate('/upload')}
                    sx={{ ml: 2 }}
                  >
                    Upload Dataset
                  </Button>
                </Alert>
              ) : (
                <List disablePadding>
                  {recentSessions.map((session, index) => (
                    <React.Fragment key={session.session_id}>
                      <ListItem
                        sx={{
                          px: 0,
                          py: 2,
                          cursor: 'pointer',
                          '&:hover': { backgroundColor: 'action.hover' },
                        }}
                        onClick={() => {
                          if (session.is_prepared) {
                            navigate(`/train/${session.session_id}`);
                          } else {
                            navigate(`/prepare/${session.session_id}`);
                          }
                        }}
                      >
                        <ListItemIcon>
                          <Avatar
                            sx={{
                              bgcolor: session.problem_type === 'regression' ? '#3b82f620' : '#8b5cf620',
                              color: session.problem_type === 'regression' ? '#3b82f6' : '#8b5cf6',
                            }}
                          >
                            {session.problem_type === 'regression' ? 'R' : 'C'}
                          </Avatar>
                        </ListItemIcon>
                        <ListItemText
                          primary={
                            <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                              <Typography variant="subtitle1" fontWeight={500}>
                                {session.dataset_name || 'Unnamed Dataset'}
                              </Typography>
                              {session.is_prepared && (
                                <Chip
                                  label="Prepared"
                                  size="small"
                                  color="success"
                                  variant="outlined"
                                />
                              )}
                            </Box>
                          }
                          secondary={
                            <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, mt: 0.5 }}>
                              <Chip
                                label={session.problem_type === 'regression' ? 'Regression' : 'Classification'}
                                size="small"
                                variant="outlined"
                              />
                              <Typography variant="caption" color="text.secondary">
                                {session.models_count || 0} model(s)
                              </Typography>
                              <Typography variant="caption" color="text.secondary">
                                {formatDate(session.created_at)}
                              </Typography>
                            </Box>
                          }
                        />
                        <IconButton size="small">
                          <ArrowForwardIcon />
                        </IconButton>
                      </ListItem>
                      {index < recentSessions.length - 1 && <Divider />}
                    </React.Fragment>
                  ))}
                </List>
              )}
            </CardContent>
          </Card>
        </Grid>

        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" fontWeight={600} gutterBottom>
                Getting Started
              </Typography>
              
              <List disablePadding>
                {[
                  { text: 'Upload your dataset (CSV, Excel, JSON)', icon: <UploadIcon /> },
                  { text: 'Prepare and preprocess data', icon: <StorageIcon /> },
                  { text: 'Train RLT models with reinforcement', icon: <ScienceIcon /> },
                  { text: 'Compare with benchmark models', icon: <CompareIcon /> },
                  { text: 'Analyze results and visualizations', icon: <ChartIcon /> },
                ].map((item, index) => (
                  <ListItem key={index} sx={{ px: 0, py: 1 }}>
                    <ListItemIcon sx={{ minWidth: 40 }}>
                      {item.icon}
                    </ListItemIcon>
                    <ListItemText 
                      primary={
                        <Typography variant="body2">
                          {item.text}
                        </Typography>
                      }
                    />
                  </ListItem>
                ))}
              </List>

              <Button
                variant="contained"
                fullWidth
                sx={{ mt: 3, textTransform: 'none' }}
                onClick={() => navigate('/upload')}
                startIcon={<UploadIcon />}
              >
                Start New Project
              </Button>
            </CardContent>
          </Card>

          {/* Système Status */}
          <Card sx={{ mt: 3 }}>
            <CardContent>
              <Typography variant="subtitle1" fontWeight={600} gutterBottom>
                System Status
              </Typography>
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 2, mb: 2 }}>
                <Chip
                  label={systemHealth === 'healthy' ? 'Online' : 'Offline'}
                  color={systemHealth === 'healthy' ? 'success' : 'error'}
                  size="small"
                />
                <Typography variant="body2" color="text.secondary">
                  Backend: {import.meta.env.VITE_API_URL || 'http://localhost:8000'}
                </Typography>
              </Box>
              <Typography variant="caption" color="text.secondary">
                Last updated: {new Date().toLocaleTimeString()}
              </Typography>
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
};

export default Dashboard;